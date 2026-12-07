"""FastAPI + WebSocket 后端：驱动 Agent、广播事件与会话恢复。"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from assistant.core.agent import Agent, AgentMode, EffortLevel
from assistant.core.agents import (
    AgentDefinition,
    AgentLoader,
    TaskManager,
    TraceManager,
    filter_tools_for_agent,
    rebind_tool_work_dir,
)
from assistant.core.client import LLMClient, create_client
from assistant.core.commands import (
    CommandError,
    CommandRegistry,
    CommandResult,
    complete_commands,
    dispatch_command,
    load_user_commands,
    parse_command,
    register_builtin_commands,
    register_skill_commands,
)
from assistant.core.config import AppConfig, ConfigError, ProviderConfig, load_config
from assistant.core.context import CompactCircuitBreaker, RecoveryState
from assistant.core.conversation import ConversationManager, Message
from assistant.core.events import (
    AgentCompactNotification,
    AgentError,
    AgentHookNotification,
    AgentLoopComplete,
    AgentPermissionRequest,
    AgentSubAgentEvent,
    AgentTextDelta,
    AgentThinkingDelta,
    AgentToolCallStart,
    AgentToolResult,
    AgentToolUse,
    AgentTurnComplete,
    ApprovalAction,
    ApprovalDecision,
)
from assistant.core.hooks import (
    ActionResult,
    HookConfigError,
    HookContext,
    HookEngine,
    LifecycleEvent,
    load_hooks_from_files,
)
from assistant.core.memory.instructions import load_instructions
from assistant.core.memory.store import MemoryStore
from assistant.core.mcp import (
    MCPConfigError,
    MCPManager,
    load_mcp_configs_from_files,
)
from assistant.core.permissions import (
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    create_default_checker,
)
from assistant.core.session import (
    DEFAULT_SESSIONS_DIR,
    ProjectRecord,
    SessionManager,
)
from assistant.core.skills.executor import SkillExecutor
from assistant.core.skills.loader import SkillLoader
from assistant.core.skills.parser import SkillDef, SkillValidationError
from assistant.core.tools.load_skill import LoadSkillTool
from assistant.core.tools.registry import ToolRegistry, create_default_registry
from assistant.core.tools.save_memory import SaveMemoryTool
from assistant.core.tools.tool_search import ToolSearchTool
from assistant.core.tools.agent_tool import SubAgentTool
from assistant.core.worktree import (
    WorktreeError,
    WorktreeManager,
    check_worktree_changes,
    cleanup_stale_worktrees,
)
from assistant.integrations.knowledge import (
    KnowledgeBaseService,
    ReindexKnowledgeTool,
    SearchKnowledgeTool,
)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
INDEX_FILE = WEB_DIR / "index.html"

ACTIVE_EVENT_TYPES = frozenset(
    {
        "thinking_delta",
        "text_delta",
        "tool_call_start",
        "tool_use",
        "tool_result",
        "turn_complete",
    }
)


class ProviderSwitchRequest(BaseModel):
    name: str


class ModeRequest(BaseModel):
    mode: Literal["plan", "default", "accept_edits", "bypass"]


class ApprovalRequest(BaseModel):
    action: ApprovalAction
    updated_arguments: dict[str, Any] | None = None
    feedback: str = ""


class KnowledgeReindexRequest(BaseModel):
    force: bool = False


class CompactRequest(BaseModel):
    focus: str = ""


class CommandRequest(BaseModel):
    input: str
    effort: EffortLevel = "medium"


class WorktreeRemoveRequest(BaseModel):
    force: bool = False


class SessionCreateRequest(BaseModel):
    project_id: str | None = None


class SessionUpdateRequest(BaseModel):
    pinned: bool | None = None
    project_id: str | None = None


class ProjectCreateRequest(BaseModel):
    name: str = ""
    path: str = ""


@dataclass
class PendingApproval:
    request_id: str
    tool_id: str
    tool_name: str
    arguments: dict[str, Any]
    description: str
    reason: str
    allow_persist: bool
    future: asyncio.Future[ApprovalDecision]

    def public(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "tool_id": self.tool_id,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "description": self.description,
            "reason": self.reason,
            "allow_persist": self.allow_persist,
        }


@dataclass
class SessionRun:
    """单个会话的独立后台生成状态，支持回复期间自由切换其他会话。"""

    session: Any
    conversation: ConversationManager
    cancel_event: asyncio.Event
    task: asyncio.Task[None] | None = None
    active_events: list[dict[str, Any]] = field(default_factory=list)
    pending_approvals: dict[str, PendingApproval] = field(default_factory=dict)


def _is_generating(app: FastAPI) -> bool:
    task = app.state.active_task
    return (
        (task is not None and not task.done())
        or bool(getattr(app.state, "running_command", False))
    )


def create_app(
    config: AppConfig | None = None,
    client_factory: Callable[[ProviderConfig], LLMClient] = create_client,
    tool_registry: ToolRegistry | None = None,
    sessions_dir: str | Path | None = None,
    permission_checker: PermissionChecker | None = None,
    memory_store: MemoryStore | None = None,
    skill_loader: SkillLoader | None = None,
    user_data_dir: str | Path | None = None,
    knowledge_service: KnowledgeBaseService | None = None,
    knowledge_dir: str | Path | None = None,
    command_registry: CommandRegistry | None = None,
    hook_engine: HookEngine | None = None,
    hooks_dir: str | Path | None = None,
    mcp_manager: MCPManager | None = None,
    mcp_config_path: str | Path | None = None,
    agent_loader: AgentLoader | None = None,
    worktree_manager: WorktreeManager | None = None,
    task_manager: TaskManager | None = None,
    trace_manager: TraceManager | None = None,
) -> FastAPI:
    """应用工厂：所有依赖可注入，便于无 Key 单元测试。"""
    if config is None:
        config = load_config()

    current_provider = config.get_provider()
    client = client_factory(current_provider)
    conversation = ConversationManager()
    registry = tool_registry if tool_registry is not None else create_default_registry()

    tools = registry.list_tools()
    project_root = tools[0].work_dir if tools else Path.cwd().resolve()
    user_root = (
        Path(user_data_dir).expanduser().resolve()
        if user_data_dir is not None
        else (Path.home() / ".assistant").resolve()
    )

    if permission_checker is None:
        permission_checker = create_default_checker(
            project_root,
            user_rules_path=(
                user_root / "permissions.yaml"
                if user_data_dir is not None
                else None
            ),
        )

    if memory_store is None:
        memory_store = MemoryStore(
            project_root,
            user_memory_dir=user_root / "memory",
            project_memory_dir=project_root / ".assistant" / "memory",
        )
    if skill_loader is None:
        skill_loader = SkillLoader(
            project_root,
            user_skills_dir=user_root / "skills",
            project_skills_dir=project_root / ".assistant" / "skills",
        )
    skill_loader.load_all()
    instructions = load_instructions(project_root, user_dir=user_root)
    active_skills: dict[str, str] = {}
    active_skill_tools: dict[str, tuple[str, ...]] = {}

    if knowledge_service is None:
        kb_dir = (
            Path(knowledge_dir).expanduser().resolve()
            if knowledge_dir is not None
            else (project_root / "knowledge").resolve()
        )
        kb_db = (
            user_root / "knowledge.db"
            if user_data_dir is not None
            else (project_root / ".assistant" / "knowledge.db")
        )
        knowledge_service = KnowledgeBaseService(kb_dir, kb_db)

    def _current_client() -> LLMClient:
        return app.state.client

    def _current_protocol() -> Literal["openai", "anthropic"]:
        return app.state.current_provider.protocol

    def _current_recovery() -> RecoveryState:
        return app.state.recovery_state

    def _current_context_window() -> int:
        return app.state.current_provider.context_window

    def _resolve_model(
        name: str,
    ) -> tuple[LLMClient, Literal["openai", "anthropic"], bool] | None:
        provider = config.get_provider(name)
        return client_factory(provider), provider.protocol, True

    skill_executor = SkillExecutor(
        client_getter=_current_client,
        protocol_getter=_current_protocol,
        registry=registry,
        work_dir=project_root,
        active_skills=active_skills,
        active_skill_tools=active_skill_tools,
        permission_checker=permission_checker,
        recovery_state_getter=_current_recovery,
        client_resolver=_resolve_model,
        context_window_getter=_current_context_window,
    )

    def _activate_skill(skill: SkillDef, rendered: str) -> None:
        active_skills[skill.name] = rendered
        active_skill_tools[skill.name] = skill.allowed_tools

    if registry.get("load_skill") is None:
        registry.register(
            LoadSkillTool(
                skill_loader,
                work_dir=project_root,
                on_activate_skill=_activate_skill,
                skill_executor=skill_executor,
                conversation_getter=lambda: app.state.conversation,
            )
        )
    if registry.get("save_memory") is None:
        registry.register(
            SaveMemoryTool(memory_store, work_dir=project_root)
        )
    if registry.get("search_knowledge") is None:
        registry.register(
            SearchKnowledgeTool(knowledge_service, work_dir=project_root)
        )
    if registry.get("reindex_knowledge") is None:
        registry.register(
            ReindexKnowledgeTool(knowledge_service, work_dir=project_root)
        )
    if registry.get("tool_search") is None:
        registry.register(
            ToolSearchTool(
                registry,
                protocol_getter=_current_protocol,
                work_dir=project_root,
            )
        )

    # 启动期严格校验 Skill 白名单引用的工具均已注册。
    skill_loader.validate_tools(registry)

    def _hooks_paths() -> tuple[Path, Path, Path]:
        if hooks_dir is not None:
            base = Path(hooks_dir).expanduser().resolve()
            user_hooks = (
                base if base.suffix in (".yaml", ".yml") else base / "hooks.yaml"
            )
        else:
            user_hooks = user_root / "hooks.yaml"
        return (
            user_hooks,
            project_root / ".assistant" / "hooks.yaml",
            project_root / ".assistant" / "hooks.local.yaml",
        )

    def _build_hook_engine() -> HookEngine:
        user_hooks, project_hooks, local_hooks = _hooks_paths()
        return HookEngine(
            load_hooks_from_files(user_hooks, project_hooks, local_hooks),
            work_dir=project_root,
        )

    hook_load_error: str | None = None
    if hook_engine is None:
        try:
            hook_engine = _build_hook_engine()
        except Exception as exc:  # noqa: BLE001 - 配置错误不阻断 Web 启动
            hook_load_error = str(exc)
            hook_engine = HookEngine([], work_dir=project_root)

    skill_executor.hook_engine = hook_engine

    # ------------------------------------------------------------------
    # Step 11B：SubAgent / Worktree / Hook agent 集成
    # ------------------------------------------------------------------
    if agent_loader is None:
        agent_loader = AgentLoader(
            project_root,
            user_agents_dir=user_root / "agents",
            project_agents_dir=project_root / ".assistant" / "agents",
        )
    if worktree_manager is None:
        worktree_manager = WorktreeManager(project_root)
    if task_manager is None:
        task_manager = TaskManager()
    if trace_manager is None:
        trace_manager = TraceManager()

    hook_agent_definition = AgentDefinition(
        name="hook-agent",
        description="Hook agent 动作使用的只读子 Agent",
        system_prompt=(
            "你是由 Hook 触发的只读子 Agent。只调研并汇报结论，"
            "不要修改任何文件或执行有副作用的命令。"
        ),
        tools=("read_file", "glob", "grep", "search_knowledge"),
    )
    hook_agent_registry = filter_tools_for_agent(
        registry,
        hook_agent_definition,
    )
    hook_agent_checker = create_default_checker(
        project_root,
        mode=PermissionMode.PLAN,
        user_rules_path=(
            user_root / "permissions.yaml"
            if user_data_dir is not None
            else None
        ),
    )

    async def _hook_agent_runner(
        prompt: str,
        ctx: HookContext,
        timeout: float,
    ) -> ActionResult:
        del timeout  # 超时由 execute_agent 的 wait_for 统一控制
        conversation = ConversationManager()
        conversation.add_user_message(prompt)
        runner = Agent(
            client=app.state.client,
            registry=hook_agent_registry,
            protocol=app.state.current_provider.protocol,
            mode="plan",
            max_iterations=5,
            work_dir=ctx.work_dir or project_root,
            permission_checker=hook_agent_checker,
            use_structured_prompt=False,
            custom_system_prompt=hook_agent_definition.system_prompt,
            hook_engine=None,
        )
        parts: list[str] = []
        errors: list[str] = []
        async for event in runner.run(conversation):
            if isinstance(event, AgentTextDelta):
                parts.append(event.text)
            elif isinstance(event, AgentError):
                errors.append(event.message)
            elif isinstance(event, AgentPermissionRequest):
                if not event.future.done():
                    event.future.set_result(
                        ApprovalDecision(
                            action="deny",
                            feedback=(
                                "Hook 只读子 Agent 不支持交互审批"
                            ),
                        )
                    )
        output = "".join(parts).strip()
        if errors and not output:
            return ActionResult(
                output="; ".join(errors),
                success=False,
            )
        return ActionResult(
            output=output or "(no output)",
            success=not errors,
        )

    hook_engine.agent_runner = _hook_agent_runner

    def _subagent_event_payload(
        event: AgentSubAgentEvent,
    ) -> dict[str, Any]:
        return {
            "type": "subagent_event",
            "event_type": event.event_type,
            "agent_id": event.agent_id,
            "agent_type": event.agent_type,
            "description": event.description,
            "task_id": event.task_id,
            "summary": event.summary,
            "turns": event.turns,
            "elapsed": round(event.elapsed, 3),
            "worktree_path": event.worktree_path,
            "worktree_branch": event.worktree_branch,
            "is_error": event.is_error,
        }

    async def _flush_subagent_events() -> None:
        while app.state.subagent_event_queue:
            payload = app.state.subagent_event_queue.pop(0)
            await _broadcast(payload)

    def _forward_subagent_event(event: AgentSubAgentEvent) -> None:
        app.state.subagent_event_queue.append(
            _subagent_event_payload(event)
        )
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        current = app.state.subagent_flush_task
        if current is None or current.done():
            app.state.subagent_flush_task = loop.create_task(
                _flush_subagent_events()
            )

    if registry.get("agent") is None:
        registry.register(
            SubAgentTool(
                registry,
                client_getter=_current_client,
                protocol_getter=_current_protocol,
                work_dir=project_root,
                permission_checker=permission_checker,
                agent_loader=agent_loader,
                hook_engine=hook_engine,
                task_manager=task_manager,
                trace_manager=trace_manager,
                worktree_manager=worktree_manager,
                parent_conversation_getter=(
                    lambda: app.state.conversation
                ),
                parent_mode_getter=lambda: app.state.mode,
                client_resolver=_resolve_model,
                on_event=_forward_subagent_event,
                instructions=instructions,
            )
        )

    mcp_manager_injected = mcp_manager is not None
    if mcp_manager is None:
        mcp_manager = MCPManager()

    def _load_mcp_configs():
        user_mcp = (
            Path(mcp_config_path).expanduser().resolve()
            if mcp_config_path is not None
            else user_root / "mcp.yaml"
        )
        return load_mcp_configs_from_files(
            user_mcp,
            project_root / ".assistant" / "mcp.yaml",
            project_root / ".assistant" / "mcp.local.yaml",
        )

    if command_registry is None:
        command_registry = CommandRegistry()
        register_builtin_commands(command_registry)
        for command in load_user_commands(project_root, user_dir=user_root):
            try:
                command_registry.register(command)
            except ValueError:
                continue
    register_skill_commands(command_registry, skill_loader)

    session_manager = SessionManager(
        sessions_dir if sessions_dir is not None else DEFAULT_SESSIONS_DIR
    )
    current_session = session_manager.create_session()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with contextlib.suppress(Exception):
            if await app.state.worktree_manager.is_git_repo():
                await cleanup_stale_worktrees(
                    app.state.worktree_manager,
                    active_slugs=(
                        app.state.task_manager.active_worktree_slugs()
                    ),
                )

        await app.state.hook_engine.run_hooks(
            LifecycleEvent.STARTUP.value,
            HookContext(
                event_name=LifecycleEvent.STARTUP.value,
                work_dir=project_root,
            ),
        )
        await app.state.hook_engine.run_hooks(
            LifecycleEvent.SESSION_START.value,
            HookContext(
                event_name=LifecycleEvent.SESSION_START.value,
                work_dir=project_root,
            ),
        )
        app.state.hook_engine.drain_notifications()

        if app.state.mcp_manager is not None:
            try:
                if not app.state.mcp_manager_injected:
                    app.state.mcp_manager.load_configs(
                        _load_mcp_configs()
                    )
                mcp_result = (
                    await app.state.mcp_manager.register_all_tools(
                        app.state.tool_registry
                    )
                )
                if mcp_result.errors:
                    app.state.mcp_load_error = "; ".join(
                        mcp_result.errors
                    )
            except Exception as exc:  # noqa: BLE001 - MCP 失败不阻断启动
                app.state.mcp_load_error = str(exc)

        try:
            yield
        finally:
            for run in list(app.state.session_runs.values()):
                for pending in list(run.pending_approvals.values()):
                    if not pending.future.done():
                        pending.future.cancel()
                run.pending_approvals.clear()
                run.cancel_event.set()
                if run.task is not None and not run.task.done():
                    run.task.cancel()
            running_tasks = [
                run.task
                for run in list(app.state.session_runs.values())
                if run.task is not None and not run.task.done()
            ]
            if running_tasks:
                await asyncio.gather(*running_tasks, return_exceptions=True)
            app.state.session_runs.clear()
            for pending in list(app.state.pending_approvals.values()):
                if not pending.future.done():
                    pending.future.cancel()
            app.state.pending_approvals.clear()
            active = app.state.active_task
            if active is not None and not active.done():
                if app.state.cancel_event is not None:
                    app.state.cancel_event.set()
                active.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await active
            await app.state.task_manager.aclose()
            flush_task = app.state.subagent_flush_task
            if flush_task is not None and not flush_task.done():
                flush_task.cancel()
                with contextlib.suppress(
                    asyncio.CancelledError,
                    Exception,
                ):
                    await flush_task
            await app.state.hook_engine.run_hooks(
                LifecycleEvent.SESSION_END.value,
                HookContext(
                    event_name=LifecycleEvent.SESSION_END.value,
                    work_dir=project_root,
                ),
            )
            await app.state.hook_engine.run_hooks(
                LifecycleEvent.SHUTDOWN.value,
                HookContext(
                    event_name=LifecycleEvent.SHUTDOWN.value,
                    work_dir=project_root,
                ),
            )
            app.state.hook_engine.drain_notifications()
            await app.state.hook_engine.aclose()
            await app.state.mcp_manager.shutdown()
            await app.state.client.aclose()
            app.state.knowledge_service.close()

    app = FastAPI(title="会成长的个人助手", lifespan=lifespan)
    app.state.config = config
    app.state.current_provider = current_provider
    app.state.client = client
    app.state.conversation = conversation
    app.state.active_task = None
    app.state.client_factory = client_factory
    app.state.tool_registry = registry
    app.state.permission_checker = permission_checker
    app.state.memory_store = memory_store
    app.state.skill_loader = skill_loader
    app.state.skill_executor = skill_executor
    app.state.knowledge_service = knowledge_service
    app.state.active_skills = active_skills
    app.state.active_skill_tools = active_skill_tools
    app.state.instructions = instructions
    app.state.pending_approvals: dict[str, PendingApproval] = {}
    app.state.resolved_approvals: set[str] = set()
    app.state.session_runs: dict[str, SessionRun] = {}
    app.state.session_manager = session_manager
    app.state.current_session = current_session
    app.state.mode: AgentMode = "default"
    app.state.connections: set[WebSocket] = set()
    app.state.cancel_event: asyncio.Event | None = None
    app.state.active_events: list[dict[str, Any]] = []
    app.state.compact_breaker = CompactCircuitBreaker()
    app.state.recovery_state = RecoveryState()
    app.state.command_registry = command_registry
    app.state.hook_engine = hook_engine
    app.state.hook_load_error = hook_load_error
    app.state.running_command = False
    app.state.mcp_manager = mcp_manager
    app.state.mcp_load_error: str | None = None
    app.state.mcp_manager_injected = mcp_manager_injected
    app.state.agent_loader = agent_loader
    app.state.worktree_manager = worktree_manager
    app.state.task_manager = task_manager
    app.state.trace_manager = trace_manager
    app.state.hook_agent_runner = _hook_agent_runner
    app.state.subagent_event_queue: list[dict[str, Any]] = []
    app.state.subagent_flush_task: asyncio.Task[None] | None = None
    app.state.last_speed: dict[str, Any] | None = None
    app.state.total_usage: dict[str, int] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
    }

    def _is_session_running(session_id: str) -> bool:
        run = app.state.session_runs.get(session_id)
        return run is not None and run.task is not None and not run.task.done()

    def _running_session_ids() -> list[str]:
        return [
            sid
            for sid, run in app.state.session_runs.items()
            if run.task is not None and not run.task.done()
        ]

    def _bind_current_run_views() -> None:
        """把当前选中会话的运行视图同步到 app.state 兼容属性。"""
        run = app.state.session_runs.get(app.state.current_session.session_id)
        if run is not None and (run.task is None or not run.task.done()):
            app.state.active_task = run.task
            app.state.cancel_event = run.cancel_event
            app.state.active_events = run.active_events
            app.state.pending_approvals = run.pending_approvals
        else:
            app.state.active_task = None
            app.state.cancel_event = None
            app.state.active_events = []
            app.state.pending_approvals = {}

    def _reset_compression_state() -> None:
        """会话切换/清空时重置压缩熔断与恢复快照，避免跨会话泄漏。"""
        app.state.compact_breaker = CompactCircuitBreaker()
        app.state.recovery_state = RecoveryState()

    def _reset_runtime_state(*, clear_conversation: bool) -> None:
        if clear_conversation:
            if _running_session_ids():
                # 有后台会话在跑时，为当前会话分配新容器，不清空正在跑的历史。
                app.state.conversation = ConversationManager()
            else:
                app.state.conversation.clear()
        app.state.permission_checker.clear_session_allows()
        if _running_session_ids():
            app.state.active_skills = {}
            app.state.active_skill_tools = {}
            app.state.skill_executor.active_skills = app.state.active_skills
            app.state.skill_executor.active_skill_tools = (
                app.state.active_skill_tools
            )
        else:
            app.state.active_skills.clear()
            app.state.active_skill_tools.clear()
        app.state.tool_registry.reset_discovered()
        _reset_compression_state()
        app.state.task_manager.drain_notifications()
        app.state.subagent_event_queue.clear()
        app.state.last_speed = None
        app.state.total_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
        }
        _bind_current_run_views()

    async def _fire_session_transition_hooks() -> None:
        """会话新建/切换/清空时依次触发 session_end 与 session_start。"""
        engine: HookEngine = app.state.hook_engine
        await engine.run_hooks(
            LifecycleEvent.SESSION_END.value,
            HookContext(
                event_name=LifecycleEvent.SESSION_END.value,
                work_dir=project_root,
            ),
        )
        await engine.run_hooks(
            LifecycleEvent.SESSION_START.value,
            HookContext(
                event_name=LifecycleEvent.SESSION_START.value,
                work_dir=project_root,
            ),
        )
        engine.drain_notifications()

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(INDEX_FILE.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/providers")
    async def providers() -> dict:
        return {
            "current": app.state.current_provider.name,
            "providers": app.state.config.public_providers(),
        }

    @app.get("/api/tools")
    async def tools() -> dict:
        registry: ToolRegistry = app.state.tool_registry
        return {
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "category": tool.category,
                    "is_read_only": tool.is_read_only,
                    "deferred": tool.should_defer,
                    "discovered": registry.is_discovered(tool.name),
                }
                for tool in registry.list_tools()
            ]
        }

    @app.get("/api/memory")
    async def memory_entries() -> dict:
        store: MemoryStore = app.state.memory_store
        return {
            "entries": [
                {
                    "name": entry.name,
                    "type": entry.type,
                    "description": entry.description,
                    "path": str(entry.path),
                    "scope": entry.scope,
                }
                for entry in store.list_entries()
            ],
            "prompt_preview": store.build_memory_prompt(),
        }

    @app.get("/api/skills")
    async def skills() -> dict:
        loader: SkillLoader = app.state.skill_loader
        return {
            "skills": [
                {
                    "name": skill.name,
                    "description": skill.description,
                    "source": skill.source,
                    "is_directory": skill.is_directory,
                    "mode": skill.mode,
                    "context": skill.context,
                    "allowed_tools": list(skill.allowed_tools),
                    "model": skill.model,
                }
                for skill in loader.list_skills()
            ],
            "active": list(app.state.active_skills.keys()),
        }

    @app.get("/api/commands")
    async def commands(prefix: str | None = Query(default=None)) -> dict:
        registry: CommandRegistry = app.state.command_registry
        if prefix is not None:
            items = complete_commands(registry, prefix)
            return {
                "commands": [
                    {
                        "name": item.name,
                        "aliases": list(item.aliases),
                        "description": item.description,
                        "usage": item.usage,
                        "arg_prompt": item.arg_prompt,
                        "type": item.type.value,
                        "source": item.source,
                    }
                    for item in items
                ]
            }
        return {
            "commands": [
                {
                    "name": command.name,
                    "aliases": list(command.aliases),
                    "description": command.description,
                    "usage": command.usage or f"/{command.name}",
                    "arg_prompt": command.arg_prompt,
                    "type": command.type.value,
                    "source": command.source,
                }
                for command in registry.list_commands()
            ]
        }

    @app.get("/api/hooks")
    async def hooks() -> dict:
        engine: HookEngine = app.state.hook_engine
        return {
            "hooks": [
                {
                    "id": hook.id,
                    "event": hook.event,
                    "condition": (
                        None if hook.condition is None else str(hook.condition)
                    ),
                    "action_type": hook.action.type,
                    "reject": hook.reject,
                    "once": hook.once,
                    "async": hook.async_exec,
                }
                for hook in engine.hooks
            ],
            "load_error": app.state.hook_load_error,
        }

    @app.get("/api/agents")
    async def agents() -> dict:
        loader: AgentLoader = app.state.agent_loader
        return {
            "agents": [
                {
                    "name": definition.name,
                    "description": definition.description,
                    "source": definition.source,
                    "tools": (
                        list(definition.tools)
                        if definition.tools is not None
                        else None
                    ),
                    "permission_mode": (
                        definition.permission_mode.value
                        if definition.permission_mode is not None
                        else None
                    ),
                    "isolation": definition.isolation,
                    "max_turns": definition.max_turns,
                }
                for definition in loader.list_agents()
            ]
        }

    @app.get("/api/tasks")
    async def tasks() -> dict:
        manager: TaskManager = app.state.task_manager
        traces: TraceManager = app.state.trace_manager
        return {
            "tasks": [
                {
                    "task_id": task.task_id,
                    "agent_id": task.agent_id,
                    "agent_type": task.agent_type,
                    "description": task.description,
                    "status": task.status,
                    "elapsed": round(task.elapsed, 3),
                    "turns": task.turns,
                    "input_tokens": task.input_tokens,
                    "output_tokens": task.output_tokens,
                    "worktree_path": task.worktree_path,
                    "worktree_branch": task.worktree_branch,
                    "error": task.error,
                }
                for task in manager.list_tasks()
            ],
            "traces": [
                {
                    "trace_id": record.trace_id,
                    "agent_id": record.agent_id,
                    "parent_agent_id": record.parent_agent_id,
                    "agent_type": record.agent_type,
                    "description": record.description,
                    "mode": record.mode,
                    "status": record.status,
                    "turns": record.turns,
                    "input_tokens": record.input_tokens,
                    "output_tokens": record.output_tokens,
                    "worktree_path": record.worktree_path,
                    "worktree_branch": record.worktree_branch,
                    "error": record.error,
                    "started_at": record.started_at,
                    "finished_at": record.finished_at,
                }
                for record in traces.list_records()
            ],
        }

    @app.post("/api/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str) -> dict:
        manager: TaskManager = app.state.task_manager
        task = manager.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="后台任务不存在")
        cancelled = manager.cancel(task_id)
        return {
            "task_id": task_id,
            "cancelled": cancelled,
            "status": task.status,
        }

    @app.get("/api/worktrees")
    async def worktrees() -> dict:
        manager: WorktreeManager = app.state.worktree_manager
        items: list[dict[str, Any]] = []
        for info in await manager.list_worktrees():
            changes = await check_worktree_changes(
                info.path,
                info.base_branch,
            )
            items.append(
                {
                    "slug": info.slug,
                    "path": str(info.path),
                    "branch": info.branch,
                    "base_branch": info.base_branch,
                    "ephemeral": info.ephemeral,
                    "changes": {
                        "has_changes": changes.has_changes,
                        "uncommitted_count": changes.uncommitted_count,
                        "untracked_count": changes.untracked_count,
                        "commits_ahead": changes.commits_ahead,
                    },
                }
            )
        return {"worktrees": items}

    @app.post("/api/worktrees/{slug:path}/remove")
    async def remove_worktree(
        slug: str,
        payload: WorktreeRemoveRequest | None = None,
    ) -> dict:
        manager: WorktreeManager = app.state.worktree_manager
        force = payload.force if payload is not None else False
        try:
            result = await manager.remove(slug, force=force)
        except WorktreeError as exc:
            if "不存在" in str(exc):
                raise HTTPException(
                    status_code=404,
                    detail=str(exc),
                ) from exc
            raise HTTPException(
                status_code=500,
                detail=str(exc),
            ) from exc
        if not result.removed:
            raise HTTPException(status_code=409, detail=result.message)
        return {
            "status": "removed",
            "slug": result.slug,
            "path": str(result.path),
            "branch": result.branch,
        }

    @app.get("/api/mcp")
    async def mcp_status() -> dict:
        return _mcp_status_payload()

    @app.post("/api/mcp/reload")
    async def mcp_reload() -> dict:
        if _is_generating(app):
            raise HTTPException(
                status_code=409,
                detail="正在生成回复或执行命令，请等待或点击停止",
            )
        try:
            result = await _reload_mcp_manager()
        except MCPConfigError as exc:
            app.state.mcp_load_error = str(exc)
            return _mcp_status_payload()
        payload = _mcp_status_payload()
        payload["errors"] = result.errors
        return payload

    @app.get("/api/knowledge")
    async def list_knowledge() -> dict:
        service: KnowledgeBaseService = app.state.knowledge_service
        docs = await asyncio.to_thread(service.list_documents, auto_sync=True)
        stats = await asyncio.to_thread(service.get_stats, auto_sync=False)
        return {
            "documents": [doc.to_dict() for doc in docs],
            "total_docs": stats["total_docs"],
            "total_chunks": stats["total_chunks"],
            "index_path": stats["index_path"],
            "index_exists": stats["index_exists"],
        }

    @app.get("/api/knowledge/search")
    async def search_knowledge_api(
        q: str = Query(default=""),
        top_k: int = Query(default=5, ge=1, le=20),
        tag: str | None = Query(default=None),
        prefix: str | None = Query(default=None),
    ) -> dict:
        service: KnowledgeBaseService = app.state.knowledge_service
        tags = [tag] if tag and tag.strip() else None
        hits = await asyncio.to_thread(
            service.search,
            q,
            top_k=top_k,
            tags=tags,
            path_prefix=prefix,
            auto_sync=True,
        )
        return {
            "query": q,
            "hits": [hit.to_dict() for hit in hits],
        }

    @app.get("/api/knowledge/doc")
    async def get_knowledge_doc(
        path: str = Query(..., min_length=1),
        start_line: int | None = Query(default=None, ge=1),
        end_line: int | None = Query(default=None, ge=1),
    ) -> dict:
        service: KnowledgeBaseService = app.state.knowledge_service
        try:
            view = await asyncio.to_thread(
                service.get_document,
                path,
                start_line=start_line,
                end_line=end_line,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return view.to_dict()

    @app.post("/api/knowledge/reindex")
    async def reindex_knowledge_api(
        payload: KnowledgeReindexRequest | None = None,
    ) -> dict:
        service: KnowledgeBaseService = app.state.knowledge_service
        force = payload.force if payload is not None else False
        stats = await asyncio.to_thread(service.sync, force=force)
        return {"stats": stats.to_dict()}

    def _resolve_session_workspace(
        session_id: str,
    ) -> tuple[Path, ProjectRecord | None]:
        """解析会话绑定的项目及其本地代码目录（未绑定时回退默认 project_root）。"""
        meta = app.state.session_manager.get_session_meta(session_id)
        project_id = meta.get("project_id")
        project = (
            app.state.session_manager.get_project(project_id)
            if project_id
            else None
        )
        if project is not None and project.path:
            candidate = Path(project.path).expanduser().resolve()
            if candidate.is_dir():
                return candidate, project
        return project_root, project

    def _build_workspace_runtime(
        target_dir: Path,
        session_conversation: ConversationManager,
    ) -> tuple[ToolRegistry, PermissionChecker, str]:
        """为绑定独立代码目录的项目会话构造隔离工具、路径沙箱与项目指令（零 os.chdir）。"""
        resolved = target_dir.resolve()
        if resolved == project_root:
            return (
                app.state.tool_registry,
                app.state.permission_checker,
                app.state.instructions,
            )

        parent_checker: PermissionChecker = app.state.permission_checker
        scoped_checker = PermissionChecker(
            sandbox=PathSandbox(resolved),
            rule_engine=parent_checker.rule_engine,
            mode=parent_checker.mode,
            detector=parent_checker.detector,
        )
        for item in parent_checker.session_allows:
            scoped_checker.add_session_allow(
                item["tool_name"],
                item["pattern"],
            )

        scoped_registry = ToolRegistry()
        parent_registry: ToolRegistry = app.state.tool_registry
        scoped_instructions = load_instructions(resolved, user_dir=user_root)
        has_agent_tool = False
        for tool in parent_registry.list_tools():
            if isinstance(tool, SubAgentTool):
                has_agent_tool = True
                continue
            scoped_registry.register(rebind_tool_work_dir(tool, resolved))
            if parent_registry.is_discovered(tool.name):
                scoped_registry.mark_discovered(tool.name)

        if has_agent_tool:
            scoped_registry.register(
                SubAgentTool(
                    scoped_registry,
                    client_getter=_current_client,
                    protocol_getter=_current_protocol,
                    work_dir=resolved,
                    permission_checker=scoped_checker,
                    agent_loader=app.state.agent_loader,
                    hook_engine=app.state.hook_engine,
                    task_manager=app.state.task_manager,
                    trace_manager=app.state.trace_manager,
                    worktree_manager=WorktreeManager(resolved),
                    parent_conversation_getter=lambda: session_conversation,
                    parent_mode_getter=lambda: app.state.mode,
                    client_resolver=_resolve_model,
                    on_event=_forward_subagent_event,
                    instructions=scoped_instructions,
                )
            )

        return scoped_registry, scoped_checker, scoped_instructions

    @app.get("/api/state")
    async def state() -> dict:
        work_dir, bound_project = _resolve_session_workspace(
            app.state.current_session.session_id
        )
        return {
            "session_id": app.state.current_session.session_id,
            "mode": app.state.mode,
            "current_provider": app.state.current_provider.name,
            "work_dir": str(work_dir),
            "project": asdict(bound_project) if bound_project else None,
            "running": _is_generating(app),
            "running_sessions": _running_session_ids(),
            "usage": dict(app.state.total_usage),
            "last_speed": app.state.last_speed,
            "context_tokens": app.state.conversation.current_tokens(),
            "context_window": app.state.current_provider.context_window,
            "messages": app.state.conversation.to_public_history(),
            "message_timestamps": app.state.current_session.load_timestamps(),
            "active_events": list(app.state.active_events),
            "pending_approvals": [
                pending.public()
                for pending in app.state.pending_approvals.values()
            ],
        }

    @app.get("/api/history")
    async def history() -> dict:
        return {"messages": app.state.conversation.to_public_history()}

    @app.post("/api/compact")
    async def compact_context(payload: CompactRequest | None = None) -> dict:
        if _is_generating(app):
            raise HTTPException(status_code=409, detail="正在生成回复，请等待或点击停止")

        focus = payload.focus if payload is not None else ""
        result = await _perform_manual_compact(focus)
        if not isinstance(result, AgentCompactNotification):
            return {"status": "skipped", "message": result.message}
        return {
            "status": "compacted",
            "before_tokens": result.before_tokens,
            "after_tokens": result.after_tokens,
            "message": result.message,
            "messages": app.state.conversation.to_public_history(),
            "message_timestamps": app.state.current_session.load_timestamps(),
        }

    @app.post("/api/command")
    async def run_command(payload: CommandRequest) -> dict:
        name, args, is_command = parse_command(payload.input)
        if not is_command:
            return {
                "handled": False,
                "command_id": "",
                "command_name": "",
                "system_messages": [],
                "state_changed": False,
                "prompt_started": False,
                "dispatched_prompt": "",
                "fork_result": None,
                "is_error": False,
            }
        if _is_generating(app) and not _command_allowed_while_generating(
            name,
            args,
        ):
            raise HTTPException(
                status_code=409,
                detail="正在生成回复或执行命令，请等待或点击停止",
            )
        result = await _execute_slash_command(payload.input, payload.effort)
        return _command_payload(result)

    @app.post("/api/provider")
    async def switch_provider(payload: ProviderSwitchRequest) -> dict[str, str]:
        if _is_generating(app):
            raise HTTPException(status_code=409, detail="正在生成回复，请等待或点击停止")
        try:
            provider = app.state.config.get_provider(payload.name)
        except ConfigError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        await app.state.client.aclose()
        app.state.client = app.state.client_factory(provider)
        app.state.current_provider = provider
        return {"current": provider.name}

    @app.post("/api/mode")
    async def switch_mode(payload: ModeRequest) -> dict[str, str]:
        if _is_generating(app):
            raise HTTPException(status_code=409, detail="正在生成回复，请等待或点击停止")
        app.state.mode = payload.mode
        app.state.permission_checker.mode = PermissionMode(payload.mode)
        return {"mode": app.state.mode}

    @app.get("/api/permissions/rules")
    async def permissions_rules() -> dict:
        checker: PermissionChecker = app.state.permission_checker
        return {
            "rules": checker.rule_engine.list_rules(),
            "session_allows": checker.session_allows,
        }

    @app.post("/api/clear")
    async def clear() -> dict[str, str]:
        if _is_generating(app):
            raise HTTPException(status_code=409, detail="正在生成回复，请等待或点击停止")
        app.state.conversation.clear()
        app.state.current_session.clear()
        _reset_runtime_state(clear_conversation=False)
        await _fire_session_transition_hooks()
        return {"status": "cleared"}

    @app.get("/api/sessions")
    async def list_sessions() -> dict:
        return {
            "current": app.state.current_session.session_id,
            "running_sessions": _running_session_ids(),
            "projects": [
                asdict(project)
                for project in app.state.session_manager.list_projects()
            ],
            "sessions": [
                asdict(summary)
                for summary in app.state.session_manager.list_sessions()
            ],
        }

    def _is_current_session_empty() -> bool:
        if _is_session_running(app.state.current_session.session_id):
            return False
        if app.state.conversation.get_messages():
            return False
        return len(app.state.current_session.load_messages()) == 0

    async def _create_or_reuse_session(
        project_id: str | None = None,
    ) -> tuple[str, bool]:
        """当前会话或同项目下已存在空闲空会话时直接复用，防止反复点击创建一堆空会话。"""
        target_pid = (project_id or "").strip() or None
        if (
            target_pid is not None
            and app.state.session_manager.get_project(target_pid) is None
        ):
            raise HTTPException(status_code=404, detail="项目不存在")

        current_meta = app.state.session_manager.get_session_meta(
            app.state.current_session.session_id
        )
        if (
            _is_current_session_empty()
            and current_meta.get("project_id") == target_pid
        ):
            _reset_runtime_state(clear_conversation=True)
            await _fire_session_transition_hooks()
            return app.state.current_session.session_id, True

        for summary in app.state.session_manager.list_sessions():
            if (
                summary.message_count == 0
                and summary.project_id == target_pid
                and not _is_session_running(summary.session_id)
            ):
                existing = app.state.session_manager.get_session(
                    summary.session_id
                )
                if existing is not None:
                    app.state.current_session = existing
                    _reset_runtime_state(clear_conversation=True)
                    await _fire_session_transition_hooks()
                    return existing.session_id, True

        session = app.state.session_manager.create_session(
            project_id=target_pid
        )
        app.state.current_session = session
        _reset_runtime_state(clear_conversation=True)
        await _fire_session_transition_hooks()
        return session.session_id, False

    def _switch_to_session_sync(session_id: str) -> tuple[Any, bool]:
        """切换到指定会话；若目标正在后台运行则直接挂载其内存运行态。"""
        run = app.state.session_runs.get(session_id)
        if run is not None and (run.task is None or not run.task.done()):
            app.state.current_session = run.session
            app.state.conversation = run.conversation
            _bind_current_run_views()
            return run.session, True

        target_conversation = (
            ConversationManager()
            if _running_session_ids()
            else app.state.conversation
        )
        session = app.state.session_manager.load_into_conversation(
            session_id,
            target_conversation,
        )
        app.state.conversation = target_conversation
        app.state.current_session = session
        _reset_runtime_state(clear_conversation=False)
        return session, False

    async def _delete_session_internal(
        session_id: str,
    ) -> tuple[bool, bool]:
        """删除指定会话；若删的是当前会话，自动切换到最近会话或新建空白会话。"""
        is_current = session_id == app.state.current_session.session_id
        deleted = app.state.session_manager.delete_session(session_id)
        if not deleted:
            return False, False

        if is_current:
            remaining = app.state.session_manager.list_sessions()
            if remaining:
                _switch_to_session_sync(remaining[0].session_id)
            else:
                next_session = app.state.session_manager.create_session()
                app.state.current_session = next_session
                _reset_runtime_state(clear_conversation=True)
            await _fire_session_transition_hooks()

        return True, is_current

    @app.post("/api/sessions")
    async def create_session(
        payload: SessionCreateRequest | None = None,
    ) -> dict[str, Any]:
        if bool(getattr(app.state, "running_command", False)):
            raise HTTPException(status_code=409, detail="正在执行命令，请等待完成")
        project_id = payload.project_id if payload is not None else None
        session_id, reused = await _create_or_reuse_session(
            project_id=project_id
        )
        return {
            "session_id": session_id,
            "reused": reused,
            "project_id": (project_id or "").strip() or None,
        }

    @app.post("/api/sessions/undo")
    async def undo_last_turn() -> dict[str, Any]:
        if _is_generating(app) or bool(getattr(app.state, "running_command", False)):
            raise HTTPException(
                status_code=409,
                detail="正在生成回复或执行命令，请先停止后再撤销",
            )
        restored = app.state.current_session.pop_last_turn()
        if restored is None:
            detail = (
                "压缩后的历史摘要不支持继续撤销"
                if app.state.conversation.message_count > 0
                else "当前会话没有可撤销的对话"
            )
            raise HTTPException(status_code=400, detail=detail)

        app.state.conversation.replace_history(
            app.state.current_session.load_messages()
        )
        app.state.active_events = []
        if app.state.conversation.message_count == 0:
            app.state.last_speed = None

        return {
            "undone": True,
            "session_id": app.state.current_session.session_id,
            "user_message": restored,
            "messages": app.state.conversation.to_public_history(),
            "message_timestamps": app.state.current_session.load_timestamps(),
            "context_tokens": app.state.conversation.current_tokens(),
            "context_window": app.state.current_provider.context_window,
        }

    @app.patch("/api/sessions/{session_id}")
    async def update_session(
        session_id: str,
        payload: SessionUpdateRequest,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if "pinned" in payload.model_fields_set:
            kwargs["pinned"] = payload.pinned
        if "project_id" in payload.model_fields_set:
            kwargs["project_id"] = payload.project_id
        try:
            updated = app.state.session_manager.update_session_meta(
                session_id,
                **kwargs,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="会话不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"session_id": session_id, **updated}

    @app.get("/api/projects")
    async def list_projects() -> dict[str, Any]:
        return {
            "projects": [
                asdict(project)
                for project in app.state.session_manager.list_projects()
            ]
        }

    @app.post("/api/projects")
    async def create_project(payload: ProjectCreateRequest) -> dict[str, Any]:
        try:
            record = app.state.session_manager.create_project(
                name=payload.name,
                path=payload.path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"project": asdict(record)}

    @app.delete("/api/projects/{project_id}")
    async def delete_project(project_id: str) -> dict[str, Any]:
        deleted = app.state.session_manager.delete_project(project_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="项目不存在")
        return {"deleted": project_id}

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, Any]:
        if _is_session_running(session_id):
            raise HTTPException(
                status_code=409,
                detail="该会话正在生成回复，请先停止后再删除",
            )
        if bool(getattr(app.state, "running_command", False)):
            raise HTTPException(status_code=409, detail="正在执行命令，请等待完成")
        deleted, switched = await _delete_session_internal(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在")
        return {
            "deleted": session_id,
            "current": app.state.current_session.session_id,
            "switched": switched,
            "running": _is_generating(app),
            "running_sessions": _running_session_ids(),
            "messages": app.state.conversation.to_public_history(),
            "message_timestamps": app.state.current_session.load_timestamps(),
            "active_events": list(app.state.active_events),
            "pending_approvals": [
                pending.public()
                for pending in app.state.pending_approvals.values()
            ],
        }

    @app.post("/api/sessions/{session_id}/load")
    async def load_session(session_id: str) -> dict:
        if bool(getattr(app.state, "running_command", False)):
            raise HTTPException(status_code=409, detail="正在执行命令，请等待完成")
        try:
            session, is_running = _switch_to_session_sync(session_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="会话不存在") from exc

        if not is_running:
            await _fire_session_transition_hooks()
        return {
            "session_id": session.session_id,
            "running": is_running,
            "running_sessions": _running_session_ids(),
            "messages": app.state.conversation.to_public_history(),
            "message_timestamps": app.state.current_session.load_timestamps(),
            "active_events": list(app.state.active_events),
            "pending_approvals": [
                pending.public()
                for pending in app.state.pending_approvals.values()
            ],
        }

    async def _broadcast(payload: dict[str, Any]) -> None:
        """向所有活跃连接广播；死连接自动剔除，绝不影响后台任务。"""
        for connection in list(app.state.connections):
            try:
                await connection.send_json(payload)
            except Exception:
                app.state.connections.discard(connection)

    def _resolve_approval(
        request_id: str,
        payload: ApprovalRequest,
    ) -> tuple[str, str]:
        owner_map: dict[str, PendingApproval] | None = None
        pending = app.state.pending_approvals.get(request_id)
        if pending is not None:
            owner_map = app.state.pending_approvals
        else:
            for run in app.state.session_runs.values():
                candidate = run.pending_approvals.get(request_id)
                if candidate is not None:
                    pending = candidate
                    owner_map = run.pending_approvals
                    break
        if pending is None or owner_map is None:
            if request_id in app.state.resolved_approvals:
                return "conflict", "该审批已被处理"
            return "not_found", "审批请求不存在或已过期"
        if pending.future.done():
            owner_map.pop(request_id, None)
            app.state.resolved_approvals.add(request_id)
            return "conflict", "该审批已被处理"
        pending.future.set_result(
            ApprovalDecision(
                action=payload.action,
                updated_arguments=payload.updated_arguments,
                feedback=payload.feedback,
            )
        )
        owner_map.pop(request_id, None)
        app.state.resolved_approvals.add(request_id)
        return "ok", ""

    @app.post("/api/approvals/{request_id}")
    async def resolve_approval(
        request_id: str,
        payload: ApprovalRequest,
    ) -> dict[str, str]:
        status, detail = _resolve_approval(request_id, payload)
        if status == "not_found":
            raise HTTPException(status_code=404, detail=detail)
        if status == "conflict":
            raise HTTPException(status_code=409, detail=detail)
        await _broadcast(
            {
                "type": "approval_resolved",
                "request_id": request_id,
                "action": payload.action,
            }
        )
        return {
            "status": "resolved",
            "request_id": request_id,
            "action": payload.action,
        }

    def _cancel_pending_approvals(
        approvals: dict[str, PendingApproval] | None = None,
    ) -> None:
        target = (
            approvals
            if approvals is not None
            else app.state.pending_approvals
        )
        for pending in list(target.values()):
            if not pending.future.done():
                pending.future.cancel()
        target.clear()

    async def _perform_manual_compact(
        focus: str,
    ) -> AgentCompactNotification | AgentError:
        session = app.state.current_session
        provider = app.state.current_provider
        agent = Agent(
            client=app.state.client,
            registry=app.state.tool_registry,
            protocol=provider.protocol,
            mode=app.state.mode,
            work_dir=project_root,
            context_window=provider.context_window,
            sessions_dir=app.state.session_manager.sessions_dir,
            session_id=session.session_id,
            transcript_path=str(session.path),
            enable_context_compression=True,
            compact_breaker=app.state.compact_breaker,
            recovery_state=app.state.recovery_state,
            active_skills=app.state.active_skills,
            active_skill_tools=app.state.active_skill_tools,
            hook_engine=app.state.hook_engine,
        )
        result = await agent.manual_compact(app.state.conversation, focus=focus)
        if isinstance(result, AgentCompactNotification):
            if result.boundary is not None:
                session.append_compact_boundary(
                    result.boundary.summary,
                    list(result.boundary.keep),
                    result.boundary.summary_content,
                )
            await _broadcast(
                {
                    "type": "compact",
                    "before_tokens": result.before_tokens,
                    "after_tokens": result.after_tokens,
                    "message": result.message,
                }
            )
        return result

    def _command_allowed_while_generating(name: str, args: str) -> bool:
        command = app.state.command_registry.find(name)
        primary = command.name if command is not None else name
        stripped_args = args.strip()
        if primary == "help":
            return True
        if primary in {"status", "memory", "skills", "hooks", "mcp"}:
            return not stripped_args
        if primary == "permission":
            return not stripped_args
        if primary == "session":
            return (
                not stripped_args
                or stripped_args.lower() == "list"
            )
        if primary == "tasks":
            parts = stripped_args.split()
            return (
                not parts
                or (
                    len(parts) == 2
                    and parts[0].lower() == "cancel"
                )
            )
        if primary == "worktree":
            return (
                not stripped_args
                or stripped_args.lower() == "list"
            )
        return False

    def _command_payload(result: CommandResult) -> dict[str, Any]:
        return {
            "handled": result.handled,
            "command_id": result.command_id,
            "command_name": result.command_name,
            "system_messages": result.system_messages,
            "state_changed": result.state_changed,
            "prompt_started": result.prompt_started,
            "dispatched_prompt": result.dispatched_prompt,
            "fork_result": result.fork_result,
            "is_error": result.is_error,
        }

    def _mcp_status_payload() -> dict[str, Any]:
        manager: MCPManager = app.state.mcp_manager
        registry: ToolRegistry = app.state.tool_registry
        deferred_names = registry.get_deferred_tool_names(
            include_discovered=True
        )
        discovered = [
            name
            for name in deferred_names
            if registry.is_discovered(name)
        ]
        return {
            "servers": [
                {
                    "name": status.name,
                    "transport": status.transport,
                    "status": status.status,
                    "tool_names": list(status.tool_names),
                    "error": status.error,
                }
                for status in manager.list_server_statuses()
            ],
            "deferred_count": len(deferred_names),
            "discovered_count": len(discovered),
            "load_error": app.state.mcp_load_error,
        }

    async def _reload_mcp_manager():
        manager: MCPManager = app.state.mcp_manager
        configs = (
            manager.configs
            if app.state.mcp_manager_injected
            else _load_mcp_configs()
        )
        result = await manager.reload(
            app.state.tool_registry,
            configs,
        )
        app.state.mcp_load_error = (
            "; ".join(result.errors) if result.errors else None
        )
        return result

    class _WebCommandController:
        """把命令控制协议桥接到 FastAPI / WebSocket 状态。"""

        def __init__(
            self,
            command_id: str,
            effort: EffortLevel = "medium",
        ) -> None:
            self.command_id = command_id
            self.effort = effort
            self.system_messages: list[str] = []
            self.state_changed = False
            self.prompt_started = False
            self.dispatched_prompt = ""
            self.fork_result: str | None = None

        async def emit_system_message(self, text: str) -> None:
            self.system_messages.append(text)

        async def send_user_message(self, text: str) -> None:
            if _is_generating(app):
                raise CommandError("正在生成回复，请等待或点击停止")
            self.prompt_started = True
            self.dispatched_prompt = text
            await _broadcast(
                {
                    "type": "user_message",
                    "command_id": self.command_id,
                    "content": text,
                }
            )
            _start_agent_turn(text, self.effort)

        async def set_mode(self, mode: AgentMode) -> None:
            app.state.mode = mode
            app.state.permission_checker.mode = PermissionMode(mode)
            await _broadcast({"type": "mode_changed", "mode": mode})

        async def clear_session(self) -> None:
            app.state.current_session.clear()
            _reset_runtime_state(clear_conversation=True)
            await _fire_session_transition_hooks()

        async def compact_context(self, focus: str = "") -> str:
            result = await _perform_manual_compact(focus)
            return result.message

        async def list_sessions_text(self) -> str:
            summaries = app.state.session_manager.list_sessions()
            current = app.state.current_session.session_id
            if not summaries:
                return "暂无历史会话。"
            lines = ["## 历史会话"]
            for summary in summaries:
                marker = "*" if summary.session_id == current else "-"
                lines.append(
                    f"{marker} {summary.session_id} | {summary.title} "
                    f"({summary.message_count} 条)"
                )
            return "\n".join(lines)

        async def create_new_session(self) -> str:
            session_id, _reused = await _create_or_reuse_session()
            return session_id

        async def load_session_by_id(self, session_id: str) -> str:
            try:
                session, is_running = _switch_to_session_sync(session_id)
            except FileNotFoundError as exc:
                raise CommandError(f"会话不存在: {session_id}") from exc
            if not is_running:
                await _fire_session_transition_hooks()
            return f"已加载会话: {session.session_id}"

        async def delete_session_by_id(self, session_id: str = "") -> str:
            target = session_id.strip() or app.state.current_session.session_id
            if _is_session_running(target):
                raise CommandError("该会话正在生成回复，请先停止后再删除")
            deleted, switched = await _delete_session_internal(target)
            if not deleted:
                raise CommandError(f"会话不存在: {target}")
            if switched:
                return (
                    f"已删除会话: {target}，"
                    f"当前会话切换为: {app.state.current_session.session_id}"
                )
            return f"已删除会话: {target}"

        async def get_status_text(self) -> str:
            provider = app.state.current_provider
            usage = app.state.total_usage
            skills = ", ".join(sorted(app.state.active_skills)) or "无"
            return "\n".join(
                [
                    "## 当前状态",
                    f"- 会话: {app.state.current_session.session_id}",
                    f"- 模型: {provider.name} / {provider.model}",
                    f"- 权限模式: {app.state.mode}",
                    f"- 上下文: "
                    f"{app.state.conversation.current_tokens():,} / "
                    f"{provider.context_window:,} tokens",
                    f"- 累计用量: input={usage['input_tokens']:,} "
                    f"output={usage['output_tokens']:,}",
                    f"- 缓存: read={usage['cache_read_tokens']:,} "
                    f"creation={usage['cache_creation_tokens']:,}",
                    f"- 已激活 Skill: {skills}",
                    f"- 已加载 Hook: {len(app.state.hook_engine.hooks)}",
                ]
            )

        async def list_tasks_text(self) -> str:
            manager: TaskManager = app.state.task_manager
            traces: TraceManager = app.state.trace_manager
            lines = ["## 后台 SubAgent 任务"]
            tasks = manager.list_tasks()
            if tasks:
                for task in tasks:
                    line = (
                        f"- {task.task_id} agent={task.agent_type} "
                        f"status={task.status} "
                        f"elapsed={task.elapsed:.2f}s "
                        f"turns={task.turns}"
                    )
                    if task.worktree_path:
                        line += f" worktree={task.worktree_path}"
                    lines.append(line)
            else:
                lines.append("（暂无后台任务）")

            lines.append("## 最近 Trace")
            records = traces.list_records()
            if records:
                for record in records[-10:]:
                    lines.append(
                        f"- {record.agent_id} "
                        f"[{record.agent_type}] "
                        f"status={record.status} "
                        f"turns={record.turns}"
                    )
            else:
                lines.append("（暂无 Trace 记录）")
            return "\n".join(lines)

        async def cancel_task_by_id(self, task_id: str) -> str:
            manager: TaskManager = app.state.task_manager
            task = manager.get(task_id)
            if task is None:
                raise CommandError(f"任务不存在: {task_id}")
            if not manager.cancel(task_id):
                return (
                    f"任务 {task_id} 当前状态为 {task.status}，"
                    "无需取消。"
                )
            return f"已取消任务: {task_id}"

        async def list_worktrees_text(self) -> str:
            manager: WorktreeManager = app.state.worktree_manager
            infos = await manager.list_worktrees()
            lines = ["## Worktrees"]
            if not infos:
                lines.append("（暂无受管 Worktree）")
                return "\n".join(lines)
            for info in infos:
                changes = await check_worktree_changes(
                    info.path,
                    info.base_branch,
                )
                lines.append(
                    f"- {info.slug} | branch={info.branch} "
                    f"| path={info.path} "
                    f"| changes={changes.has_changes}"
                )
            return "\n".join(lines)

        async def manage_worktree(self, action: str, args: str) -> str:
            manager: WorktreeManager = app.state.worktree_manager
            if action == "create":
                slug = args.strip()
                if not slug:
                    raise CommandError(
                        "用法: /worktree create <slug>"
                    )
                try:
                    info = await manager.create(slug)
                except WorktreeError as exc:
                    raise CommandError(str(exc)) from exc
                return (
                    f"已创建 Worktree: {info.slug} -> "
                    f"{info.path} ({info.branch})"
                )
            if action == "remove":
                tokens = args.split()
                force = "--force" in tokens
                slug = next(
                    (
                        token
                        for token in tokens
                        if not token.startswith("-")
                    ),
                    "",
                )
                if not slug:
                    raise CommandError(
                        "用法: /worktree remove <slug> [--force]"
                    )
                try:
                    result = await manager.remove(
                        slug,
                        force=force,
                    )
                except WorktreeError as exc:
                    raise CommandError(str(exc)) from exc
                if result.removed:
                    return f"已移除 Worktree: {result.slug}"
                return result.message
            raise CommandError(
                "用法: /worktree "
                "[list|create <slug>|remove <slug> [--force]]"
            )

        async def get_memory_text(self) -> str:
            store: MemoryStore = app.state.memory_store
            entries = store.list_entries()
            lines = ["## 自动记忆"]
            if entries:
                for entry in entries:
                    lines.append(
                        f"- {entry.name} [{entry.type}/{entry.scope}] "
                        f"{entry.description}"
                    )
            else:
                lines.append("（暂无持久化记忆）")
            prompt = store.build_memory_prompt()
            if prompt:
                lines.append("\n### MEMORY 索引摘要\n" + prompt)
            return "\n".join(lines)

        async def get_permissions_text(self) -> str:
            checker: PermissionChecker = app.state.permission_checker
            lines = [f"当前权限模式: {checker.mode.value}", "## 规则"]
            rules = checker.rule_engine.list_rules()
            if rules:
                for rule in rules:
                    lines.append(
                        f"- [{rule['source']}] {rule['effect']} "
                        f"{rule['rule']}"
                    )
            else:
                lines.append("（无持久化规则）")
            lines.append("## 本会话放行")
            session_allows = checker.session_allows
            if session_allows:
                for item in session_allows:
                    lines.append(
                        f"- {item['tool_name']}({item['pattern']})"
                    )
            else:
                lines.append("（无）")
            return "\n".join(lines)

        async def reload_skills(self) -> str:
            loader: SkillLoader = app.state.skill_loader
            try:
                loaded = loader.reload(app.state.tool_registry)
            except SkillValidationError as exc:
                raise CommandError(
                    f"Skill 热重载失败（已保留旧缓存）: {exc}"
                ) from exc
            register_skill_commands(
                app.state.command_registry,
                loader,
            )
            return f"已重载 {len(loaded)} 个 Skill，并刷新快捷命令。"

        async def reload_hooks(self) -> str:
            try:
                new_engine = _build_hook_engine()
            except HookConfigError as exc:
                raise CommandError(
                    f"Hook 重载失败（已保留旧配置）: {exc}"
                ) from exc
            old_engine = app.state.hook_engine
            new_engine.agent_runner = app.state.hook_agent_runner
            app.state.hook_engine = new_engine
            app.state.hook_load_error = None
            app.state.skill_executor.hook_engine = new_engine
            agent_tool = app.state.tool_registry.get("agent")
            if isinstance(agent_tool, SubAgentTool):
                agent_tool.hook_engine = new_engine
            await old_engine.aclose()
            return f"已重载 {len(new_engine.hooks)} 个 Hook。"

        async def get_mcp_text(self) -> str:
            payload = _mcp_status_payload()
            lines = ["## MCP Servers"]
            if not payload["servers"]:
                lines.append("（未配置 MCP Server）")
            for status in payload["servers"]:
                line = (
                    f"- {status['name']} [{status['transport']}] "
                    f"{status['status']} "
                    f"tools={len(status['tool_names'])}"
                )
                if status["error"]:
                    line += f" error={status['error']}"
                lines.append(line)
            lines.append(
                "\nDeferred tools: "
                f"{payload['deferred_count']}, "
                f"discovered: {payload['discovered_count']}"
            )
            if payload["load_error"]:
                lines.append(f"Load error: {payload['load_error']}")
            return "\n".join(lines)

        async def reload_mcp(self) -> str:
            try:
                result = await _reload_mcp_manager()
            except MCPConfigError as exc:
                raise CommandError(
                    f"MCP 配置加载失败（已保留旧连接）: {exc}"
                ) from exc
            lines = [
                f"已重载 {len(result.servers)} 个 MCP Server，"
                f"注册 {len(result.tools)} 个工具。"
            ]
            if result.errors:
                lines.append("错误: " + "; ".join(result.errors))
            return "\n".join(lines)

        async def run_fork_skill(self, skill: SkillDef, args: str) -> str:
            app.state.running_command = True
            try:
                result = await app.state.skill_executor.execute_fork(
                    skill,
                    args,
                    app.state.conversation,
                )
            finally:
                app.state.running_command = False
            self.fork_result = result.output
            return result.output

        def mark_state_changed(self) -> None:
            self.state_changed = True

    async def _execute_slash_command(
        text: str,
        effort: EffortLevel = "medium",
    ) -> CommandResult:
        command_id = uuid.uuid4().hex
        controller = _WebCommandController(command_id, effort)
        result = await dispatch_command(
            text,
            app.state.command_registry,
            controller,
            skill_loader=app.state.skill_loader,
            skill_executor=app.state.skill_executor,
            hook_engine=app.state.hook_engine,
        )
        result.command_id = command_id
        await _broadcast({"type": "command_result", **_command_payload(result)})
        return result


    def _start_agent_turn(
        content: str,
        effort: EffortLevel = "medium",
    ) -> asyncio.Task[None]:
        session = app.state.current_session
        conversation_manager = app.state.conversation
        run = SessionRun(
            session=session,
            conversation=conversation_manager,
            cancel_event=asyncio.Event(),
        )
        app.state.session_runs[session.session_id] = run
        task = asyncio.create_task(_run_agent_turn(run, content, effort))
        run.task = task
        _bind_current_run_views()
        return task

    async def _run_agent_turn(
        run: SessionRun,
        content: str,
        effort: EffortLevel = "medium",
    ) -> None:
        conversation_manager = run.conversation
        session = run.session
        provider = app.state.current_provider
        cancel_event = run.cancel_event

        def _is_viewing() -> bool:
            return app.state.current_session.session_id == session.session_id

        def _on_message(message: Message) -> None:
            # 已提交进历史的内容由 state.messages 负责渲染，
            # 清掉本会话 active_events 避免切回或重连时同一轮内容被回放两次。
            session.append_message(message)
            run.active_events.clear()

        scoped_work_dir, _bound_project = _resolve_session_workspace(
            session.session_id
        )
        scoped_registry, scoped_checker, scoped_instructions = (
            _build_workspace_runtime(scoped_work_dir, conversation_manager)
        )

        agent = Agent(
            client=app.state.client,
            registry=scoped_registry,
            protocol=provider.protocol,
            mode=app.state.mode,
            on_message=_on_message,
            permission_checker=scoped_checker,
            work_dir=scoped_work_dir,
            instructions=scoped_instructions,
            memory_store=app.state.memory_store,
            skill_loader=app.state.skill_loader,
            active_skills=app.state.active_skills,
            use_structured_prompt=True,
            context_window=provider.context_window,
            sessions_dir=app.state.session_manager.sessions_dir,
            session_id=session.session_id,
            transcript_path=str(session.path),
            enable_context_compression=True,
            compact_breaker=app.state.compact_breaker,
            recovery_state=app.state.recovery_state,
            active_skill_tools=app.state.active_skill_tools,
            hook_engine=app.state.hook_engine,
            mcp_instructions=(
                app.state.mcp_manager.get_server_instructions()
            ),
            agent_loader=app.state.agent_loader,
            task_manager=app.state.task_manager,
        )

        user_message = conversation_manager.add_user_message(content)
        session.append_message(user_message)

        async def emit(payload: dict[str, Any]) -> None:
            if payload["type"] in ACTIVE_EVENT_TYPES:
                run.active_events.append(payload)
            if _is_viewing():
                await _broadcast(payload)

        turns_completed = 0
        turn_start = time.perf_counter()
        turn_first_token_at: float | None = None
        total_gen_elapsed = 0.0
        total_gen_output_tokens = 0
        try:
            async for event in agent.run(
                conversation_manager,
                effort=effort,
                cancel_event=cancel_event,
            ):
                if isinstance(event, AgentThinkingDelta):
                    if turn_first_token_at is None:
                        turn_first_token_at = time.perf_counter()
                    await emit({"type": "thinking_delta", "text": event.text})
                elif isinstance(event, AgentTextDelta):
                    if turn_first_token_at is None:
                        turn_first_token_at = time.perf_counter()
                    await emit({"type": "text_delta", "text": event.text})
                elif isinstance(event, AgentToolCallStart):
                    if turn_first_token_at is None:
                        turn_first_token_at = time.perf_counter()
                    await emit(
                        {
                            "type": "tool_call_start",
                            "tool_id": event.tool_id,
                            "tool_name": event.tool_name,
                        }
                    )
                elif isinstance(event, AgentToolUse):
                    await emit(
                        {
                            "type": "tool_use",
                            "tool_id": event.tool_id,
                            "tool_name": event.tool_name,
                            "arguments": event.arguments,
                        }
                    )
                elif isinstance(event, AgentPermissionRequest):
                    pending = PendingApproval(
                        request_id=event.request_id,
                        tool_id=event.tool_id,
                        tool_name=event.tool_name,
                        arguments=event.arguments,
                        description=event.description,
                        reason=event.reason,
                        allow_persist=event.allow_persist,
                        future=event.future,
                    )
                    run.pending_approvals[event.request_id] = pending
                    if _is_viewing():
                        await _broadcast(
                            {"type": "approval_request", **pending.public()}
                        )
                    else:
                        await _broadcast(
                            {
                                "type": "session_updated",
                                "session_id": session.session_id,
                                "running": True,
                            }
                        )
                elif isinstance(event, AgentToolResult):
                    # 工具执行完成后重置下一轮 LLM 计时起点，不把工具耗时算入生成速率。
                    turn_start = time.perf_counter()
                    turn_first_token_at = None
                    await emit(
                        {
                            "type": "tool_result",
                            "tool_id": event.tool_id,
                            "tool_name": event.tool_name,
                            "output": event.output,
                            "is_error": event.is_error,
                            "elapsed": round(event.elapsed, 3),
                        }
                    )
                elif isinstance(event, AgentTurnComplete):
                    turns_completed = event.turn
                    now = time.perf_counter()
                    decode_elapsed = (
                        now - turn_first_token_at
                        if turn_first_token_at is not None
                        else 0.0
                    )
                    gen_elapsed = max(
                        0.001,
                        decode_elapsed
                        if decode_elapsed >= 0.005
                        else (now - turn_start),
                    )
                    turn_tps = (
                        round(event.output_tokens / gen_elapsed, 1)
                        if event.output_tokens > 0
                        else 0.0
                    )
                    if event.output_tokens > 0:
                        total_gen_output_tokens += event.output_tokens
                        total_gen_elapsed += gen_elapsed
                    turn_speed = {
                        "tokens_per_sec": turn_tps,
                        "output_tokens": event.output_tokens,
                        "elapsed": round(gen_elapsed, 3),
                    }
                    if _is_viewing():
                        app.state.last_speed = turn_speed
                    turn_start = now
                    turn_first_token_at = None
                    await emit(
                        {
                            "type": "turn_complete",
                            "turn": event.turn,
                            "usage": {
                                "input_tokens": event.input_tokens,
                                "output_tokens": event.output_tokens,
                                "cache_read_tokens": event.cache_read_tokens,
                                "cache_creation_tokens": event.cache_creation_tokens,
                            },
                            "speed": turn_speed,
                        }
                    )
                elif isinstance(event, AgentError):
                    if _is_viewing():
                        await _broadcast(
                            {"type": "error", "message": event.message}
                        )
                elif isinstance(event, AgentHookNotification):
                    await emit(
                        {
                            "type": "hook_notification",
                            "hook_id": event.hook_id,
                            "event": event.event,
                            "output": event.output,
                            "success": event.success,
                            "rejected": event.rejected,
                        }
                    )
                elif isinstance(event, AgentCompactNotification):
                    if event.boundary is not None:
                        session.append_compact_boundary(
                            event.boundary.summary,
                            list(event.boundary.keep),
                            event.boundary.summary_content,
                        )
                    await emit(
                        {
                            "type": "compact",
                            "before_tokens": event.before_tokens,
                            "after_tokens": event.after_tokens,
                            "message": event.message,
                        }
                    )
                elif isinstance(event, AgentSubAgentEvent):
                    await emit(_subagent_event_payload(event))
                elif isinstance(event, AgentLoopComplete):
                    app.state.total_usage["input_tokens"] += (
                        event.total_input_tokens
                    )
                    app.state.total_usage["output_tokens"] += (
                        event.total_output_tokens
                    )
                    app.state.total_usage["cache_read_tokens"] += (
                        event.total_cache_read_tokens
                    )
                    app.state.total_usage["cache_creation_tokens"] += (
                        event.total_cache_creation_tokens
                    )
                    if event.stop_reason in ("error", "cancelled"):
                        # 首轮空回复就失败/取消时，仅移除刚写入的孤立 user 记录，
                        # 保留更早的原始日志与 compact_boundary 供审计/恢复。
                        if conversation_manager.pop_last_if_user() is not None:
                            session.pop_last_record()
                    if event.stop_reason != "error":
                        overall_tps = (
                            round(
                                total_gen_output_tokens / total_gen_elapsed,
                                1,
                            )
                            if total_gen_output_tokens > 0
                            and total_gen_elapsed > 0
                            else 0.0
                        )
                        overall_speed = {
                            "tokens_per_sec": overall_tps,
                            "output_tokens": total_gen_output_tokens,
                            "elapsed": round(total_gen_elapsed, 3),
                        }
                        if total_gen_output_tokens > 0 and _is_viewing():
                            app.state.last_speed = overall_speed
                        await _flush_subagent_events()
                        if _is_viewing():
                            await _broadcast(
                                {
                                    "type": "done",
                                    "usage": dict(app.state.total_usage),
                                    "speed": overall_speed,
                                    "cancelled": (
                                        event.stop_reason == "cancelled"
                                    ),
                                    "stop_reason": event.stop_reason,
                                    "total_turns": event.total_turns,
                                }
                            )
        except asyncio.CancelledError:
            if conversation_manager.pop_last_if_user() is not None:
                session.pop_last_record()
            if _is_viewing():
                with contextlib.suppress(Exception):
                    await _broadcast(
                        {
                            "type": "done",
                            "usage": dict(app.state.total_usage),
                            "cancelled": True,
                            "stop_reason": "cancelled",
                            "total_turns": turns_completed,
                        }
                    )
            raise
        except Exception as exc:  # noqa: BLE001 - 兜底，避免任务静默崩溃
            if _is_viewing():
                with contextlib.suppress(Exception):
                    await _broadcast({"type": "error", "message": str(exc)})
        finally:
            _cancel_pending_approvals(run.pending_approvals)
            if app.state.session_runs.get(session.session_id) is run:
                app.state.session_runs.pop(session.session_id, None)
            _bind_current_run_views()
            if not _is_viewing():
                with contextlib.suppress(Exception):
                    await _broadcast(
                        {
                            "type": "session_updated",
                            "session_id": session.session_id,
                            "running": False,
                        }
                    )

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        app.state.connections.add(websocket)
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    await websocket.send_json(
                        {"type": "error", "message": "无效的 JSON 消息"}
                    )
                    continue
                if not isinstance(data, dict):
                    await websocket.send_json(
                        {"type": "error", "message": "消息格式不正确"}
                    )
                    continue

                message_type = data.get("type")
                if message_type == "ping":
                    await websocket.send_json({"type": "pong"})
                elif message_type == "cancel":
                    # 协作式取消 + 强制中断，覆盖慢流与长耗时工具。
                    if _is_generating(app):
                        if app.state.cancel_event is not None:
                            app.state.cancel_event.set()
                        task = app.state.active_task
                        if task is not None and not task.done():
                            task.cancel()
                elif message_type == "approval_response":
                    request_id = data.get("request_id")
                    action = data.get("action")
                    updated_arguments = data.get("updated_arguments")
                    feedback = data.get("feedback", "")
                    if (
                        not isinstance(request_id, str)
                        or action
                        not in (
                            "allow_once",
                            "allow_session",
                            "allow_always",
                            "deny",
                        )
                        or (
                            updated_arguments is not None
                            and not isinstance(updated_arguments, dict)
                        )
                        or not isinstance(feedback, str)
                    ):
                        await websocket.send_json(
                            {"type": "error", "message": "无效的审批响应"}
                        )
                        continue
                    payload = ApprovalRequest(
                        action=action,
                        updated_arguments=updated_arguments,
                        feedback=feedback,
                    )
                    status, detail = _resolve_approval(request_id, payload)
                    if status != "ok":
                        await websocket.send_json(
                            {"type": "error", "message": detail}
                        )
                        continue
                    await _broadcast(
                        {
                            "type": "approval_resolved",
                            "request_id": request_id,
                            "action": action,
                        }
                    )
                elif message_type == "chat":
                    content = data.get("content")
                    if not isinstance(content, str) or not content.strip():
                        await websocket.send_json(
                            {"type": "error", "message": "消息不能为空"}
                        )
                        continue
                    effort = data.get("effort", "medium")
                    if effort not in ("low", "medium", "high"):
                        await websocket.send_json(
                            {"type": "error", "message": f"无效的 effort: {effort}"}
                        )
                        continue
                    if content.strip().startswith("/"):
                        name, args, _ = parse_command(content)
                        if (
                            _is_generating(app)
                            and not _command_allowed_while_generating(
                                name,
                                args,
                            )
                        ):
                            await websocket.send_json(
                                {
                                    "type": "error",
                                    "message": (
                                        "正在生成回复或执行命令，"
                                        "请等待或点击停止"
                                    ),
                                }
                            )
                            continue
                        await _execute_slash_command(content, effort)
                        continue
                    if _is_generating(app):
                        await websocket.send_json(
                            {"type": "error", "message": "正在生成回复，请等待或点击停止"}
                        )
                        continue
                    _start_agent_turn(content, effort)
                else:
                    await websocket.send_json(
                        {"type": "error", "message": f"未知消息类型: {message_type}"}
                    )
        except WebSocketDisconnect:
            # 关键：断线只移除连接，绝不取消后台任务。
            pass
        finally:
            app.state.connections.discard(websocket)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="启动会成长的个人助手 Web 服务")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    parser.add_argument("--config", default=None, help="配置文件路径（默认 config.yaml）")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        raise SystemExit(f"配置加载失败: {exc}") from exc

    app = create_app(config)
    print(f"Local: http://localhost:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

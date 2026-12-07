"""FastAPI + WebSocket 后端：驱动 Agent、广播事件与会话恢复。"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from assistant.core.agent import Agent, AgentMode, EffortLevel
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
    PermissionChecker,
    PermissionMode,
    create_default_checker,
)
from assistant.core.session import DEFAULT_SESSIONS_DIR, SessionManager
from assistant.core.skills.executor import SkillExecutor
from assistant.core.skills.loader import SkillLoader
from assistant.core.skills.parser import SkillDef, SkillValidationError
from assistant.core.tools.load_skill import LoadSkillTool
from assistant.core.tools.registry import ToolRegistry, create_default_registry
from assistant.core.tools.save_memory import SaveMemoryTool
from assistant.core.tools.tool_search import ToolSearchTool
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
    app.state.total_usage: dict[str, int] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
    }

    def _reset_compression_state() -> None:
        """会话切换/清空时重置压缩熔断与恢复快照，避免跨会话泄漏。"""
        app.state.compact_breaker = CompactCircuitBreaker()
        app.state.recovery_state = RecoveryState()

    def _reset_runtime_state(*, clear_conversation: bool) -> None:
        if clear_conversation:
            app.state.conversation.clear()
        app.state.permission_checker.clear_session_allows()
        app.state.active_skills.clear()
        app.state.active_skill_tools.clear()
        app.state.tool_registry.reset_discovered()
        _reset_compression_state()
        app.state.total_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
        }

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

    @app.get("/api/state")
    async def state() -> dict:
        return {
            "session_id": app.state.current_session.session_id,
            "mode": app.state.mode,
            "current_provider": app.state.current_provider.name,
            "running": _is_generating(app),
            "usage": dict(app.state.total_usage),
            "context_tokens": app.state.conversation.current_tokens(),
            "context_window": app.state.current_provider.context_window,
            "messages": app.state.conversation.to_public_history(),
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
            "sessions": [
                asdict(summary)
                for summary in app.state.session_manager.list_sessions()
            ],
        }

    @app.post("/api/sessions")
    async def create_session() -> dict[str, str]:
        if _is_generating(app):
            raise HTTPException(status_code=409, detail="正在生成回复，请等待或点击停止")
        session = app.state.session_manager.create_session()
        app.state.current_session = session
        _reset_runtime_state(clear_conversation=True)
        await _fire_session_transition_hooks()
        return {"session_id": session.session_id}

    @app.post("/api/sessions/{session_id}/load")
    async def load_session(session_id: str) -> dict:
        if _is_generating(app):
            raise HTTPException(status_code=409, detail="正在生成回复，请等待或点击停止")
        try:
            session = app.state.session_manager.load_into_conversation(
                session_id,
                app.state.conversation,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="会话不存在") from exc

        app.state.current_session = session
        _reset_runtime_state(clear_conversation=False)
        await _fire_session_transition_hooks()
        return {
            "session_id": session.session_id,
            "messages": app.state.conversation.to_public_history(),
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
        pending = app.state.pending_approvals.get(request_id)
        if pending is None:
            if request_id in app.state.resolved_approvals:
                return "conflict", "该审批已被处理"
            return "not_found", "审批请求不存在或已过期"
        if pending.future.done():
            app.state.pending_approvals.pop(request_id, None)
            app.state.resolved_approvals.add(request_id)
            return "conflict", "该审批已被处理"
        pending.future.set_result(
            ApprovalDecision(
                action=payload.action,
                updated_arguments=payload.updated_arguments,
                feedback=payload.feedback,
            )
        )
        app.state.pending_approvals.pop(request_id, None)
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

    def _cancel_pending_approvals() -> None:
        for pending in list(app.state.pending_approvals.values()):
            if not pending.future.done():
                pending.future.cancel()
        app.state.pending_approvals.clear()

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
            app.state.active_task = asyncio.create_task(
                _run_agent_turn(text, self.effort)
            )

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
            session = app.state.session_manager.create_session()
            app.state.current_session = session
            _reset_runtime_state(clear_conversation=True)
            await _fire_session_transition_hooks()
            return session.session_id

        async def load_session_by_id(self, session_id: str) -> str:
            try:
                session = app.state.session_manager.load_into_conversation(
                    session_id,
                    app.state.conversation,
                )
            except FileNotFoundError as exc:
                raise CommandError(f"会话不存在: {session_id}") from exc
            app.state.current_session = session
            _reset_runtime_state(clear_conversation=False)
            await _fire_session_transition_hooks()
            return f"已加载会话: {session.session_id}"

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
            app.state.hook_engine = new_engine
            app.state.hook_load_error = None
            app.state.skill_executor.hook_engine = new_engine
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


    async def _run_agent_turn(content: str, effort: EffortLevel = "medium") -> None:
        conversation_manager: ConversationManager = app.state.conversation
        session = app.state.current_session
        provider = app.state.current_provider
        current_task = asyncio.current_task()

        app.state.active_events = []
        app.state.cancel_event = asyncio.Event()
        cancel_event = app.state.cancel_event

        def _on_message(message: Message) -> None:
            # 已提交进历史的内容由 state.messages 负责渲染，
            # 清掉 active_events 避免断线重连时同一轮内容被回放两次。
            session.append_message(message)
            app.state.active_events.clear()

        agent = Agent(
            client=app.state.client,
            registry=app.state.tool_registry,
            protocol=provider.protocol,
            mode=app.state.mode,
            on_message=_on_message,
            permission_checker=app.state.permission_checker,
            work_dir=project_root,
            instructions=app.state.instructions,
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
        )

        user_message = conversation_manager.add_user_message(content)
        session.append_message(user_message)

        async def emit(payload: dict[str, Any]) -> None:
            await _broadcast(payload)
            if payload["type"] in ACTIVE_EVENT_TYPES:
                app.state.active_events.append(payload)

        turns_completed = 0
        try:
            async for event in agent.run(
                conversation_manager,
                effort=effort,
                cancel_event=cancel_event,
            ):
                if isinstance(event, AgentThinkingDelta):
                    await emit({"type": "thinking_delta", "text": event.text})
                elif isinstance(event, AgentTextDelta):
                    await emit({"type": "text_delta", "text": event.text})
                elif isinstance(event, AgentToolCallStart):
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
                    app.state.pending_approvals[event.request_id] = pending
                    await emit(
                        {"type": "approval_request", **pending.public()}
                    )
                elif isinstance(event, AgentToolResult):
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
                        }
                    )
                elif isinstance(event, AgentError):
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
                        await _broadcast(
                            {
                                "type": "done",
                                "usage": dict(app.state.total_usage),
                                "cancelled": event.stop_reason == "cancelled",
                                "stop_reason": event.stop_reason,
                                "total_turns": event.total_turns,
                            }
                        )
        except asyncio.CancelledError:
            if conversation_manager.pop_last_if_user() is not None:
                session.pop_last_record()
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
            with contextlib.suppress(Exception):
                await _broadcast({"type": "error", "message": str(exc)})
        finally:
            _cancel_pending_approvals()
            if app.state.active_task is current_task:
                app.state.active_task = None
                app.state.cancel_event = None
                app.state.active_events = []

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
                    app.state.active_task = asyncio.create_task(
                        _run_agent_turn(content, effort)
                    )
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

"""CLI 运行时装配、命令控制器、@file 引用展开与 -p 非交互模式。"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, TextIO

from assistant.core.agent import Agent, AgentMode
from assistant.core.agents import (
    AgentDefinition,
    AgentLoader,
    TaskManager,
    TraceManager,
    filter_tools_for_agent,
)
from assistant.core.client import LLMClient, create_client
from assistant.core.commands import (
    Command,
    CommandController,
    CommandError,
    CommandRegistry,
    CommandResult,
    CommandType,
    dispatch_command,
    load_user_commands,
    register_builtin_commands,
    register_skill_commands,
)
from assistant.core.config import AppConfig, ProviderConfig, load_config
from assistant.core.context import CompactCircuitBreaker, RecoveryState
from assistant.core.conversation import ConversationManager
from assistant.core.events import (
    AgentCompactNotification,
    AgentError,
    AgentHookNotification,
    AgentLoopComplete,
    AgentPermissionRequest,
    AgentSubAgentEvent,
    AgentTextDelta,
    AgentThinkingDelta,
    AgentToolResult,
    AgentToolUse,
    AgentTurnComplete,
    ApprovalDecision,
)
from assistant.core.hooks import HookContext, HookEngine, load_hooks_from_files
from assistant.core.mcp import MCPConfigError, MCPManager, load_mcp_configs_from_files
from assistant.core.memory import MemoryStore, load_instructions
from assistant.core.permissions import PermissionChecker, PermissionMode, create_default_checker
from assistant.core.session import SessionManager
from assistant.core.skills import SkillDef, SkillExecutor, SkillLoader
from assistant.core.tools.agent_tool import SubAgentTool
from assistant.core.tools.load_skill import LoadSkillTool
from assistant.core.tools.registry import ToolRegistry, create_default_registry
from assistant.core.tools.save_memory import SaveMemoryTool
from assistant.core.tools.tool_search import ToolSearchTool
from assistant.core.worktree import WorktreeManager, cleanup_stale_worktrees
from assistant.integrations.knowledge import (
    KnowledgeBaseService,
    ReindexKnowledgeTool,
    SearchKnowledgeTool,
)

ClientFactory = Callable[[ProviderConfig], LLMClient]

MAX_AT_REF_BYTES = 10240
_AT_REF_RE = re.compile(r"@([\w./_\-]+(?:\.[\w]+)*)")
_SKIP_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "__pycache__",
    ".assistant",
    ".mewcode",
    "build",
    "dist",
    ".pytest_cache",
}


def scan_files_for_at(
    prefix: str,
    work_dir: str | Path,
    limit: int = 10,
) -> list[str]:
    """扫描 work_dir 下匹配 prefix 的相对路径，用于 @file 自动补全。"""
    root = Path(work_dir).expanduser().resolve()
    normalized = prefix.replace("\\", "/").lstrip("/")
    if ".." in normalized.split("/"):
        return []

    parent_rel = os.path.dirname(normalized) if "/" in normalized else ""
    name_prefix = os.path.basename(normalized).lower()
    base = (root / parent_rel).resolve() if parent_rel else root
    try:
        base.relative_to(root)
    except ValueError:
        return []
    if not base.is_dir():
        return []

    matches: list[str] = []
    try:
        entries = sorted(os.listdir(base))
    except OSError:
        return []

    for entry in entries:
        if entry in _SKIP_DIRS or entry.startswith("."):
            continue
        if not entry.lower().startswith(name_prefix):
            continue
        full = base / entry
        rel = f"{parent_rel}/{entry}" if parent_rel else entry
        if full.is_dir():
            rel += "/"
        matches.append(rel)
        if len(matches) >= limit:
            break
    return matches


def expand_at_refs(text: str, work_dir: str | Path) -> str:
    """将用户输入中的 @path 展开为安全沙箱内的文件内容块（禁止目录逃逸）。"""
    root = Path(work_dir).expanduser().resolve()

    def _replace(match: re.Match[str]) -> str:
        rel_path = match.group(1).replace("\\", "/")
        candidate = (root / rel_path).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return match.group(0)
        if not candidate.is_file():
            return match.group(0)
        try:
            content = candidate.read_text(encoding="utf-8", errors="replace")[:MAX_AT_REF_BYTES]
        except OSError:
            return match.group(0)
        return f"[File: {rel_path}]\n```\n{content}\n```"

    return _AT_REF_RE.sub(_replace, text)


class CLIRuntime:
    """CLI / TUI 统一运行时（与 Web 共用 assistant/core 全部内核）。"""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        config_path: str | Path | None = None,
        provider_name: str | None = None,
        mode: AgentMode = "default",
        work_dir: str | Path | None = None,
        user_data_dir: str | Path | None = None,
        sessions_dir: str | Path | None = None,
        session_id: str | None = None,
        client_factory: ClientFactory = create_client,
        tool_registry: ToolRegistry | None = None,
        permission_checker: PermissionChecker | None = None,
        hook_engine: HookEngine | None = None,
        mcp_manager: MCPManager | None = None,
    ) -> None:
        self.config = config if config is not None else load_config(config_path)
        self.client_factory = client_factory
        self.project_root = (
            Path(work_dir).expanduser().resolve()
            if work_dir is not None
            else Path.cwd().resolve()
        )
        self.user_root = (
            Path(user_data_dir).expanduser().resolve()
            if user_data_dir is not None
            else (Path.home() / ".assistant").resolve()
        )

        self.current_provider = self.config.get_provider(provider_name)
        self.client: LLMClient = self.client_factory(self.current_provider)
        self.mode: AgentMode = mode
        self.conversation = ConversationManager()

        self.tool_registry = (
            tool_registry
            if tool_registry is not None
            else create_default_registry(work_dir=self.project_root)
        )
        self.permission_checker = (
            permission_checker
            if permission_checker is not None
            else create_default_checker(
                self.project_root,
                mode=PermissionMode(mode),
                user_rules_path=(
                    self.user_root / "permissions.yaml"
                    if user_data_dir is not None
                    else None
                ),
            )
        )
        self.permission_checker.mode = PermissionMode(mode)

        self.memory_store = MemoryStore(
            self.project_root,
            user_memory_dir=self.user_root / "memory",
            project_memory_dir=self.project_root / ".assistant" / "memory",
        )
        self.skill_loader = SkillLoader(
            self.project_root,
            user_skills_dir=self.user_root / "skills",
            project_skills_dir=self.project_root / ".assistant" / "skills",
        )
        self.skill_loader.load_all()
        self.instructions = load_instructions(
            self.project_root,
            user_dir=self.user_root,
        )
        self.active_skills: dict[str, str] = {}
        self.active_skill_tools: dict[str, tuple[str, ...]] = {}
        self.compact_breaker = CompactCircuitBreaker()
        self.recovery_state = RecoveryState()

        kb_dir = (self.project_root / "knowledge").resolve()
        kb_db = (
            self.user_root / "knowledge.db"
            if user_data_dir is not None
            else (self.project_root / ".assistant" / "knowledge.db")
        )
        self.knowledge_service = KnowledgeBaseService(kb_dir, kb_db)

        self.skill_executor = SkillExecutor(
            client_getter=lambda: self.client,
            protocol_getter=lambda: self.current_provider.protocol,
            registry=self.tool_registry,
            work_dir=self.project_root,
            active_skills=self.active_skills,
            active_skill_tools=self.active_skill_tools,
            permission_checker=self.permission_checker,
            recovery_state_getter=lambda: self.recovery_state,
            client_resolver=self._resolve_model,
            context_window_getter=lambda: self.current_provider.context_window,
        )

        self._register_builtin_tools()
        self.skill_loader.validate_tools(self.tool_registry)

        self.hook_load_error: str | None = None
        if hook_engine is not None:
            self.hook_engine = hook_engine
        else:
            try:
                self.hook_engine = self._build_hook_engine()
            except Exception as exc:  # noqa: BLE001
                self.hook_load_error = str(exc)
                self.hook_engine = HookEngine([], work_dir=self.project_root)
        self.skill_executor.hook_engine = self.hook_engine

        self.agent_loader = AgentLoader(
            self.project_root,
            user_agents_dir=self.user_root / "agents",
            project_agents_dir=self.project_root / ".assistant" / "agents",
        )
        self.worktree_manager = WorktreeManager(self.project_root)
        self.task_manager = TaskManager()
        self.trace_manager = TraceManager()
        self.subagent_events: list[AgentSubAgentEvent] = []
        self._subagent_callback: Callable[[AgentSubAgentEvent], Awaitable[None]] | None = None

        self._wire_hook_agent_runner()
        if self.tool_registry.get("agent") is None:
            self.tool_registry.register(
                SubAgentTool(
                    self.tool_registry,
                    client_getter=lambda: self.client,
                    protocol_getter=lambda: self.current_provider.protocol,
                    work_dir=self.project_root,
                    permission_checker=self.permission_checker,
                    agent_loader=self.agent_loader,
                    hook_engine=self.hook_engine,
                    task_manager=self.task_manager,
                    trace_manager=self.trace_manager,
                    worktree_manager=self.worktree_manager,
                    parent_conversation_getter=lambda: self.conversation,
                    parent_mode_getter=lambda: self.mode,
                    client_resolver=self._resolve_model,
                    on_event=self._forward_subagent_event,
                    instructions=self.instructions,
                )
            )

        self.mcp_load_error: str | None = None
        self._mcp_injected = mcp_manager is not None
        if mcp_manager is not None:
            self.mcp_manager = mcp_manager
        else:
            try:
                self.mcp_manager = MCPManager(self._load_mcp_configs())
            except MCPConfigError as exc:
                self.mcp_load_error = str(exc)
                self.mcp_manager = MCPManager([])

        actual_sessions_dir = (
            Path(sessions_dir).expanduser().resolve()
            if sessions_dir is not None
            else (self.project_root / ".assistant" / "sessions")
        )
        self.session_manager = SessionManager(actual_sessions_dir)
        if session_id:
            self.current_session = self.session_manager.load_into_conversation(
                session_id,
                self.conversation,
            )
        else:
            self.current_session = self.session_manager.create_session()

        self.command_registry = CommandRegistry()
        self._rebuild_commands()

        self.total_usage: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
        }
        self.last_speed: dict[str, float | int] | None = None

    def _activate_skill(self, skill: SkillDef, rendered: str) -> None:
        self.active_skills[skill.name] = rendered
        self.active_skill_tools[skill.name] = skill.allowed_tools

    def _register_builtin_tools(self) -> None:
        if self.tool_registry.get("load_skill") is None:
            self.tool_registry.register(
                LoadSkillTool(
                    self.skill_loader,
                    work_dir=self.project_root,
                    on_activate_skill=self._activate_skill,
                    skill_executor=self.skill_executor,
                    conversation_getter=lambda: self.conversation,
                )
            )
        if self.tool_registry.get("save_memory") is None:
            self.tool_registry.register(
                SaveMemoryTool(self.memory_store, work_dir=self.project_root)
            )
        if self.tool_registry.get("search_knowledge") is None:
            self.tool_registry.register(
                SearchKnowledgeTool(self.knowledge_service, work_dir=self.project_root)
            )
        if self.tool_registry.get("reindex_knowledge") is None:
            self.tool_registry.register(
                ReindexKnowledgeTool(self.knowledge_service, work_dir=self.project_root)
            )
        if self.tool_registry.get("tool_search") is None:
            self.tool_registry.register(
                ToolSearchTool(
                    self.tool_registry,
                    protocol_getter=lambda: self.current_provider.protocol,
                    work_dir=self.project_root,
                )
            )

    def _resolve_model(
        self,
        name: str,
    ) -> tuple[LLMClient, Literal["openai", "anthropic"], bool] | None:
        provider = self.config.get_provider(name)
        return self.client_factory(provider), provider.protocol, True

    def _build_hook_engine(self) -> HookEngine:
        return HookEngine(
            load_hooks_from_files(
                self.user_root / "hooks.yaml",
                self.project_root / ".assistant" / "hooks.yaml",
                self.project_root / ".assistant" / "hooks.local.yaml",
            ),
            work_dir=self.project_root,
        )

    def _load_mcp_configs(self):
        return load_mcp_configs_from_files(
            self.user_root / "mcp.yaml",
            self.project_root / ".assistant" / "mcp.yaml",
        )

    def _wire_hook_agent_runner(self) -> None:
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
            self.tool_registry,
            hook_agent_definition,
        )
        hook_agent_checker = create_default_checker(
            self.project_root,
            mode=PermissionMode.PLAN,
        )

        async def _hook_agent_runner(prompt: str, max_turns: int) -> str:
            sub_conversation = ConversationManager()
            sub_conversation.add_user_message(prompt)
            sub_agent = Agent(
                client=self.client,
                registry=hook_agent_registry,
                protocol=self.current_provider.protocol,
                mode="plan",
                max_iterations=max(1, max_turns),
                work_dir=self.project_root,
                permission_checker=hook_agent_checker,
                context_window=self.current_provider.context_window,
                enable_context_compression=False,
                custom_system_prompt=hook_agent_definition.system_prompt,
            )
            chunks: list[str] = []
            async for event in sub_agent.run(sub_conversation):
                if isinstance(event, AgentTextDelta):
                    chunks.append(event.text)
                elif isinstance(event, AgentPermissionRequest) and not event.future.done():
                    event.future.set_result(
                        ApprovalDecision(
                            action="deny",
                            feedback="Hook 只读子 Agent 不支持交互审批",
                        )
                    )
            return "".join(chunks).strip()

        self.hook_engine.agent_runner = _hook_agent_runner

    async def _forward_subagent_event(self, event: AgentSubAgentEvent) -> None:
        self.subagent_events.append(event)
        if self._subagent_callback is not None:
            await self._subagent_callback(event)

    def set_subagent_callback(
        self,
        callback: Callable[[AgentSubAgentEvent], Awaitable[None]] | None,
    ) -> None:
        self._subagent_callback = callback

    def _rebuild_commands(self) -> None:
        registry = CommandRegistry()
        register_builtin_commands(registry)
        for user_cmd in load_user_commands(
            self.project_root,
            user_dir=self.user_root,
        ):
            if registry.find(user_cmd.name) is None:
                registry.register(user_cmd)
        register_skill_commands(registry, self.skill_loader)

        # CLI 专属便捷命令
        async def _cmd_provider(ctx) -> None:
            controller = ctx.controller
            if not isinstance(controller, CLICommandController):
                raise CommandError("当前环境不支持 /provider")
            name = ctx.args.strip()
            if not name:
                lines = ["可用 Provider："]
                for p in self.config.providers:
                    mark = "*" if p.name == self.current_provider.name else " "
                    lines.append(f"  {mark} {p.name} ({p.protocol} / {p.model})")
                lines.append("用法: /provider <name>")
                await controller.emit_system_message("\n".join(lines))
                return
            await controller.switch_provider(name)

        async def _cmd_undo(ctx) -> None:
            controller = ctx.controller
            if not isinstance(controller, CLICommandController):
                raise CommandError("当前环境不支持 /undo")
            await controller.undo_last_turn()

        async def _cmd_exit(ctx) -> None:
            controller = ctx.controller
            if isinstance(controller, CLICommandController):
                await controller.request_exit()

        for extra in (
            Command(
                name="provider",
                description="查看或切换当前 LLM Provider",
                type=CommandType.LOCAL,
                handler=_cmd_provider,
                usage="/provider [name]",
                aliases=("model",),
                source="builtin",
            ),
            Command(
                name="undo",
                description="撤销上一轮对话并将原消息放回输入框",
                type=CommandType.LOCAL_UI,
                handler=_cmd_undo,
                usage="/undo",
                source="builtin",
            ),
            Command(
                name="exit",
                description="安全退出交互式终端",
                type=CommandType.LOCAL_UI,
                handler=_cmd_exit,
                usage="/exit",
                aliases=("quit",),
                source="builtin",
            ),
        ):
            if registry.find(extra.name) is None:
                registry.register(extra)

        self.command_registry = registry

    def build_agent(
        self,
        *,
        on_message: Callable[[Any], None] | None = None,
    ) -> Agent:
        return Agent(
            client=self.client,
            registry=self.tool_registry,
            protocol=self.current_provider.protocol,
            mode=self.mode,
            on_message=on_message,
            work_dir=self.project_root,
            permission_checker=self.permission_checker,
            context_window=self.current_provider.context_window,
            instructions=self.instructions,
            memory_store=self.memory_store,
            skill_loader=self.skill_loader,
            active_skills=self.active_skills,
            active_skill_tools=self.active_skill_tools,
            use_structured_prompt=True,
            sessions_dir=self.session_manager.sessions_dir,
            session_id=self.current_session.session_id,
            transcript_path=str(self.current_session.path),
            enable_context_compression=True,
            compact_breaker=self.compact_breaker,
            recovery_state=self.recovery_state,
            hook_engine=self.hook_engine,
            mcp_instructions=self.mcp_manager.get_server_instructions(),
            agent_loader=self.agent_loader,
            task_manager=self.task_manager,
        )

    def set_mode(self, mode: AgentMode) -> None:
        self.mode = mode
        self.permission_checker.mode = PermissionMode(mode)

    async def switch_provider(self, provider_name: str) -> ProviderConfig:
        target = self.config.get_provider(provider_name)
        new_client = self.client_factory(target)
        old_client = self.client
        self.client = new_client
        self.current_provider = target
        try:
            await old_client.aclose()
        except Exception:  # noqa: BLE001
            pass
        return target

    def undo_last_turn(self) -> str | None:
        restored = self.current_session.pop_last_turn()
        if restored is None:
            return None
        self.conversation.replace_history(self.current_session.load_messages())
        if self.conversation.message_count == 0:
            self.last_speed = None
        return restored

    async def startup(self, *, connect_mcp: bool = True) -> list[str]:
        """初始化 MCP 连接、清理陈旧 Worktree 并触发 session_start Hook。"""
        warnings: list[str] = []
        if self.hook_load_error:
            warnings.append(f"Hook 配置加载警告: {self.hook_load_error}")
        if self.mcp_load_error:
            warnings.append(f"MCP 配置加载警告: {self.mcp_load_error}")

        if connect_mcp and self.mcp_manager.configs:
            result = await self.mcp_manager.connect_and_register(self.tool_registry)
            warnings.extend(f"MCP 警告: {err}" for err in result.errors)

        try:
            await cleanup_stale_worktrees(self.worktree_manager)
        except Exception:  # noqa: BLE001
            pass

        try:
            await self.hook_engine.trigger(
                "session_start",
                HookContext(
                    event="session_start",
                    session_id=self.current_session.session_id,
                    transcript_path=str(self.current_session.path),
                    work_dir=str(self.project_root),
                ),
            )
        except Exception:  # noqa: BLE001
            pass

        return warnings

    async def shutdown(self) -> None:
        try:
            await self.hook_engine.trigger(
                "session_end",
                HookContext(
                    event="session_end",
                    session_id=self.current_session.session_id,
                    transcript_path=str(self.current_session.path),
                    work_dir=str(self.project_root),
                ),
            )
        except Exception:  # noqa: BLE001
            pass
        try:
            await self.mcp_manager.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            await self.hook_engine.aclose()
        except Exception:  # noqa: BLE001
            pass
        try:
            await self.client.aclose()
        except Exception:  # noqa: BLE001
            pass

    def reset_session_state(self, *, clear_conversation: bool = True) -> None:
        if clear_conversation:
            self.conversation.clear()
        self.active_skills.clear()
        self.active_skill_tools.clear()
        self.compact_breaker.reset()
        self.recovery_state.clear()
        self.last_speed = None


class CLICommandController(CommandController):
    """CLI / TUI 斜杠命令控制器，完全复用 assistant.core.commands.dispatch_command。"""

    def __init__(
        self,
        runtime: CLIRuntime,
        *,
        on_send_user: Callable[[str], Awaitable[None]] | None = None,
        on_clear_ui: Callable[[], None] | None = None,
        on_restore_ui: Callable[[], Awaitable[None]] | None = None,
        on_undo_text: Callable[[str], None] | None = None,
        on_exit: Callable[[], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.system_messages: list[str] = []
        self.state_changed: bool = False
        self.prompt_started: bool = False
        self.dispatched_prompt: str = ""
        self.fork_result: str | None = None
        self._on_send_user = on_send_user
        self._on_clear_ui = on_clear_ui
        self._on_restore_ui = on_restore_ui
        self._on_undo_text = on_undo_text
        self._on_exit = on_exit

    async def emit_system_message(self, text: str) -> None:
        self.system_messages.append(text)

    async def send_user_message(self, text: str) -> None:
        self.prompt_started = True
        self.dispatched_prompt = text
        if self._on_send_user is not None:
            await self._on_send_user(text)

    async def set_mode(self, mode: AgentMode) -> None:
        self.runtime.set_mode(mode)
        self.state_changed = True

    async def clear_session(self) -> None:
        self.runtime.current_session.clear()
        self.runtime.reset_session_state(clear_conversation=True)
        if self._on_clear_ui is not None:
            self._on_clear_ui()

    async def compact_context(self, focus: str = "") -> str:
        agent = self.runtime.build_agent()
        outcome = await agent.manual_compact(self.runtime.conversation, focus=focus)
        if isinstance(outcome, AgentCompactNotification):
            if outcome.boundary is not None:
                self.runtime.current_session.append_compact_boundary(
                    outcome.boundary.summary,
                    list(outcome.boundary.keep),
                    outcome.boundary.summary_content,
                )
            if self._on_restore_ui is not None:
                await self._on_restore_ui()
            return outcome.message
        return outcome.message

    async def list_sessions_text(self) -> str:
        summaries = self.runtime.session_manager.list_sessions()
        if not summaries:
            return "暂无历史会话。"
        lines = ["历史会话："]
        for item in summaries[:20]:
            mark = "*" if item.session_id == self.runtime.current_session.session_id else " "
            lines.append(
                f"  {mark} {item.session_id}  ({item.message_count} 条)  {item.title}"
            )
        return "\n".join(lines)

    async def create_new_session(self) -> str:
        session = self.runtime.session_manager.create_session()
        self.runtime.current_session = session
        self.runtime.reset_session_state(clear_conversation=True)
        if self._on_clear_ui is not None:
            self._on_clear_ui()
        return session.session_id

    async def load_session_by_id(self, session_id: str) -> str:
        try:
            session = self.runtime.session_manager.load_into_conversation(
                session_id,
                self.runtime.conversation,
            )
        except FileNotFoundError as exc:
            raise CommandError(f"会话不存在: {session_id}") from exc
        self.runtime.current_session = session
        self.runtime.reset_session_state(clear_conversation=False)
        if self._on_restore_ui is not None:
            await self._on_restore_ui()
        return f"已切换到会话: {session.session_id}（{self.runtime.conversation.message_count} 条消息）"

    async def delete_session_by_id(self, session_id: str = "") -> str:
        target = session_id.strip() or self.runtime.current_session.session_id
        is_current = target == self.runtime.current_session.session_id
        deleted = self.runtime.session_manager.delete_session(target)
        if not deleted:
            raise CommandError(f"会话不存在: {target}")
        if is_current:
            remaining = self.runtime.session_manager.list_sessions()
            if remaining:
                self.runtime.current_session = self.runtime.session_manager.load_into_conversation(
                    remaining[0].session_id,
                    self.runtime.conversation,
                )
                self.runtime.reset_session_state(clear_conversation=False)
                if self._on_restore_ui is not None:
                    await self._on_restore_ui()
            else:
                self.runtime.current_session = self.runtime.session_manager.create_session()
                self.runtime.reset_session_state(clear_conversation=True)
                if self._on_clear_ui is not None:
                    self._on_clear_ui()
        return f"已删除会话: {target}"

    async def get_status_text(self) -> str:
        ctx_tokens = self.runtime.conversation.current_tokens()
        ctx_window = self.runtime.current_provider.context_window
        pct = (ctx_tokens / ctx_window * 100) if ctx_window > 0 else 0.0
        lines = [
            f"会话: {self.runtime.current_session.session_id}",
            f"模型: {self.runtime.current_provider.name} ({self.runtime.current_provider.model} / {self.runtime.current_provider.protocol})",
            f"工作目录: {self.runtime.project_root}",
            f"权限模式: {self.runtime.mode}",
            f"上下文: {ctx_tokens:,} / {ctx_window:,} tokens ({pct:.1f}%)",
            f"累计用量: in={self.runtime.total_usage['input_tokens']:,}, out={self.runtime.total_usage['output_tokens']:,}",
        ]
        return "\n".join(lines)

    async def list_tasks_text(self) -> str:
        tasks = self.runtime.task_manager.list_tasks()
        if not tasks:
            return "当前没有后台任务。"
        lines = ["后台任务："]
        for task in tasks:
            lines.append(
                f"  [{task.task_id}] {task.agent_type} · {task.status} · {task.description}"
            )
        return "\n".join(lines)

    async def cancel_task_by_id(self, task_id: str) -> str:
        ok = self.runtime.task_manager.cancel(task_id)
        if not ok:
            raise CommandError(f"无法取消任务（不存在或已结束）: {task_id}")
        return f"已请求取消后台任务: {task_id}"

    async def list_worktrees_text(self) -> str:
        items = await self.runtime.worktree_manager.list_worktrees()
        if not items:
            return "当前没有隔离 Worktree。"
        lines = ["Worktree 列表："]
        for item in items:
            lines.append(f"  {item.slug}  branch={item.branch}  path={item.path}")
        return "\n".join(lines)

    async def manage_worktree(self, action: str, args: str) -> str:
        if action == "create":
            slug = args.strip() or None
            info = await self.runtime.worktree_manager.create(slug)
            return f"已创建 Worktree: {info.slug} ({info.path})"
        if action == "remove":
            parts = args.split()
            force = "--force" in parts
            slugs = [p for p in parts if p != "--force"]
            if not slugs:
                raise CommandError("用法: /worktree remove <slug> [--force]")
            result = await self.runtime.worktree_manager.remove(
                slugs[0],
                force=force,
            )
            return (
                f"已移除 Worktree: {result.slug}"
                if result.removed
                else result.message
            )
        raise CommandError(f"不支持的 worktree 操作: {action}")

    async def get_memory_text(self) -> str:
        snippet = self.runtime.memory_store.build_memory_prompt()
        return snippet or "暂无长期记忆。"

    async def get_permissions_text(self) -> str:
        checker = self.runtime.permission_checker
        lines = [
            f"当前权限模式: {checker.mode.value}",
            f"沙箱根目录: {checker.sandbox.root}",
            f"会话级放行规则数: {len(checker.session_allows)}",
        ]
        return "\n".join(lines)

    async def reload_skills(self) -> str:
        self.runtime.skill_loader.load_all()
        self.runtime.skill_loader.validate_tools(self.runtime.tool_registry)
        self.runtime._rebuild_commands()
        return f"已重载 {len(self.runtime.skill_loader.list_skills())} 个 Skill。"

    async def reload_hooks(self) -> str:
        self.runtime.hook_engine = self.runtime._build_hook_engine()
        self.runtime.skill_executor.hook_engine = self.runtime.hook_engine
        self.runtime._wire_hook_agent_runner()
        return f"已重载 {len(self.runtime.hook_engine.hooks)} 条 Hook 规则。"

    async def get_mcp_text(self) -> str:
        statuses = self.runtime.mcp_manager.list_server_statuses()
        if not statuses:
            return "未配置 MCP Server。"
        lines = ["MCP Server 状态："]
        for status in statuses:
            lines.append(
                f"  {status.name} ({status.transport}) — {status.status} · {len(status.tool_names)} 工具"
            )
        return "\n".join(lines)

    async def reload_mcp(self) -> str:
        configs = (
            self.runtime.mcp_manager.configs
            if self.runtime._mcp_injected
            else self.runtime._load_mcp_configs()
        )
        result = await self.runtime.mcp_manager.reload(
            self.runtime.tool_registry,
            configs,
        )
        if result.errors:
            return "MCP 重载完成（含警告）：\n" + "\n".join(result.errors)
        return f"已重载 {len(result.servers)} 个 MCP Server。"

    async def run_fork_skill(self, skill: SkillDef, args: str) -> str:
        output = await self.runtime.skill_executor.execute_fork(
            skill,
            args,
            parent_conversation=self.runtime.conversation,
        )
        self.fork_result = output
        return output

    def mark_state_changed(self) -> None:
        self.state_changed = True

    async def switch_provider(self, name: str) -> None:
        try:
            target = await self.runtime.switch_provider(name)
        except KeyError as exc:
            raise CommandError(f"未找到 Provider: {name}") from exc
        self.state_changed = True
        await self.emit_system_message(
            f"已切换模型为 {target.name} ({target.model})"
        )

    async def undo_last_turn(self) -> None:
        restored = self.runtime.undo_last_turn()
        if restored is None:
            raise CommandError("当前会话没有可撤销的对话（或已到压缩边界）")
        self.state_changed = True
        if self._on_restore_ui is not None:
            await self._on_restore_ui()
        if self._on_undo_text is not None:
            self._on_undo_text(restored)
        await self.emit_system_message("已撤销上一轮对话，原消息已放回输入框。")

    async def request_exit(self) -> None:
        if self._on_exit is not None:
            self._on_exit()


async def run_prompt(
    runtime: CLIRuntime,
    prompt: str,
    *,
    output_format: Literal["text", "stream-json"] = "text",
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    connect_mcp: bool = True,
) -> int:
    """非交互 `-p` 模式：执行一次完整的 ReAct 循环并输出结果（参考 MewCode）。"""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    is_json = output_format == "stream-json"

    def emit_json(payload: dict[str, Any]) -> None:
        out.write(json.dumps(payload, ensure_ascii=False) + "\n")
        out.flush()

    warnings = await runtime.startup(connect_mcp=connect_mcp)
    for warning in warnings:
        if is_json:
            emit_json({"type": "warning", "message": warning})
        else:
            err.write(f"[warning] {warning}\n")
            err.flush()

    try:
        expanded = expand_at_refs(prompt, runtime.project_root) if "@" in prompt else prompt
        user_msg = runtime.conversation.add_user_message(expanded)
        runtime.current_session.append_message(user_msg)

        agent = runtime.build_agent(
            on_message=runtime.current_session.append_message,
        )
        start = time.monotonic()
        text_buf: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        total_input = 0
        total_output = 0
        exit_code = 0

        async for event in agent.run(runtime.conversation):
            if isinstance(event, AgentTextDelta):
                text_buf.append(event.text)
                if is_json:
                    emit_json({"type": "assistant", "text": event.text})

            elif isinstance(event, AgentThinkingDelta):
                if is_json:
                    emit_json({"type": "thinking", "text": event.text})

            elif isinstance(event, AgentToolUse):
                tool_calls.append(
                    {
                        "tool_id": event.tool_id,
                        "name": event.tool_name,
                        "is_error": False,
                    }
                )
                if is_json:
                    emit_json(
                        {
                            "type": "tool_use",
                            "tool_name": event.tool_name,
                            "tool_id": event.tool_id,
                            "args": event.arguments,
                        }
                    )

            elif isinstance(event, AgentToolResult):
                for item in reversed(tool_calls):
                    if item["tool_id"] == event.tool_id:
                        item["is_error"] = event.is_error
                        break
                if is_json:
                    emit_json(
                        {
                            "type": "tool_result",
                            "tool_name": event.tool_name,
                            "tool_id": event.tool_id,
                            "output": event.output,
                            "is_error": event.is_error,
                            "elapsed": round(event.elapsed, 3),
                        }
                    )

            elif isinstance(event, AgentTurnComplete):
                total_input += event.input_tokens
                total_output += event.output_tokens
                if is_json:
                    emit_json(
                        {
                            "type": "turn_complete",
                            "turn": event.turn,
                            "input_tokens": event.input_tokens,
                            "output_tokens": event.output_tokens,
                        }
                    )

            elif isinstance(event, AgentCompactNotification):
                if event.boundary is not None:
                    runtime.current_session.append_compact_boundary(
                        event.boundary.summary,
                        list(event.boundary.keep),
                        event.boundary.summary_content,
                    )
                if is_json:
                    emit_json({"type": "compact", "message": event.message})

            elif isinstance(event, AgentHookNotification):
                if is_json:
                    emit_json(
                        {
                            "type": "hook",
                            "hook_id": event.hook_id,
                            "event": event.event,
                            "success": event.success,
                            "output": event.output,
                        }
                    )

            elif isinstance(event, AgentPermissionRequest):
                # -p 非交互模式：自动批准通过前四层防御后落入人工审批的请求
                if not event.future.done():
                    event.future.set_result(ApprovalDecision(action="allow_once"))

            elif isinstance(event, AgentError):
                exit_code = 1
                if is_json:
                    emit_json({"type": "error", "message": event.message})
                else:
                    err.write(f"Error: {event.message}\n")
                    err.flush()

            elif isinstance(event, AgentLoopComplete):
                elapsed_ms = int((time.monotonic() - start) * 1000)
                final_text = "".join(text_buf)
                if is_json:
                    emit_json(
                        {
                            "type": "result",
                            "result": final_text,
                            "duration_ms": elapsed_ms,
                            "num_turns": event.total_turns,
                            "tool_calls": [
                                {"name": t["name"], "is_error": t["is_error"]}
                                for t in tool_calls
                            ],
                            "usage": {
                                "input_tokens": event.total_input_tokens or total_input,
                                "output_tokens": event.total_output_tokens or total_output,
                            },
                            "stop_reason": event.stop_reason,
                        }
                    )
                else:
                    out.write(final_text)
                    if final_text and not final_text.endswith("\n"):
                        out.write("\n")
                    out.flush()
                if event.stop_reason == "error":
                    exit_code = 1

        return exit_code
    finally:
        await runtime.shutdown()

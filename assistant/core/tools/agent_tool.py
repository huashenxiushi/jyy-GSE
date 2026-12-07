"""SubAgent 委派工具：定义式 / Fork、同步 / 后台、Worktree 隔离。"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from assistant.core.agents.fork import build_forked_messages
from assistant.core.agents.loader import AgentLoader
from assistant.core.agents.notification import (
    format_subagent_result,
)
from assistant.core.agents.parser import AgentDefinition
from assistant.core.agents.task_manager import TaskManager
from assistant.core.agents.tool_filter import filter_tools_for_agent
from assistant.core.agents.trace import TraceManager
from assistant.core.client import LLMClient
from assistant.core.conversation import ConversationManager, Message
from assistant.core.events import (
    AgentError,
    AgentLoopComplete,
    AgentPermissionRequest,
    AgentSubAgentEvent,
    AgentTextDelta,
    AgentToolCallStart,
    AgentToolUse,
    AgentTurnComplete,
    ApprovalDecision,
)
from assistant.core.hooks.engine import HookEngine
from assistant.core.permissions.checker import PermissionChecker
from assistant.core.permissions.modes import PermissionMode
from assistant.core.permissions.sandbox import PathSandbox
from assistant.core.tools.base import Tool, ToolResult
from assistant.core.tools.registry import ToolRegistry
from assistant.core.worktree.changes import check_worktree_changes
from assistant.core.worktree.manager import WorktreeManager
from assistant.core.worktree.models import WorktreeInfo


class SubAgentParams(BaseModel):
    prompt: str = Field(
        min_length=1,
        description="交给子 Agent 执行的明确任务指令",
    )
    description: str = Field(
        default="",
        description="3-8 字任务简述，用于进度与任务列表展示",
    )
    subagent_type: str = Field(
        default="",
        description=(
            "预定义子 Agent 角色名（如 explore / plan / "
            "general-purpose / worker）；留空表示 Fork 当前会话上下文执行"
        ),
    )
    model: str = Field(
        default="",
        description="可选覆盖模型/Provider 名称",
    )
    isolation: Literal["", "worktree"] = Field(
        default="",
        description="设为 'worktree' 时在独立 Git Worktree 副本中隔离执行",
    )
    run_in_background: bool = Field(
        default=False,
        description="是否后台异步执行并立即返回 task_id",
    )
    max_turns: int | None = Field(default=None, ge=1, le=50)
    timeout: int = Field(default=180, ge=1, le=300)


@dataclass(frozen=True)
class SubAgentExecutionResult:
    output: str
    is_error: bool = False
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    worktree_path: str = ""
    worktree_branch: str = ""
    worktree_slug: str = ""
    error: str = ""


class SubAgentTool(Tool):
    name = "agent"
    description = (
        "Delegate an independent task to a SubAgent. Provide "
        "subagent_type to use a predefined role, or leave it empty "
        "to fork the current conversation. Set isolation='worktree' "
        "to run in an isolated Git worktree. Use run_in_background "
        "for long tasks."
    )
    params_model = SubAgentParams
    category = "read"
    is_concurrency_safe = True
    should_defer = False

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        client: LLMClient | None = None,
        protocol: Literal["openai", "anthropic"] = "openai",
        client_getter: Callable[[], LLMClient] | None = None,
        protocol_getter: (
            Callable[[], Literal["openai", "anthropic"]] | None
        ) = None,
        work_dir: str | Path | None = None,
        permission_checker: PermissionChecker | None = None,
        agent_loader: AgentLoader | None = None,
        hook_engine: HookEngine | None = None,
        task_manager: TaskManager | None = None,
        trace_manager: TraceManager | None = None,
        worktree_manager: WorktreeManager | None = None,
        parent_conversation_getter: (
            Callable[[], ConversationManager | None] | None
        ) = None,
        parent_mode_getter: (
            Callable[[], PermissionMode] | None
        ) = None,
        client_resolver: (
            Callable[
                [str],
                tuple[LLMClient, Literal["openai", "anthropic"], bool]
                | None,
            ]
            | None
        ) = None,
        on_event: Callable[[AgentSubAgentEvent], None] | None = None,
        parent_agent_id: str = "",
        trace_id: str = "",
        instructions: str = "",
    ) -> None:
        super().__init__(work_dir)
        self.registry = registry
        self.client = client
        self.protocol = protocol
        self.client_getter = client_getter
        self.protocol_getter = protocol_getter
        self.permission_checker = permission_checker
        self.agent_loader = agent_loader
        self.hook_engine = hook_engine
        self.task_manager = task_manager
        self.trace_manager = trace_manager
        self.worktree_manager = worktree_manager
        self.parent_conversation_getter = parent_conversation_getter
        self.parent_mode_getter = parent_mode_getter
        self.client_resolver = client_resolver
        self.on_event = on_event
        self.parent_agent_id = parent_agent_id
        self.trace_id = trace_id or f"trace-{uuid.uuid4().hex[:12]}"
        self.instructions = instructions

    def _current_client(self) -> LLMClient:
        if self.client_getter is not None:
            return self.client_getter()
        if self.client is None:
            raise RuntimeError("SubAgentTool 未配置 LLMClient")
        return self.client

    def _current_protocol(self) -> Literal["openai", "anthropic"]:
        if self.protocol_getter is not None:
            return self.protocol_getter()
        return self.protocol

    def _parent_mode(self) -> PermissionMode:
        if self.parent_mode_getter is not None:
            return PermissionMode(self.parent_mode_getter())
        if self.permission_checker is not None:
            return PermissionMode(self.permission_checker.mode)
        return PermissionMode.DEFAULT

    def _child_mode(
        self,
        defn: AgentDefinition | None,
        isolation: str,
    ) -> PermissionMode:
        parent_mode = self._parent_mode()
        if parent_mode == PermissionMode.PLAN:
            return PermissionMode.PLAN
        if defn is not None and defn.permission_mode is not None:
            return defn.permission_mode
        if isolation == "worktree":
            return PermissionMode.ACCEPT_EDITS
        return parent_mode

    def _build_checker(
        self,
        work_dir: Path,
        mode: PermissionMode,
    ) -> PermissionChecker:
        parent = self.permission_checker
        checker = PermissionChecker(
            sandbox=PathSandbox(work_dir),
            rule_engine=parent.rule_engine if parent is not None else None,
            mode=mode,
            detector=parent.detector if parent is not None else None,
        )
        if parent is not None:
            for item in parent.session_allows:
                checker.add_session_allow(
                    item["tool_name"],
                    item["pattern"],
                )
        return checker

    def _build_sub_conversation(
        self,
        params: SubAgentParams,
        defn: AgentDefinition | None,
    ) -> ConversationManager:
        conversation = ConversationManager()
        if defn is not None:
            conversation.add_user_message(params.prompt)
            return conversation

        parent = (
            self.parent_conversation_getter()
            if self.parent_conversation_getter is not None
            else None
        )
        parent_messages = (
            parent.get_messages() if parent is not None else []
        )
        for message in build_forked_messages(
            parent_messages,
            params.prompt,
        ):
            if message.role == "user" and message.tool_results:
                conversation.add_tool_results_message(
                    list(message.tool_results)
                )
            elif message.role == "user":
                conversation.add_user_message(message.content)
            else:
                conversation.add_assistant_message(
                    message.content,
                    message.thinking,
                    list(message.tool_uses) or None,
                    list(message.thinking_blocks) or None,
                )
        return conversation

    def _emit(
        self,
        event_type: Literal["started", "completed", "failed", "cancelled"],
        *,
        agent_id: str,
        agent_type: str,
        description: str,
        task_id: str = "",
        summary: str = "",
        turns: int = 0,
        elapsed: float = 0.0,
        worktree_path: str = "",
        worktree_branch: str = "",
        is_error: bool = False,
    ) -> None:
        if self.on_event is None:
            return
        self.on_event(
            AgentSubAgentEvent(
                event_type=event_type,
                agent_id=agent_id,
                agent_type=agent_type,
                description=description,
                task_id=task_id,
                summary=summary[:2000],
                turns=turns,
                elapsed=elapsed,
                worktree_path=worktree_path,
                worktree_branch=worktree_branch,
                is_error=is_error,
            )
        )

    async def _consume_child(
        self,
        agent: Any,
        conversation: ConversationManager,
        cancel_event: asyncio.Event | None,
        timeout: float,
    ) -> tuple[str, int, int, int, list[str]]:
        final_text = ""
        current_parts: list[str] = []
        turns = 0
        total_in = 0
        total_out = 0
        errors: list[str] = []

        async def _consume() -> None:
            nonlocal final_text, turns, total_in, total_out
            nonlocal current_parts
            async for event in agent.run(
                conversation,
                cancel_event=cancel_event,
            ):
                if isinstance(event, AgentPermissionRequest):
                    if not event.future.done():
                        event.future.set_result(
                            ApprovalDecision(
                                action="deny",
                                feedback=(
                                    "子 Agent 非交互模式不支持人工审批，"
                                    "请改用只读工具或由主 Agent 请求用户确认"
                                ),
                            )
                        )
                elif isinstance(event, AgentTextDelta):
                    current_parts.append(event.text)
                elif isinstance(event, (AgentToolCallStart, AgentToolUse)):
                    current_parts.clear()
                    final_text = ""
                elif isinstance(event, AgentTurnComplete):
                    turns = event.turn
                    total_in += event.input_tokens
                    total_out += event.output_tokens
                    candidate = "".join(current_parts).strip()
                    if candidate:
                        final_text = candidate
                    current_parts = []
                elif isinstance(event, AgentError):
                    errors.append(event.message)
                elif isinstance(event, AgentLoopComplete):
                    turns = event.total_turns or turns

        try:
            await asyncio.wait_for(_consume(), timeout=timeout)
        except asyncio.TimeoutError:
            errors.append(f"SubAgent 执行超时 ({timeout}s)")

        return final_text, turns, total_in, total_out, errors

    async def execute(self, params: BaseModel) -> ToolResult:
        assert isinstance(params, SubAgentParams)
        defn: AgentDefinition | None = None
        requested_type = params.subagent_type.strip()
        if requested_type and requested_type != "fork":
            if self.agent_loader is None:
                return ToolResult(
                    output="Error: 当前未配置 SubAgent 角色加载器",
                    is_error=True,
                )
            defn = self.agent_loader.get(requested_type)
            if defn is None:
                available = ", ".join(
                    name
                    for name, _desc in self.agent_loader.get_catalog()
                )
                return ToolResult(
                    output=(
                        f"Error: unknown subagent_type '{requested_type}' "
                        f"(available: {available or 'none'})"
                    ),
                    is_error=True,
                )

        label = defn.name if defn is not None else "fork"
        isolation = params.isolation or (
            defn.isolation if defn is not None else ""
        )
        background = bool(params.run_in_background) or bool(
            defn.background if defn is not None else False
        )
        if background and self.task_manager is None:
            return ToolResult(
                output="Error: 当前未配置后台任务管理器",
                is_error=True,
            )

        agent_id = f"agent-{uuid.uuid4().hex[:10]}"
        started = asyncio.get_running_loop().time()

        wt_info: WorktreeInfo | None = None
        if isolation == "worktree":
            if self.worktree_manager is None:
                return ToolResult(
                    output="Error: 当前未配置 Worktree 管理器，无法隔离执行",
                    is_error=True,
                )
            try:
                wt_info = await self.worktree_manager.create(
                    ephemeral=True
                )
            except Exception as exc:  # noqa: BLE001 - 创建失败转为工具错误
                return ToolResult(
                    output=f"Error: 创建 Worktree 失败: {exc}",
                    is_error=True,
                )

        effective_work_dir = (
            wt_info.path if wt_info is not None else self.work_dir
        )
        child_mode = self._child_mode(defn, isolation)
        sub_registry = filter_tools_for_agent(
            self.registry,
            defn,
            work_dir=wt_info.path if wt_info is not None else None,
        )
        child_checker = self._build_checker(
            effective_work_dir,
            child_mode,
        )
        sub_hooks = (
            self.hook_engine.fork_isolated()
            if self.hook_engine is not None
            else None
        )
        sub_conversation = self._build_sub_conversation(params, defn)

        client = self._current_client()
        protocol = self._current_protocol()
        close_client = False
        model_name = params.model.strip() or (
            defn.model if defn is not None else None
        )
        if model_name and self.client_resolver is not None:
            try:
                resolved = self.client_resolver(model_name)
            except Exception:
                resolved = None
            if resolved is not None:
                client, protocol, close_client = resolved

        trace = (
            self.trace_manager.start_record(
                trace_id=self.trace_id,
                agent_id=agent_id,
                parent_agent_id=self.parent_agent_id,
                agent_type=label,
                description=params.description,
                mode=child_mode.value,
                worktree_path=str(wt_info.path) if wt_info else "",
                worktree_branch=wt_info.branch if wt_info else "",
            )
            if self.trace_manager is not None
            else None
        )

        max_turns = (
            params.max_turns
            or (defn.max_turns if defn is not None else 15)
        )

        async def _run_child(
            task_id: str = "",
            cancel_event: asyncio.Event | None = None,
        ) -> SubAgentExecutionResult:
            from assistant.core.agent import Agent

            nonlocal client, protocol, close_client
            self._emit(
                "started",
                agent_id=agent_id,
                agent_type=label,
                description=params.description,
                task_id=task_id,
                worktree_path=str(wt_info.path) if wt_info else "",
                worktree_branch=wt_info.branch if wt_info else "",
            )
            final_text = ""
            turns = 0
            total_in = 0
            total_out = 0
            errors: list[str] = []
            kept_worktree = False
            wt_closed = False
            changes = None
            try:
                sub_agent = Agent(
                    client=client,
                    registry=sub_registry,
                    protocol=protocol,
                    mode=child_mode.value,  # type: ignore[arg-type]
                    max_iterations=max_turns,
                    work_dir=effective_work_dir,
                    permission_checker=child_checker,
                    instructions=self.instructions,
                    use_structured_prompt=True,
                    custom_system_prompt=(
                        defn.system_prompt if defn is not None else ""
                    ),
                    hook_engine=sub_hooks,
                    agent_id=agent_id,
                    trace_id=self.trace_id,
                )
                (
                    final_text,
                    turns,
                    total_in,
                    total_out,
                    errors,
                ) = await self._consume_child(
                    sub_agent,
                    sub_conversation,
                    cancel_event,
                    float(params.timeout),
                )
                if not final_text:
                    for message in reversed(
                        sub_conversation.get_messages()
                    ):
                        if (
                            message.role == "assistant"
                            and message.content.strip()
                        ):
                            final_text = message.content.strip()
                            break
                output = final_text or "(no output)"
                if errors:
                    output = (
                        f"{output}\n\n[Error: {'; '.join(errors)}]"
                    )

                if wt_info is not None and self.worktree_manager is not None:
                    changes = await check_worktree_changes(
                        wt_info.path,
                        wt_info.base_branch,
                    )
                    if changes.has_changes:
                        await self.worktree_manager.exit(
                            wt_info.slug,
                            action="keep",
                        )
                        kept_worktree = True
                    else:
                        await self.worktree_manager.exit(
                            wt_info.slug,
                            action="remove",
                            discard_changes=False,
                        )
                    wt_closed = True

                formatted = format_subagent_result(
                    output,
                    worktree_path=(
                        str(wt_info.path)
                        if wt_info is not None and kept_worktree
                        else ""
                    ),
                    worktree_branch=(
                        wt_info.branch
                        if wt_info is not None and kept_worktree
                        else ""
                    ),
                    changes=changes if kept_worktree else None,
                )
                if trace is not None and self.trace_manager is not None:
                    self.trace_manager.finish_record(
                        agent_id,
                        status="failed" if errors else "completed",
                        turns=turns,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        error="; ".join(errors),
                    )
                self._emit(
                    "failed" if errors else "completed",
                    agent_id=agent_id,
                    agent_type=label,
                    description=params.description,
                    task_id=task_id,
                    summary=formatted,
                    turns=turns,
                    elapsed=(
                        asyncio.get_running_loop().time() - started
                    ),
                    worktree_path=(
                        str(wt_info.path)
                        if wt_info is not None and kept_worktree
                        else ""
                    ),
                    worktree_branch=(
                        wt_info.branch
                        if wt_info is not None and kept_worktree
                        else ""
                    ),
                    is_error=bool(errors),
                )
                return SubAgentExecutionResult(
                    output=formatted,
                    is_error=bool(errors),
                    turns=turns,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    worktree_path=(
                        str(wt_info.path)
                        if wt_info is not None and kept_worktree
                        else ""
                    ),
                    worktree_branch=(
                        wt_info.branch
                        if wt_info is not None and kept_worktree
                        else ""
                    ),
                    worktree_slug=(
                        wt_info.slug
                        if wt_info is not None and kept_worktree
                        else ""
                    ),
                    error="; ".join(errors),
                )
            except asyncio.CancelledError:
                if trace is not None and self.trace_manager is not None:
                    self.trace_manager.finish_record(
                        agent_id,
                        status="cancelled",
                        turns=turns,
                        input_tokens=total_in,
                        output_tokens=total_out,
                    )
                self._emit(
                    "cancelled",
                    agent_id=agent_id,
                    agent_type=label,
                    description=params.description,
                    task_id=task_id,
                    turns=turns,
                    elapsed=(
                        asyncio.get_running_loop().time() - started
                    ),
                    worktree_path=str(wt_info.path) if wt_info else "",
                    worktree_branch=wt_info.branch if wt_info else "",
                    is_error=True,
                )
                raise
            except Exception as exc:  # noqa: BLE001 - 子 Agent 失败转错误
                errors.append(str(exc))
                if trace is not None and self.trace_manager is not None:
                    self.trace_manager.finish_record(
                        agent_id,
                        status="failed",
                        turns=turns,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        error=str(exc),
                    )
                self._emit(
                    "failed",
                    agent_id=agent_id,
                    agent_type=label,
                    description=params.description,
                    task_id=task_id,
                    summary=str(exc),
                    turns=turns,
                    elapsed=(
                        asyncio.get_running_loop().time() - started
                    ),
                    is_error=True,
                )
                return SubAgentExecutionResult(
                    output=f"Error: {exc}",
                    is_error=True,
                    turns=turns,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    error=str(exc),
                )
            finally:
                if (
                    wt_info is not None
                    and not wt_closed
                    and self.worktree_manager is not None
                ):
                    try:
                        pending_changes = await check_worktree_changes(
                            wt_info.path,
                            wt_info.base_branch,
                        )
                        if pending_changes.has_changes:
                            await self.worktree_manager.exit(
                                wt_info.slug,
                                action="keep",
                            )
                        else:
                            await self.worktree_manager.exit(
                                wt_info.slug,
                                action="remove",
                                discard_changes=False,
                            )
                    except (Exception, asyncio.CancelledError):
                        pass
                if sub_hooks is not None:
                    await sub_hooks.aclose()
                if close_client:
                    await client.aclose()

        if background:
            assert self.task_manager is not None
            cancel_event = asyncio.Event()
            holder: dict[str, str] = {}
            task = self.task_manager.spawn(
                lambda: _run_child(
                    task_id=holder.get("id", ""),
                    cancel_event=cancel_event,
                ),
                agent_id=agent_id,
                trace_id=self.trace_id,
                agent_type=label,
                description=params.description,
                cancel_event=cancel_event,
            )
            holder["id"] = task.task_id
            task.worktree_path = (
                str(wt_info.path) if wt_info is not None else ""
            )
            task.worktree_branch = (
                wt_info.branch if wt_info is not None else ""
            )
            task.worktree_slug = (
                wt_info.slug if wt_info is not None else ""
            )
            return ToolResult(
                output=(
                    f"SubAgent 已转入后台执行 "
                    f"(task_id={task.task_id}, agent={label})。"
                    "完成后结果将自动注入后续上下文。"
                )
            )

        child_result = await _run_child()
        return ToolResult(
            output=child_result.output,
            is_error=child_result.is_error,
        )

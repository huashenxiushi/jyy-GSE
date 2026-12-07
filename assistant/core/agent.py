"""异步 ReAct Agent 引擎（与 Web / 存储完全解耦）。"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Mapping

from assistant.core.client import LLMClient
from assistant.core.context import (
    CompactCircuitBreaker,
    CompactEvent,
    RecoveryState,
    apply_tool_result_budget,
    auto_compact,
    is_spill_readback,
    spill_dir,
    spill_single_tool_result,
)
from assistant.core.conversation import (
    ConversationManager,
    Message,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from assistant.core.events import (
    AgentCompactNotification,
    AgentError,
    AgentEvent,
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
    ApprovalDecision,
    StreamEnd,
    StreamEvent,
    TextDelta,
    ThinkingComplete,
    ThinkingDelta,
    ToolCallComplete,
    ToolCallDelta,
    ToolCallStart,
)
from assistant.core.agents.loader import AgentLoader
from assistant.core.agents.notification import format_task_notifications
from assistant.core.agents.task_manager import TaskManager, TaskNotification
from assistant.core.hooks.engine import HookEngine
from assistant.core.hooks.events import LifecycleEvent
from assistant.core.hooks.models import HookContext
from assistant.core.memory.store import MemoryStore
from assistant.core.permissions.checker import PermissionChecker
from assistant.core.permissions.modes import PermissionMode
from assistant.core.prompts import (
    PLAN_MODE_FULL_REMINDER,
    EnvironmentInfo,
    build_plan_mode_reminder,
    build_runtime_context,
    build_system_prompt,
    detect_environment,
    wrap_system_reminder,
)
from assistant.core.session import DEFAULT_SESSIONS_DIR
from assistant.core.skills.loader import SkillLoader
from assistant.core.skills.parser import SYSTEM_EXEMPT_TOOLS
from assistant.core.tools.base import ToolResult
from assistant.core.tools.registry import ToolRegistry

AgentMode = Literal["plan", "default", "accept_edits", "bypass"]
EffortLevel = Literal["low", "medium", "high"]

EFFORT_MAX_ITERATIONS: dict[EffortLevel, int] = {
    "low": 10,
    "medium": 20,
    "high": 40,
}
MAX_CONSECUTIVE_TOOL_ERROR_TURNS = 3
MAX_RECOVERY_FILE_BYTES = 2 * 1024 * 1024

PLAN_MODE_PROMPT = (
    "当前处于 PLAN（只读规划）模式：你只能使用只读工具调研信息并输出清晰、可执行的计划，"
    "不得修改任何文件或执行有副作用的命令。请先充分核实事实，再给出分步方案。"
)

INTERRUPTED_TOOL_OUTPUT = "Error: execution cancelled"


@dataclass
class LLMResponse:
    """单轮 LLM 流式调用的完整聚合结果。"""

    text: str = ""
    thinking: str = ""
    thinking_blocks: list[ThinkingBlock] = field(default_factory=list)
    tool_calls: list[ToolCallComplete] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    finish_reason: str = "stop"


class StreamCollector:
    """双路流式收集器：一边实时转交 AgentEvent，一边组装完整 LLMResponse。"""

    def __init__(self) -> None:
        self.response = LLMResponse()

    async def consume(self, stream: AsyncIterator[StreamEvent]) -> AsyncIterator[AgentEvent]:
        async for event in stream:
            if isinstance(event, ThinkingDelta):
                self.response.thinking += event.text
                yield AgentThinkingDelta(text=event.text)
            elif isinstance(event, ThinkingComplete):
                if not self.response.thinking:
                    self.response.thinking = event.thinking
                self.response.thinking_blocks.append(
                    ThinkingBlock(thinking=event.thinking, signature=event.signature)
                )
            elif isinstance(event, TextDelta):
                self.response.text += event.text
                yield AgentTextDelta(text=event.text)
            elif isinstance(event, ToolCallStart):
                yield AgentToolCallStart(
                    tool_id=event.tool_id,
                    tool_name=event.tool_name,
                )
            elif isinstance(event, ToolCallDelta):
                # 参数碎片已由 client.py 按 index 拼接，此处无需再处理。
                continue
            elif isinstance(event, ToolCallComplete):
                self.response.tool_calls.append(event)
            elif isinstance(event, StreamEnd):
                self.response.input_tokens += event.input_tokens
                self.response.output_tokens += event.output_tokens
                self.response.cache_read_tokens += event.cache_read_tokens
                self.response.cache_creation_tokens += event.cache_creation_tokens
                self.response.finish_reason = event.finish_reason


@dataclass(frozen=True)
class ToolBatch:
    """一批可并行或必须串行执行的工具调用。"""

    concurrent: bool
    calls: tuple[ToolCallComplete, ...]


def partition_tool_calls(
    tool_calls: list[ToolCallComplete],
    registry: ToolRegistry,
    permission_checker: PermissionChecker | None = None,
) -> list[ToolBatch]:
    """按安全性把工具调用拆成批次，同时严守原始调用顺序。"""
    batches: list[ToolBatch] = []
    concurrent_calls: list[ToolCallComplete] = []

    for call in tool_calls:
        tool = registry.get(call.tool_name)
        is_safe = (
            tool is not None
            and tool.is_concurrency_safe
            and call.parse_error is None
        )
        if is_safe and permission_checker is not None:
            # 需要审批或会被拒绝的调用必须串行，避免多个审批弹窗同时出现。
            is_safe = permission_checker.check(tool, call.arguments).effect == "allow"

        if is_safe:
            concurrent_calls.append(call)
            continue

        if concurrent_calls:
            batches.append(ToolBatch(concurrent=True, calls=tuple(concurrent_calls)))
            concurrent_calls = []
        batches.append(ToolBatch(concurrent=False, calls=(call,)))

    if concurrent_calls:
        batches.append(ToolBatch(concurrent=True, calls=tuple(concurrent_calls)))
    return batches


def _interrupted_result(call: ToolCallComplete) -> ToolResultBlock:
    return ToolResultBlock(
        tool_use_id=call.tool_id,
        tool_name=call.tool_name,
        content=INTERRUPTED_TOOL_OUTPUT,
        is_error=True,
    )


class Agent:
    """ReAct 主循环：LLM → 工具 → 结果回灌 → 继续，直到停止条件满足。"""

    def __init__(
        self,
        client: LLMClient,
        registry: ToolRegistry,
        protocol: Literal["openai", "anthropic"],
        mode: AgentMode = "default",
        max_iterations: int | None = None,
        on_message: Callable[[Message], None] | None = None,
        permission_checker: PermissionChecker | None = None,
        work_dir: str | Path | None = None,
        instructions: str = "",
        memory_store: MemoryStore | None = None,
        skill_loader: SkillLoader | None = None,
        active_skills: dict[str, str] | None = None,
        use_structured_prompt: bool = False,
        context_window: int = 128_000,
        sessions_dir: str | Path | None = None,
        session_id: str = "",
        transcript_path: str = "",
        enable_context_compression: bool = False,
        compact_breaker: CompactCircuitBreaker | None = None,
        recovery_state: RecoveryState | None = None,
        active_skill_tools: dict[str, tuple[str, ...]] | None = None,
        hook_engine: HookEngine | None = None,
        mcp_instructions: list[tuple[str, str]] | None = None,
        custom_system_prompt: str = "",
        agent_loader: AgentLoader | None = None,
        task_manager: TaskManager | None = None,
        agent_id: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        self.client = client
        self.registry = registry
        self.protocol = protocol
        self.mode = mode
        self.max_iterations = max_iterations
        self.on_message = on_message
        self.permission_checker = permission_checker
        self.work_dir = Path(work_dir).resolve() if work_dir is not None else None
        self.instructions = instructions
        self.memory_store = memory_store
        self.skill_loader = skill_loader
        self.active_skills = active_skills if active_skills is not None else {}
        self.use_structured_prompt = use_structured_prompt
        self.context_window = context_window
        self.sessions_dir = sessions_dir
        self.session_id = session_id
        self.transcript_path = transcript_path
        self.enable_context_compression = enable_context_compression
        self.compact_breaker = compact_breaker or CompactCircuitBreaker()
        self.recovery_state = recovery_state or RecoveryState()
        self.active_skill_tools = (
            active_skill_tools
            if active_skill_tools is not None
            else {}
        )
        self.hook_engine = hook_engine
        self.mcp_instructions = mcp_instructions or []
        self.custom_system_prompt = custom_system_prompt
        self.agent_loader = agent_loader
        self.task_manager = task_manager
        self.agent_id = agent_id
        self.trace_id = trace_id

    def _notify(self, message: Message) -> None:
        if self.on_message is not None:
            self.on_message(message)

    def _effective_work_dir(self) -> Path:
        if self.work_dir is not None:
            return self.work_dir
        tools = self.registry.list_tools()
        if tools:
            return tools[0].work_dir
        return Path.cwd().resolve()

    def _current_memory_prompt(self) -> str:
        if self.memory_store is None:
            return ""
        return self.memory_store.build_memory_prompt()

    def _build_stable_reminder(
        self,
        env: EnvironmentInfo,
        mode: AgentMode,
    ) -> tuple[str, str]:
        """构建运行期间保持不变的缓存前缀上下文。"""
        memory_prompt = self._current_memory_prompt()
        catalog = (
            self.skill_loader.get_catalog()
            if self.skill_loader is not None
            else []
        )
        subagent_catalog = (
            self.agent_loader.get_catalog()
            if self.agent_loader is not None
            else []
        )
        stable = build_runtime_context(
            env,
            instructions=self.instructions,
            memory_prompt=memory_prompt,
            skill_catalog=catalog,
            mcp_instructions=self.mcp_instructions,
            subagent_catalog=subagent_catalog,
        )
        if mode == "plan":
            stable = (
                f"{stable}\n\n"
                f"{wrap_system_reminder(PLAN_MODE_FULL_REMINDER)}"
            )
        return stable, memory_prompt

    def _build_dynamic_reminder(
        self,
        turn: int,
        mode: AgentMode,
        initial_memory_prompt: str,
        pending_notifications: Sequence[TaskNotification] = (),
    ) -> str:
        parts: list[str] = []
        if mode == "plan" and turn > 1:
            parts.append(build_plan_mode_reminder(turn))

        if self.active_skills:
            lines = ["## Active Skills"]
            for name, sop in self.active_skills.items():
                lines.append(f"### {name}\n{sop.strip()}")
            parts.append("\n\n".join(lines))

        current_memory = self._current_memory_prompt()
        if current_memory and current_memory != initial_memory_prompt:
            parts.append(f"## Updated Auto Memory\n{current_memory}")

        deferred = self.registry.get_deferred_tool_names()
        if deferred:
            parts.append(
                "## Deferred Tools (use tool_search to load)\n"
                + ", ".join(deferred)
            )

        if pending_notifications:
            notification_text = format_task_notifications(
                pending_notifications
            )
            if notification_text:
                parts.append(
                    "## Background SubAgent Notifications\n"
                    + notification_text
                )

        if not parts:
            return ""
        return wrap_system_reminder("\n\n".join(parts))

    def _inject_reminder(
        self,
        messages: list[dict[str, Any]],
        reminder: str,
    ) -> list[dict[str, Any]]:
        """把稳定上下文注入首条 user 消息，不写入持久化历史。"""
        if not reminder:
            return messages
        if not messages:
            return [{"role": "user", "content": reminder}]

        first = messages[0]
        if first.get("role") != "user":
            return [{"role": "user", "content": reminder}, *messages]

        content = first.get("content")
        merged = dict(first)
        if isinstance(content, str):
            merged["content"] = (
                f"{reminder}\n\n{content}" if content else reminder
            )
        elif isinstance(content, list):
            merged["content"] = [
                {"type": "text", "text": reminder},
                *content,
            ]
        else:
            merged["content"] = reminder
        return [merged, *messages[1:]]

    def _inject_tail_reminder(
        self,
        messages: list[dict[str, Any]],
        reminder: str,
    ) -> list[dict[str, Any]]:
        """把每轮变化内容附加在最后一条消息末尾，不新增连续 user 消息。"""
        if not reminder:
            return messages

        if messages and messages[-1].get("role") in ("user", "tool"):
            merged = dict(messages[-1])
            content = merged.get("content")
            if isinstance(content, str):
                merged["content"] = (
                    f"{content}\n\n{reminder}" if content else reminder
                )
            elif isinstance(content, list):
                merged["content"] = [
                    *content,
                    {"type": "text", "text": reminder},
                ]
            else:
                merged["content"] = reminder
            return [*messages[:-1], merged]

        return [*messages, {"role": "user", "content": reminder}]

    def _effective_tool_whitelist(self) -> set[str] | None:
        """已激活 Skill 白名单交集；系统级 load_skill 永远豁免保留。"""
        whitelists: list[set[str]] = []
        for name in self.active_skills:
            tools: tuple[str, ...] | None = None
            if name in self.active_skill_tools:
                # 空元组也要走缓存命中判断，避免每轮重复读盘。
                tools = self.active_skill_tools[name]
            elif self.skill_loader is not None:
                skill = self.skill_loader.get(name)
                if skill is not None:
                    tools = skill.allowed_tools
            if tools:
                whitelists.append(set(tools))

        if not whitelists:
            return None
        allowed = set.intersection(*whitelists)
        allowed |= SYSTEM_EXEMPT_TOOLS
        return allowed

    def _active_schemas(self, mode: AgentMode) -> list[dict[str, Any]]:
        """按 plan 模式与已激活 Skill 白名单双重过滤可用工具。"""
        schemas = self.registry.get_schemas(self.protocol)

        allowed_names: set[str] | None = None
        if mode == "plan":
            allowed_names = {
                tool.name
                for tool in self.registry.list_tools()
                if tool.is_read_only
                and (
                    not tool.should_defer
                    or self.registry.is_discovered(tool.name)
                )
            }

        whitelist = self._effective_tool_whitelist()
        if whitelist is not None:
            allowed_names = (
                whitelist
                if allowed_names is None
                else allowed_names & whitelist
            )

        if allowed_names is None:
            return schemas
        if self.protocol == "openai":
            return [
                schema
                for schema in schemas
                if schema["function"]["name"] in allowed_names
            ]
        return [
            schema
            for schema in schemas
            if schema["name"] in allowed_names
        ]

    # ------------------------------------------------------------------
    # Hook 生命周期（Step 9A）
    # ------------------------------------------------------------------

    def _drain_hook_events(self) -> list[AgentHookNotification]:
        if self.hook_engine is None:
            return []
        return [
            AgentHookNotification(
                hook_id=notification.hook_id,
                event=notification.event,
                output=notification.output,
                success=notification.success,
                rejected=notification.rejected,
            )
            for notification in self.hook_engine.drain_notifications()
        ]

    def _latest_user_text(self, conversation: ConversationManager) -> str:
        for message in reversed(conversation.get_messages()):
            if message.role == "user" and message.content.strip():
                return message.content
        return ""

    def _hook_context(
        self,
        event: LifecycleEvent,
        *,
        tool_name: str = "",
        tool_args: dict[str, Any] | None = None,
        message: str = "",
        error: str = "",
    ) -> HookContext:
        return HookContext(
            event_name=event.value,
            tool_name=tool_name,
            tool_args=dict(tool_args or {}),
            message=message,
            error=error,
            work_dir=self._effective_work_dir(),
        )

    async def _run_pre_tool_hook(
        self,
        call: ToolCallComplete,
    ) -> ToolResult | None:
        if self.hook_engine is None:
            return None
        error, _notifications = await self.hook_engine.run_pre_tool_hooks(
            self._hook_context(
                LifecycleEvent.PRE_TOOL_USE,
                tool_name=call.tool_name,
                tool_args=call.arguments,
            )
        )
        if error is None:
            return None
        return ToolResult(
            output=f"Hook rejected ({error.hook_id}): {error.reason}",
            is_error=True,
        )

    async def _run_post_tool_hook(
        self,
        call: ToolCallComplete,
        result: ToolResult,
    ) -> None:
        if self.hook_engine is None:
            return
        await self.hook_engine.run_hooks(
            LifecycleEvent.POST_TOOL_USE.value,
            self._hook_context(
                LifecycleEvent.POST_TOOL_USE,
                tool_name=call.tool_name,
                tool_args=call.arguments,
                message=result.output,
                error=result.output if result.is_error else "",
            ),
        )

    # ------------------------------------------------------------------
    # 上下文压缩（Step 8）
    # ------------------------------------------------------------------

    def _tool_results_dir(self) -> Path:
        sessions_dir = (
            Path(self.sessions_dir)
            if self.sessions_dir is not None
            else DEFAULT_SESSIONS_DIR
        )
        return spill_dir(sessions_dir, self.session_id)

    def _record_usage_anchor(
        self,
        conversation: ConversationManager,
        response: LLMResponse,
    ) -> None:
        if not self.enable_context_compression:
            return
        conversation.record_usage_anchor(
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cache_read_tokens=response.cache_read_tokens,
            cache_creation_tokens=response.cache_creation_tokens,
            protocol=self.protocol,
        )

    def _record_recovery(
        self,
        call: ToolCallComplete,
        result: ToolResult,
        arguments: Mapping[str, Any],
    ) -> None:
        """成功执行 read_file / load_skill 后记录压缩恢复快照。"""
        if not self.enable_context_compression or result.is_error:
            return

        if call.tool_name == "read_file":
            raw = arguments.get("file_path")
            if not isinstance(raw, str) or not raw:
                return
            work_dir = self._effective_work_dir()
            path = Path(raw)
            resolved = (
                path.resolve()
                if path.is_absolute()
                else (work_dir / path).resolve()
            )
            try:
                resolved.relative_to(work_dir.resolve())
                if not resolved.is_file():
                    return
                if resolved.stat().st_size > MAX_RECOVERY_FILE_BYTES:
                    return
            except (OSError, ValueError):
                return
            self.recovery_state.record_file_read(str(resolved), result.output)
            return

        if call.tool_name == "load_skill":
            name = arguments.get("name")
            if (
                isinstance(name, str)
                and name
                and name in self.active_skills
            ):
                # 仅记录真正激活进主上下文的 Skill；fork 隔离执行绝不复活。
                self.recovery_state.record_skill_invocation(
                    name,
                    self.active_skills[name],
                )

    def _prepare_tool_results(
        self,
        tool_results: list[ToolResultBlock],
        call_arguments: Mapping[str, dict[str, Any]],
    ) -> list[ToolResultBlock]:
        """Layer 1：批次结果进入历史前完成单条落盘与聚合预算。"""
        if not self.enable_context_compression or not tool_results:
            return tool_results

        session_dir = self._tool_results_dir()
        work_dir = self._effective_work_dir()
        exempt_ids = {
            result.tool_use_id
            for result in tool_results
            if is_spill_readback(
                result.tool_name,
                call_arguments.get(result.tool_use_id, {}),
                session_dir,
                work_dir,
            )
        }

        prepared: list[ToolResultBlock] = []
        for result in tool_results:
            if result.tool_use_id in exempt_ids:
                prepared.append(result)
                continue
            content, spilled = spill_single_tool_result(
                result.tool_use_id,
                result.content,
                session_dir,
            )
            if spilled:
                # 单条已落盘的结果不再参与聚合预算，避免二次包装嵌套预览。
                exempt_ids.add(result.tool_use_id)
                prepared.append(replace(result, content=content))
            else:
                prepared.append(result)

        return apply_tool_result_budget(prepared, session_dir, exempt_ids)

    def _save_partial(
        self,
        conversation: ConversationManager,
        response: LLMResponse,
    ) -> None:
        """取消/中断时保存已生成的部分正文（有工具调用时不落盘，避免残缺配对）。"""
        if not response.text or response.tool_calls:
            return
        message = conversation.add_assistant_message(
            response.text,
            response.thinking or None,
            thinking_blocks=response.thinking_blocks,
        )
        self._record_usage_anchor(conversation, response)
        self._notify(message)

    async def _execute_one(
        self,
        call: ToolCallComplete,
        mode: AgentMode,
        arguments: dict[str, Any] | None = None,
    ) -> tuple[ToolResult, float]:
        start = time.perf_counter()
        effective_arguments = call.arguments if arguments is None else arguments
        if call.parse_error:
            result = ToolResult(
                output=f"Error: invalid tool arguments JSON: {call.parse_error}",
                is_error=True,
            )
        else:
            tool = self.registry.get(call.tool_name)
            whitelist = self._effective_tool_whitelist()
            if (
                whitelist is not None
                and call.tool_name not in whitelist
            ):
                result = ToolResult(
                    output=(
                        f"Error: tool '{call.tool_name}' is not allowed "
                        "by active skill whitelist"
                    ),
                    is_error=True,
                )
            elif mode == "plan" and tool is not None and not tool.is_read_only:
                result = ToolResult(
                    output=(
                        f"Error: tool '{call.tool_name}' is not allowed in plan mode"
                    ),
                    is_error=True,
                )
            else:
                result = await self.registry.execute_tool(
                    call.tool_name,
                    effective_arguments,
                    truncate=not self.enable_context_compression,
                )
                self._record_recovery(call, result, effective_arguments)
        return result, time.perf_counter() - start

    async def _execute_with_permission(
        self,
        call: ToolCallComplete,
        mode: AgentMode,
    ) -> AsyncIterator[AgentPermissionRequest | tuple[ToolResult, float]]:
        """执行前做权限检查；需要审批时产出请求并挂起等待上层解决。"""
        checker = self.permission_checker
        tool = self.registry.get(call.tool_name)
        if checker is None or tool is None or call.parse_error:
            yield await self._execute_one(call, mode)
            return

        decision = checker.check(tool, call.arguments)
        if decision.effect == "deny":
            yield (
                ToolResult(
                    output=(
                        f"Permission denied ({decision.layer}): "
                        f"{decision.reason}"
                    ),
                    is_error=True,
                ),
                0.0,
            )
            return

        if decision.effect == "ask":
            if self.hook_engine is not None:
                await self.hook_engine.run_hooks(
                    LifecycleEvent.PERMISSION_REQUEST.value,
                    self._hook_context(
                        LifecycleEvent.PERMISSION_REQUEST,
                        tool_name=call.tool_name,
                        tool_args=call.arguments,
                        message=decision.reason,
                    ),
                )
            future: asyncio.Future[ApprovalDecision] = (
                asyncio.get_running_loop().create_future()
            )
            yield AgentPermissionRequest(
                request_id=uuid.uuid4().hex,
                tool_id=call.tool_id,
                tool_name=call.tool_name,
                arguments=call.arguments,
                description=checker.describe_action(
                    call.tool_name, call.arguments
                ),
                reason=decision.reason,
                allow_persist=decision.allow_persist,
                future=future,
            )
            approval = await future

            if approval.action == "deny":
                denied = f"User denied tool '{call.tool_name}'"
                if approval.feedback:
                    denied += f": {approval.feedback}"
                yield ToolResult(output=denied, is_error=True), 0.0
                return

            arguments = call.arguments
            if approval.updated_arguments is not None:
                arguments = approval.updated_arguments
                violation = checker.recheck_updated_arguments(tool, arguments)
                if violation is not None:
                    yield (
                        ToolResult(
                            output=(
                                "Permission denied (updated arguments): "
                                f"{violation}"
                            ),
                            is_error=True,
                        ),
                        0.0,
                    )
                    return

            pattern = checker.build_approval_pattern(
                call.tool_name, arguments
            )
            if approval.action == "allow_session" and decision.allow_persist:
                checker.add_session_allow(call.tool_name, pattern)
            elif approval.action == "allow_always" and decision.allow_persist:
                checker.add_permanent_allow(call.tool_name, pattern)

            result, elapsed = await self._execute_one(
                call,
                mode,
                arguments=arguments,
            )
            notes: list[str] = []
            if approval.updated_arguments is not None:
                notes.append("用户修改了工具参数后批准")
            if approval.feedback:
                notes.append(approval.feedback)
            if notes:
                result = ToolResult(
                    output=f"{result.output}\n\n[User note: {'; '.join(notes)}]",
                    is_error=result.is_error,
                )
            yield result, elapsed
            return

        yield await self._execute_one(call, mode)

    async def run(
        self,
        conversation: ConversationManager,
        *,
        system_prompt: str = "",
        effort: EffortLevel = "medium",
        max_iterations: int | None = None,
        mode: AgentMode | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[AgentEvent]:
        effective_mode = mode or self.mode
        if self.permission_checker is not None:
            self.permission_checker.mode = PermissionMode(effective_mode)
        limit = (
            max_iterations
            or self.max_iterations
            or EFFORT_MAX_ITERATIONS[effort]
        )
        if self.use_structured_prompt:
            custom_prompt = "\n\n".join(
                part
                for part in (system_prompt, self.custom_system_prompt)
                if part.strip()
            )
            effective_prompt = build_system_prompt(
                custom_prompt=custom_prompt
            )
        else:
            effective_prompt = system_prompt
            if self.custom_system_prompt.strip():
                effective_prompt = (
                    f"{effective_prompt}\n\n{self.custom_system_prompt}"
                    if effective_prompt
                    else self.custom_system_prompt
                )
            if effective_mode == "plan":
                effective_prompt = (
                    f"{effective_prompt}\n\n{PLAN_MODE_PROMPT}"
                    if effective_prompt
                    else PLAN_MODE_PROMPT
                )

        stable_reminder = ""
        initial_memory_prompt = ""
        if self.use_structured_prompt:
            env = detect_environment(self._effective_work_dir())
            stable_reminder, initial_memory_prompt = self._build_stable_reminder(
                env,
                effective_mode,
            )

        turn = 0
        total_in = 0
        total_out = 0
        total_cache_read = 0
        total_cache_creation = 0
        consecutive_error_turns = 0
        tool_rounds = 0

        while True:
            if cancel_event is not None and cancel_event.is_set():
                yield AgentLoopComplete(
                    total_turns=turn,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    total_cache_read_tokens=total_cache_read,
                    total_cache_creation_tokens=total_cache_creation,
                    stop_reason="cancelled",
                )
                return

            if turn >= limit:
                yield AgentError(
                    message=f"已达到最大迭代轮次上限（{limit} 轮），已自动停止。"
                )
                yield AgentLoopComplete(
                    total_turns=turn,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    total_cache_read_tokens=total_cache_read,
                    total_cache_creation_tokens=total_cache_creation,
                    stop_reason="max_iterations",
                )
                return

            pending_notifications: list[TaskNotification] = []
            if self.task_manager is not None:
                pending_notifications = (
                    self.task_manager.drain_notifications()
                )
                for notification in pending_notifications:
                    task = self.task_manager.get(notification.task_id)
                    event_type = {
                        "completed": "completed",
                        "failed": "failed",
                        "cancelled": "cancelled",
                    }.get(notification.status, "started")
                    yield AgentSubAgentEvent(
                        event_type=event_type,  # type: ignore[arg-type]
                        agent_id=(
                            task.agent_id
                            if task is not None
                            else notification.task_id
                        ),
                        agent_type=notification.agent_type,
                        description=notification.description,
                        task_id=notification.task_id,
                        summary=notification.summary,
                        turns=notification.turns,
                        elapsed=notification.elapsed,
                        worktree_path=notification.worktree_path,
                        worktree_branch=notification.worktree_branch,
                        is_error=notification.status
                        in ("failed", "cancelled"),
                    )

            turn += 1

            if self.hook_engine is not None:
                await self.hook_engine.run_hooks(
                    LifecycleEvent.TURN_START.value,
                    self._hook_context(LifecycleEvent.TURN_START),
                )
                for note in self._drain_hook_events():
                    yield note

            # 每轮动态重算：已激活 Skill 的白名单可能在工具执行后变化。
            active_schemas = self._active_schemas(effective_mode)

            if self.enable_context_compression:
                compact_result = await auto_compact(
                    conversation,
                    self.client,
                    self.context_window,
                    self._tool_results_dir(),
                    protocol=self.protocol,
                    manual=False,
                    breaker=self.compact_breaker,
                    recovery=self.recovery_state,
                    tool_schemas=active_schemas,
                    transcript_path=self.transcript_path,
                )
                if isinstance(compact_result, CompactEvent):
                    yield AgentCompactNotification(
                        before_tokens=compact_result.before_tokens,
                        after_tokens=compact_result.after_tokens,
                        message=(
                            "已压缩上下文："
                            f"{compact_result.before_tokens:,} → "
                            f"{compact_result.after_tokens:,} tokens"
                        ),
                        boundary=compact_result.boundary,
                    )
                    if self.hook_engine is not None:
                        await self.hook_engine.run_hooks(
                            LifecycleEvent.COMPACT.value,
                            self._hook_context(
                                LifecycleEvent.COMPACT,
                                message=(
                                    f"{compact_result.before_tokens} -> "
                                    f"{compact_result.after_tokens}"
                                ),
                            ),
                        )
                        for note in self._drain_hook_events():
                            yield note
                elif isinstance(compact_result, str):
                    # 熔断只跳过压缩，不阻断本轮正常对话。
                    yield AgentError(message=compact_result)

            collector = StreamCollector()
            hook_prompts: list[str] = []
            if self.hook_engine is not None:
                await self.hook_engine.run_hooks(
                    LifecycleEvent.PRE_SEND.value,
                    self._hook_context(
                        LifecycleEvent.PRE_SEND,
                        message=self._latest_user_text(conversation),
                    ),
                )
                for note in self._drain_hook_events():
                    yield note
                hook_prompts = self.hook_engine.consume_prompt_messages()

            api_messages = conversation.to_api_messages(self.protocol)
            if self.use_structured_prompt:
                api_messages = self._inject_reminder(
                    api_messages,
                    stable_reminder,
                )
                dynamic_reminder = self._build_dynamic_reminder(
                    turn,
                    effective_mode,
                    initial_memory_prompt,
                    pending_notifications,
                )
                api_messages = self._inject_tail_reminder(
                    api_messages,
                    dynamic_reminder,
                )
            elif pending_notifications:
                notification_text = format_task_notifications(
                    pending_notifications
                )
                if notification_text:
                    api_messages = self._inject_tail_reminder(
                        api_messages,
                        wrap_system_reminder(
                            "## Background SubAgent Notifications\n"
                            + notification_text
                        ),
                    )
            if hook_prompts:
                hook_reminder = wrap_system_reminder(
                    "## Hook Reminders\n\n" + "\n\n".join(hook_prompts)
                )
                api_messages = self._inject_tail_reminder(
                    api_messages,
                    hook_reminder,
                )
            stream = self.client.stream_chat(
                api_messages,
                system_prompt=effective_prompt,
                tools=active_schemas,
            )

            cancelled_during_stream = False
            try:
                async for agent_event in collector.consume(stream):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled_during_stream = True
                        break
                    yield agent_event
            except asyncio.CancelledError:
                self._save_partial(conversation, collector.response)
                raise
            except Exception as exc:  # noqa: BLE001 - Agent 需把流错误转成事件
                self._save_partial(conversation, collector.response)
                if self.hook_engine is not None:
                    await self.hook_engine.run_hooks(
                        LifecycleEvent.ERROR.value,
                        self._hook_context(
                            LifecycleEvent.ERROR,
                            error=str(exc),
                        ),
                    )
                    for note in self._drain_hook_events():
                        yield note
                yield AgentError(message=str(exc))
                yield AgentLoopComplete(
                    total_turns=turn,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    total_cache_read_tokens=total_cache_read,
                    total_cache_creation_tokens=total_cache_creation,
                    stop_reason="error",
                )
                return

            if cancelled_during_stream:
                self._save_partial(conversation, collector.response)
                yield AgentLoopComplete(
                    total_turns=turn,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    total_cache_read_tokens=total_cache_read,
                    total_cache_creation_tokens=total_cache_creation,
                    stop_reason="cancelled",
                )
                return

            response = collector.response
            total_in += response.input_tokens
            total_out += response.output_tokens
            total_cache_read += response.cache_read_tokens
            total_cache_creation += response.cache_creation_tokens
            yield AgentTurnComplete(
                turn=turn,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cache_read_tokens=response.cache_read_tokens,
                cache_creation_tokens=response.cache_creation_tokens,
            )

            if self.hook_engine is not None:
                await self.hook_engine.run_hooks(
                    LifecycleEvent.POST_RECEIVE.value,
                    self._hook_context(
                        LifecycleEvent.POST_RECEIVE,
                        message=response.text,
                    ),
                )
                for note in self._drain_hook_events():
                    yield note

            if not response.tool_calls:
                if response.text or (turn > 1 and tool_rounds > 0):
                    final_text = response.text or "(工具已执行完成)"
                    message = conversation.add_assistant_message(
                        final_text,
                        response.thinking or None,
                        thinking_blocks=response.thinking_blocks,
                    )
                    self._notify(message)
                self._record_usage_anchor(conversation, response)
                if self.hook_engine is not None:
                    await self.hook_engine.run_hooks(
                        LifecycleEvent.TURN_END.value,
                        self._hook_context(
                            LifecycleEvent.TURN_END,
                            message=response.text,
                        ),
                    )
                    for note in self._drain_hook_events():
                        yield note
                yield AgentLoopComplete(
                    total_turns=turn,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    total_cache_read_tokens=total_cache_read,
                    total_cache_creation_tokens=total_cache_creation,
                    stop_reason="completed",
                )
                return

            tool_uses = [
                ToolUseBlock(
                    tool_use_id=call.tool_id,
                    tool_name=call.tool_name,
                    arguments=call.arguments,
                )
                for call in response.tool_calls
            ]
            assistant_message = conversation.add_assistant_message(
                response.text,
                response.thinking or None,
                tool_uses=tool_uses,
                thinking_blocks=response.thinking_blocks,
            )
            self._record_usage_anchor(conversation, response)
            self._notify(assistant_message)
            tool_rounds += 1

            all_calls = list(response.tool_calls)
            call_arguments = {
                call.tool_id: call.arguments for call in all_calls
            }
            batches = partition_tool_calls(
                all_calls,
                self.registry,
                self.permission_checker,
            )
            result_blocks: list[ToolResultBlock] = []
            processed = 0
            cancelled = False

            for batch in batches:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                for call in batch.calls:
                    yield AgentToolUse(
                        tool_id=call.tool_id,
                        tool_name=call.tool_name,
                        arguments=call.arguments,
                    )

                # 并发批次也逐条先跑 pre_tool_use，绝不漏检。
                pre_rejections: dict[str, ToolResult] = {}
                if (
                    self.hook_engine is not None
                    and self.hook_engine.has_pre_tool_hooks()
                ):
                    for call in batch.calls:
                        if call.parse_error:
                            continue
                        rejection = await self._run_pre_tool_hook(call)
                        if rejection is not None:
                            pre_rejections[call.tool_id] = rejection
                    for note in self._drain_hook_events():
                        yield note

                if batch.concurrent and len(batch.calls) > 1:
                    executable = [
                        call
                        for call in batch.calls
                        if call.tool_id not in pre_rejections
                    ]
                    outcomes_map: dict[
                        str, tuple[ToolResult, float]
                    ] = {}
                    if executable:
                        try:
                            outcomes = await asyncio.gather(
                                *(
                                    self._execute_one(call, effective_mode)
                                    for call in executable
                                )
                            )
                        except asyncio.CancelledError:
                            for call in all_calls[processed:]:
                                result_blocks.append(
                                    _interrupted_result(call)
                                )
                            message = conversation.add_tool_results_message(
                                self._prepare_tool_results(
                                    result_blocks,
                                    call_arguments,
                                )
                            )
                            self._notify(message)
                            raise

                        for call, outcome in zip(executable, outcomes):
                            outcomes_map[call.tool_id] = outcome

                    for call in batch.calls:
                        if call.tool_id in pre_rejections:
                            result = pre_rejections[call.tool_id]
                            elapsed = 0.0
                        else:
                            result, elapsed = outcomes_map[call.tool_id]
                        result_blocks.append(
                            ToolResultBlock(
                                tool_use_id=call.tool_id,
                                tool_name=call.tool_name,
                                content=result.output,
                                is_error=result.is_error,
                            )
                        )
                        yield AgentToolResult(
                            tool_id=call.tool_id,
                            tool_name=call.tool_name,
                            output=result.output,
                            is_error=result.is_error,
                            elapsed=elapsed,
                        )
                        if call.tool_id not in pre_rejections:
                            if not call.parse_error:
                                await self._run_post_tool_hook(call, result)
                    for note in self._drain_hook_events():
                        yield note
                    processed += len(batch.calls)
                    continue

                for call in batch.calls:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    if call.tool_id in pre_rejections:
                        result = pre_rejections[call.tool_id]
                        elapsed = 0.0
                    else:
                        outcome: tuple[ToolResult, float] | None = None
                        try:
                            async for item in self._execute_with_permission(
                                call,
                                effective_mode,
                            ):
                                if isinstance(item, AgentPermissionRequest):
                                    yield item
                                    for note in self._drain_hook_events():
                                        yield note
                                else:
                                    outcome = item
                        except asyncio.CancelledError:
                            for remaining in all_calls[processed:]:
                                result_blocks.append(
                                    _interrupted_result(remaining)
                                )
                            message = conversation.add_tool_results_message(
                                self._prepare_tool_results(
                                    result_blocks,
                                    call_arguments,
                                )
                            )
                            self._notify(message)
                            raise
                        if outcome is None:
                            outcome = (
                                ToolResult(
                                    output=INTERRUPTED_TOOL_OUTPUT,
                                    is_error=True,
                                ),
                                0.0,
                            )
                        result, elapsed = outcome
                    result_blocks.append(
                        ToolResultBlock(
                            tool_use_id=call.tool_id,
                            tool_name=call.tool_name,
                            content=result.output,
                            is_error=result.is_error,
                        )
                    )
                    yield AgentToolResult(
                        tool_id=call.tool_id,
                        tool_name=call.tool_name,
                        output=result.output,
                        is_error=result.is_error,
                        elapsed=elapsed,
                    )
                    if call.tool_id not in pre_rejections:
                        if not call.parse_error:
                            await self._run_post_tool_hook(call, result)
                    for note in self._drain_hook_events():
                        yield note
                    processed += 1
                if cancelled:
                    break

            if cancelled:
                for call in all_calls[processed:]:
                    result_blocks.append(_interrupted_result(call))
                    yield AgentToolResult(
                        tool_id=call.tool_id,
                        tool_name=call.tool_name,
                        output=INTERRUPTED_TOOL_OUTPUT,
                        is_error=True,
                        elapsed=0.0,
                    )
                message = conversation.add_tool_results_message(
                    self._prepare_tool_results(result_blocks, call_arguments)
                )
                self._notify(message)
                if self.hook_engine is not None:
                    await self.hook_engine.run_hooks(
                        LifecycleEvent.TURN_END.value,
                        self._hook_context(
                            LifecycleEvent.TURN_END,
                            message=response.text,
                        ),
                    )
                    for note in self._drain_hook_events():
                        yield note
                yield AgentLoopComplete(
                    total_turns=turn,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    total_cache_read_tokens=total_cache_read,
                    total_cache_creation_tokens=total_cache_creation,
                    stop_reason="cancelled",
                )
                return

            message = conversation.add_tool_results_message(
                self._prepare_tool_results(result_blocks, call_arguments)
            )
            self._notify(message)

            if self.hook_engine is not None:
                await self.hook_engine.run_hooks(
                    LifecycleEvent.TURN_END.value,
                    self._hook_context(
                        LifecycleEvent.TURN_END,
                        message=response.text,
                    ),
                )
                for note in self._drain_hook_events():
                    yield note

            if all(block.is_error for block in result_blocks):
                consecutive_error_turns += 1
            else:
                consecutive_error_turns = 0

            if consecutive_error_turns >= MAX_CONSECUTIVE_TOOL_ERROR_TURNS:
                yield AgentError(
                    message="连续多次工具调用失败，已触发保护性中止。"
                )
                yield AgentLoopComplete(
                    total_turns=turn,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    total_cache_read_tokens=total_cache_read,
                    total_cache_creation_tokens=total_cache_creation,
                    stop_reason="consecutive_tool_errors",
                )
                return

    async def manual_compact(
        self,
        conversation: ConversationManager,
        *,
        focus: str = "",
    ) -> AgentCompactNotification | AgentError:
        """手动触发 Layer 2 压缩（绕过阈值与熔断器）。"""
        result = await auto_compact(
            conversation,
            self.client,
            self.context_window,
            self._tool_results_dir(),
            protocol=self.protocol,
            manual=True,
            breaker=self.compact_breaker,
            recovery=self.recovery_state,
            tool_schemas=self._active_schemas(self.mode),
            transcript_path=self.transcript_path,
            focus=focus,
        )
        if isinstance(result, CompactEvent):
            if self.hook_engine is not None:
                await self.hook_engine.run_hooks(
                    LifecycleEvent.COMPACT.value,
                    self._hook_context(
                        LifecycleEvent.COMPACT,
                        message=(
                            f"{result.before_tokens} -> "
                            f"{result.after_tokens}"
                        ),
                    ),
                )
            return AgentCompactNotification(
                before_tokens=result.before_tokens,
                after_tokens=result.after_tokens,
                message=(
                    "已压缩上下文："
                    f"{result.before_tokens:,} → "
                    f"{result.after_tokens:,} tokens"
                ),
                boundary=result.boundary,
            )
        if isinstance(result, str):
            return AgentError(message=result)
        return AgentError(message="当前对话较短，暂无可压缩的早期历史")

"""异步 ReAct Agent 引擎（与 Web / 存储完全解耦）。"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from assistant.core.client import LLMClient
from assistant.core.conversation import (
    ConversationManager,
    Message,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from assistant.core.events import (
    AgentError,
    AgentEvent,
    AgentLoopComplete,
    AgentPermissionRequest,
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
from assistant.core.permissions.checker import PermissionChecker
from assistant.core.permissions.modes import PermissionMode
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
    ) -> None:
        self.client = client
        self.registry = registry
        self.protocol = protocol
        self.mode = mode
        self.max_iterations = max_iterations
        self.on_message = on_message
        self.permission_checker = permission_checker

    def _notify(self, message: Message) -> None:
        if self.on_message is not None:
            self.on_message(message)

    def _active_schemas(self, mode: AgentMode) -> list[dict[str, Any]]:
        schemas = self.registry.get_schemas(self.protocol)
        if mode != "plan":
            return schemas

        read_only_names = {
            tool.name
            for tool in self.registry.list_tools()
            if tool.is_read_only and not tool.should_defer
        }
        if self.protocol == "openai":
            return [
                schema
                for schema in schemas
                if schema["function"]["name"] in read_only_names
            ]
        return [schema for schema in schemas if schema["name"] in read_only_names]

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
        self._notify(message)

    async def _execute_one(
        self,
        call: ToolCallComplete,
        mode: AgentMode,
        arguments: dict[str, Any] | None = None,
    ) -> tuple[ToolResult, float]:
        start = time.perf_counter()
        if call.parse_error:
            result = ToolResult(
                output=f"Error: invalid tool arguments JSON: {call.parse_error}",
                is_error=True,
            )
        else:
            tool = self.registry.get(call.tool_name)
            if mode == "plan" and tool is not None and not tool.is_read_only:
                result = ToolResult(
                    output=(
                        f"Error: tool '{call.tool_name}' is not allowed in plan mode"
                    ),
                    is_error=True,
                )
            else:
                result = await self.registry.execute_tool(
                    call.tool_name,
                    call.arguments if arguments is None else arguments,
                )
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
        effective_prompt = system_prompt
        if effective_mode == "plan":
            effective_prompt = (
                f"{system_prompt}\n\n{PLAN_MODE_PROMPT}"
                if system_prompt
                else PLAN_MODE_PROMPT
            )
        active_schemas = self._active_schemas(effective_mode)

        turn = 0
        total_in = 0
        total_out = 0
        consecutive_error_turns = 0
        tool_rounds = 0

        while True:
            if cancel_event is not None and cancel_event.is_set():
                yield AgentLoopComplete(
                    total_turns=turn,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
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
                    stop_reason="max_iterations",
                )
                return

            turn += 1
            collector = StreamCollector()
            stream = self.client.stream_chat(
                conversation.to_api_messages(self.protocol),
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
                yield AgentError(message=str(exc))
                yield AgentLoopComplete(
                    total_turns=turn,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    stop_reason="error",
                )
                return

            if cancelled_during_stream:
                self._save_partial(conversation, collector.response)
                yield AgentLoopComplete(
                    total_turns=turn,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    stop_reason="cancelled",
                )
                return

            response = collector.response
            total_in += response.input_tokens
            total_out += response.output_tokens
            yield AgentTurnComplete(
                turn=turn,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
            )

            if not response.tool_calls:
                if response.text or (turn > 1 and tool_rounds > 0):
                    final_text = response.text or "(工具已执行完成)"
                    message = conversation.add_assistant_message(
                        final_text,
                        response.thinking or None,
                        thinking_blocks=response.thinking_blocks,
                    )
                    self._notify(message)
                yield AgentLoopComplete(
                    total_turns=turn,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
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
            self._notify(assistant_message)
            tool_rounds += 1

            all_calls = list(response.tool_calls)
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

                if batch.concurrent and len(batch.calls) > 1:
                    try:
                        outcomes = await asyncio.gather(
                            *(
                                self._execute_one(call, effective_mode)
                                for call in batch.calls
                            )
                        )
                    except asyncio.CancelledError:
                        for call in all_calls[processed:]:
                            result_blocks.append(_interrupted_result(call))
                        message = conversation.add_tool_results_message(result_blocks)
                        self._notify(message)
                        raise

                    for call, (result, elapsed) in zip(batch.calls, outcomes):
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
                    processed += len(batch.calls)
                    continue

                for call in batch.calls:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    outcome: tuple[ToolResult, float] | None = None
                    try:
                        async for item in self._execute_with_permission(
                            call,
                            effective_mode,
                        ):
                            if isinstance(item, AgentPermissionRequest):
                                yield item
                            else:
                                outcome = item
                    except asyncio.CancelledError:
                        for remaining in all_calls[processed:]:
                            result_blocks.append(_interrupted_result(remaining))
                        message = conversation.add_tool_results_message(result_blocks)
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
                message = conversation.add_tool_results_message(result_blocks)
                self._notify(message)
                yield AgentLoopComplete(
                    total_turns=turn,
                    total_input_tokens=total_in,
                    total_output_tokens=total_out,
                    stop_reason="cancelled",
                )
                return

            message = conversation.add_tool_results_message(result_blocks)
            self._notify(message)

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
                    stop_reason="consecutive_tool_errors",
                )
                return

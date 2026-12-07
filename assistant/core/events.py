"""统一异步流式事件定义。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class ThinkingDelta:
    """思考流增量（DeepSeek reasoning_content / Claude thinking）。"""

    text: str


@dataclass(frozen=True)
class ThinkingComplete:
    """思考块结束（Anthropic 需要回传 signature；DeepSeek signature 为空串）。"""

    thinking: str
    signature: str = ""


@dataclass(frozen=True)
class TextDelta:
    """正文流增量。"""

    text: str


@dataclass(frozen=True)
class ToolCallStart:
    """检测到模型开始发起工具调用（便于前端即时显示加载态）。"""

    tool_id: str
    tool_name: str


@dataclass(frozen=True)
class ToolCallDelta:
    """工具调用 JSON 参数的流式碎片。"""

    tool_id: str
    text: str


@dataclass(frozen=True)
class ToolCallComplete:
    """单次工具调用参数已拼接完成并解析为 dict。"""

    tool_id: str
    tool_name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    parse_error: str | None = None


@dataclass(frozen=True)
class StreamEnd:
    """一次流式回复结束时的用量与终止原因。"""

    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = "stop"
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0


StreamEvent = (
    ThinkingDelta
    | ThinkingComplete
    | TextDelta
    | ToolCallStart
    | ToolCallDelta
    | ToolCallComplete
    | StreamEnd
)


# ---------------------------------------------------------------------------
# 高层 Agent 事件：Agent 引擎只产出这些事件，与 Web / CLI 完全解耦。
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentThinkingDelta:
    """Agent 转发的一条思考增量。"""

    text: str


@dataclass(frozen=True)
class AgentTextDelta:
    """Agent 转发的一条正文增量。"""

    text: str


@dataclass(frozen=True)
class AgentToolCallStart:
    """模型开始发起工具调用。"""

    tool_id: str
    tool_name: str


@dataclass(frozen=True)
class AgentToolUse:
    """即将执行某个工具（参数已解析）。"""

    tool_id: str
    tool_name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class AgentToolResult:
    """单个工具执行完成。"""

    tool_id: str
    tool_name: str
    output: str
    is_error: bool
    elapsed: float


@dataclass(frozen=True)
class AgentTurnComplete:
    """一轮 LLM 调用结束（用于前端展示多轮进度）。"""

    turn: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0


@dataclass(frozen=True)
class AgentLoopComplete:
    """整个 ReAct 循环结束。"""

    total_turns: int
    total_input_tokens: int
    total_output_tokens: int
    stop_reason: Literal[
        "completed",
        "max_iterations",
        "cancelled",
        "consecutive_tool_errors",
        "error",
    ]
    total_cache_read_tokens: int = 0
    total_cache_creation_tokens: int = 0


@dataclass(frozen=True)
class AgentError:
    """Agent 级错误（由上层决定如何展示与回滚）。"""

    message: str


@dataclass(frozen=True)
class AgentCompactNotification:
    """上下文压缩完成通知（boundary 供上层持久化为 compact_boundary）。"""

    before_tokens: int
    after_tokens: int
    message: str
    boundary: Any = None


@dataclass(frozen=True)
class AgentHookNotification:
    """Hook 执行结果通知。"""

    hook_id: str
    event: str
    output: str
    success: bool
    rejected: bool = False


@dataclass(frozen=True)
class AgentSubAgentEvent:
    """SubAgent 生命周期事件（开始 / 完成 / 失败 / 取消）。"""

    event_type: Literal["started", "completed", "failed", "cancelled"]
    agent_id: str
    agent_type: str
    description: str
    task_id: str = ""
    summary: str = ""
    turns: int = 0
    elapsed: float = 0.0
    worktree_path: str = ""
    worktree_branch: str = ""
    is_error: bool = False


# ---------------------------------------------------------------------------
# 人在回路（HITL）审批事件
# ---------------------------------------------------------------------------

ApprovalAction = Literal["allow_once", "allow_session", "allow_always", "deny"]


@dataclass(frozen=True)
class ApprovalDecision:
    """用户对一次挂起审批的最终决定。"""

    action: ApprovalAction
    updated_arguments: dict[str, Any] | None = None
    feedback: str = ""


@dataclass(frozen=True)
class AgentPermissionRequest:
    """Agent 挂起等待人工审批的请求；future 由上层解决。"""

    request_id: str
    tool_id: str
    tool_name: str
    arguments: dict[str, Any]
    description: str
    reason: str
    allow_persist: bool
    future: asyncio.Future[ApprovalDecision]


AgentEvent = (
    AgentThinkingDelta
    | AgentTextDelta
    | AgentToolCallStart
    | AgentToolUse
    | AgentToolResult
    | AgentTurnComplete
    | AgentLoopComplete
    | AgentError
    | AgentCompactNotification
    | AgentHookNotification
    | AgentSubAgentEvent
    | AgentPermissionRequest
)

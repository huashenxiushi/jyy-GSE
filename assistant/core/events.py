"""统一异步流式事件定义。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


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


StreamEvent = (
    ThinkingDelta
    | ThinkingComplete
    | TextDelta
    | ToolCallStart
    | ToolCallDelta
    | ToolCallComplete
    | StreamEnd
)

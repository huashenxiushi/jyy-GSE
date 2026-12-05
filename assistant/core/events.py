"""统一异步流式事件定义。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThinkingDelta:
    """思考流增量（DeepSeek reasoning_content / Claude thinking）。"""

    text: str


@dataclass(frozen=True)
class TextDelta:
    """正文流增量。"""

    text: str


@dataclass(frozen=True)
class StreamEnd:
    """一次流式回复结束时的用量与终止原因。"""

    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = "stop"


StreamEvent = ThinkingDelta | TextDelta | StreamEnd

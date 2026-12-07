"""Fork 模式父会话历史的安全转换。"""

from __future__ import annotations

from dataclasses import replace
from collections.abc import Sequence

from assistant.core.conversation import (
    Message,
    ToolResultBlock,
)

FORK_PENDING_TOOL_PLACEHOLDER = (
    "[SubAgent forked before parent tool completed]"
)
FORK_BRIDGE_ACK = "收到，我将按隔离任务要求独立执行。"


def build_forked_messages(
    parent_messages: Sequence[Message],
    task_prompt: str,
) -> list[Message]:
    if not parent_messages:
        return [Message(role="user", content=task_prompt)]

    messages = [replace(message) for message in parent_messages]
    while messages and messages[0].role == "assistant":
        messages.pop(0)

    if (
        messages
        and messages[-1].role == "assistant"
        and messages[-1].tool_uses
    ):
        last = messages[-1]
        messages.append(
            Message(
                role="user",
                tool_results=tuple(
                    ToolResultBlock(
                        tool_use_id=use.tool_use_id,
                        tool_name=use.tool_name,
                        content=FORK_PENDING_TOOL_PLACEHOLDER,
                        is_error=False,
                    )
                    for use in last.tool_uses
                ),
            )
        )

    if messages and messages[-1].role == "user":
        messages.append(
            Message(role="assistant", content=FORK_BRIDGE_ACK)
        )

    messages.append(Message(role="user", content=task_prompt))
    return messages

"""内存多轮对话历史管理。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str
    thinking: str | None = None


class ConversationManager:
    """维护 user / assistant 交替的对话历史。"""

    def __init__(self) -> None:
        self._messages: list[Message] = []

    def add_user_message(self, content: str) -> Message:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("User message must not be empty")
        message = Message(role="user", content=content)
        self._messages.append(message)
        return message

    def add_assistant_message(self, content: str, thinking: str | None = None) -> Message:
        message = Message(role="assistant", content=content, thinking=thinking)
        self._messages.append(message)
        return message

    def pop_last_if_user(self) -> Message | None:
        """流式失败或取消且无有效正文时，回滚刚加入的 user 消息。"""
        if self._messages and self._messages[-1].role == "user":
            return self._messages.pop()
        return None

    def get_messages(self) -> list[Message]:
        return list(self._messages)

    def to_api_messages(self) -> list[dict[str, Any]]:
        return [{"role": message.role, "content": message.content} for message in self._messages]

    def to_public_history(self) -> list[dict[str, Any]]:
        return [
            {"role": message.role, "content": message.content, "thinking": message.thinking}
            for message in self._messages
        ]

    def clear(self) -> None:
        self._messages.clear()

    @property
    def message_count(self) -> int:
        return len(self._messages)

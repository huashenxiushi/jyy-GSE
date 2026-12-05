"""内存多轮对话历史管理。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class ToolUseBlock:
    tool_use_id: str
    tool_name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResultBlock:
    tool_use_id: str
    tool_name: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class ThinkingBlock:
    thinking: str
    signature: str = ""


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str = ""
    thinking: str | None = None
    thinking_blocks: tuple[ThinkingBlock, ...] = ()
    tool_uses: tuple[ToolUseBlock, ...] = ()
    tool_results: tuple[ToolResultBlock, ...] = ()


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

    def add_assistant_message(
        self,
        content: str,
        thinking: str | None = None,
        tool_uses: list[ToolUseBlock] | None = None,
        thinking_blocks: list[ThinkingBlock] | None = None,
    ) -> Message:
        message = Message(
            role="assistant",
            content=content,
            thinking=thinking,
            thinking_blocks=tuple(thinking_blocks or ()),
            tool_uses=tuple(tool_uses or ()),
        )
        self._messages.append(message)
        return message

    def add_tool_results_message(self, tool_results: list[ToolResultBlock]) -> Message:
        message = Message(role="user", tool_results=tuple(tool_results))
        self._messages.append(message)
        return message

    def pop_last_if_user(self) -> Message | None:
        """流式失败或取消且无有效正文时，回滚刚加入的普通 user 消息。"""
        if self._messages:
            last = self._messages[-1]
            if last.role == "user" and not last.tool_results:
                return self._messages.pop()
        return None

    def rollback_to(self, count: int) -> None:
        """将历史截断回指定条数，用于整轮回滚。"""
        del self._messages[max(0, count) :]

    def get_messages(self) -> list[Message]:
        return list(self._messages)

    def to_api_messages(
        self, protocol: Literal["openai", "anthropic"] = "openai"
    ) -> list[dict[str, Any]]:
        from assistant.core.serialization import build_messages

        return build_messages(self.get_messages(), protocol)

    def to_public_history(self) -> list[dict[str, Any]]:
        history: list[dict[str, Any]] = []
        for message in self._messages:
            record: dict[str, Any] = {
                "role": message.role,
                "content": message.content,
                "thinking": message.thinking,
            }
            if message.tool_uses:
                record["tool_uses"] = [
                    {
                        "tool_use_id": tool_use.tool_use_id,
                        "tool_name": tool_use.tool_name,
                        "arguments": tool_use.arguments,
                    }
                    for tool_use in message.tool_uses
                ]
            if message.tool_results:
                record["tool_results"] = [
                    {
                        "tool_use_id": result.tool_use_id,
                        "tool_name": result.tool_name,
                        "content": result.content,
                        "is_error": result.is_error,
                    }
                    for result in message.tool_results
                ]
            history.append(record)
        return history

    def clear(self) -> None:
        self._messages.clear()

    @property
    def message_count(self) -> int:
        return len(self._messages)

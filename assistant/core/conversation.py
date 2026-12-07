"""内存多轮对话历史管理。"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

CHARS_PER_TOKEN = 3.5
"""统一的字符/token 近似换算比率（零第三方 tokenizer 依赖）。"""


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


def estimate_tokens(messages: Sequence[Message]) -> int:
    """按统一字符比率近似估算一组消息的 token 数。"""
    total = 0
    for message in messages:
        total += len(message.content)
        if message.thinking:
            total += len(message.thinking)
        for block in message.thinking_blocks:
            total += len(block.thinking)
        for tool_use in message.tool_uses:
            total += len(tool_use.tool_name)
            total += len(json.dumps(tool_use.arguments, ensure_ascii=False))
        for tool_result in message.tool_results:
            total += len(tool_result.content)
    return int(total / CHARS_PER_TOKEN)


class ConversationManager:
    """维护 user / assistant 交替的对话历史。"""

    def __init__(self) -> None:
        self._messages: list[Message] = []
        self.baseline_tokens: int = 0
        self.anchor_count: int = 0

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
                removed = self._messages.pop()
                self._reset_anchor_if_stale()
                return removed
        return None

    def rollback_to(self, count: int) -> None:
        """将历史截断回指定条数，用于整轮回滚。"""
        del self._messages[max(0, count) :]
        self._reset_anchor_if_stale()

    def pop_last_turn(self) -> str | None:
        """整轮撤销最后一条普通用户消息及其后的工具调用与助手回复，返回该用户消息文本。"""
        for index in range(len(self._messages) - 1, -1, -1):
            message = self._messages[index]
            if message.role == "user" and not message.tool_results:
                del self._messages[index:]
                self._reset_anchor_if_stale()
                return message.content
        return None

    def get_messages(self) -> list[Message]:
        return list(self._messages)

    def record_usage_anchor(
        self,
        input_tokens: int,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_creation_tokens: int = 0,
        protocol: Literal["openai", "anthropic"] = "openai",
    ) -> None:
        """记录一次真实 API 用量，作为后续 token 估算的基准锚点。

        Anthropic 的 `input_tokens` 不含缓存部分，需要显式相加；
        OpenAI / DeepSeek 的 `prompt_tokens` 已包含 `cached_tokens`，
        再加一次 `cache_read_tokens` 会造成双重计数。
        """
        if protocol == "anthropic":
            prompt_tokens = (
                input_tokens + cache_read_tokens + cache_creation_tokens
            )
        else:
            prompt_tokens = input_tokens
        self.baseline_tokens = max(0, prompt_tokens + output_tokens)
        self.anchor_count = len(self._messages)

    def current_tokens(self) -> int:
        """锚点基准 + 锚点之后新增消息的字符估算；无锚点时整体估算。"""
        if (
            self.baseline_tokens <= 0
            or self.anchor_count > len(self._messages)
        ):
            return estimate_tokens(self._messages)
        return self.baseline_tokens + estimate_tokens(
            self._messages[self.anchor_count :]
        )

    def replace_history(self, new_messages: Sequence[Message]) -> None:
        """整体替换历史并清零用量锚点（压缩重建后必须重新锚定）。"""
        self._messages = list(new_messages)
        self.baseline_tokens = 0
        self.anchor_count = 0

    def _reset_anchor_if_stale(self) -> None:
        if len(self._messages) < self.anchor_count:
            self.baseline_tokens = 0
            self.anchor_count = 0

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
        self.baseline_tokens = 0
        self.anchor_count = 0

    @property
    def message_count(self) -> int:
        return len(self._messages)

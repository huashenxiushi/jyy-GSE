"""对话历史的协议序列化（OpenAI Chat Completions / Anthropic Messages）。"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Literal

from assistant.core.conversation import Message, ToolResultBlock


def ensure_tool_pairing(messages: list[Message]) -> list[Message]:
    """为悬空 tool_use 补齐合成错误结果，避免下次请求被 API 拒绝。"""
    repaired: list[Message] = []
    index = 0

    while index < len(messages):
        message = messages[index]
        repaired.append(message)

        if message.role != "assistant" or not message.tool_uses:
            index += 1
            continue

        next_message = messages[index + 1] if index + 1 < len(messages) else None
        existing_results: tuple[ToolResultBlock, ...] = ()
        if next_message is not None and next_message.role == "user":
            existing_results = next_message.tool_results

        covered_ids = {result.tool_use_id for result in existing_results}
        missing = [
            tool_use
            for tool_use in message.tool_uses
            if tool_use.tool_use_id not in covered_ids
        ]
        if not missing:
            index += 1
            continue

        synthetic_results = tuple(
            ToolResultBlock(
                tool_use_id=tool_use.tool_use_id,
                tool_name=tool_use.tool_name,
                content="[Tool call interrupted before completion]",
                is_error=True,
            )
            for tool_use in missing
        )

        if next_message is not None and next_message.role == "user":
            repaired.append(
                replace(
                    next_message,
                    tool_results=next_message.tool_results + synthetic_results,
                )
            )
            index += 2
        else:
            repaired.append(Message(role="user", tool_results=synthetic_results))
            index += 1

    return repaired


def _reasoning_text(message: Message) -> str:
    if message.thinking_blocks:
        return "".join(block.thinking for block in message.thinking_blocks)
    return message.thinking or ""


def build_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """序列化为 OpenAI Chat Completions 消息。"""
    result: list[dict[str, Any]] = []

    for message in messages:
        if message.role == "assistant":
            if message.tool_uses:
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": message.content or None,
                    "tool_calls": [
                        {
                            "id": tool_use.tool_use_id,
                            "type": "function",
                            "function": {
                                "name": tool_use.tool_name,
                                "arguments": json.dumps(
                                    tool_use.arguments, ensure_ascii=False
                                ),
                            },
                        }
                        for tool_use in message.tool_uses
                    ],
                }
                reasoning = _reasoning_text(message)
                if reasoning:
                    entry["reasoning_content"] = reasoning
                result.append(entry)
            else:
                result.append({"role": "assistant", "content": message.content})
            continue

        if message.tool_results:
            for tool_result in message.tool_results:
                result.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_result.tool_use_id,
                        "content": tool_result.content,
                    }
                )
            if message.content:
                result.append({"role": "user", "content": message.content})
        else:
            result.append({"role": "user", "content": message.content})

    return result


def build_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """序列化为 Anthropic Messages 消息。"""
    result: list[dict[str, Any]] = []

    for message in messages:
        if message.role == "assistant":
            if message.tool_uses or message.thinking_blocks:
                blocks: list[dict[str, Any]] = []
                for thinking_block in message.thinking_blocks:
                    if thinking_block.signature:
                        blocks.append(
                            {
                                "type": "thinking",
                                "thinking": thinking_block.thinking,
                                "signature": thinking_block.signature,
                            }
                        )
                if message.content:
                    blocks.append({"type": "text", "text": message.content})
                for tool_use in message.tool_uses:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tool_use.tool_use_id,
                            "name": tool_use.tool_name,
                            "input": tool_use.arguments,
                        }
                    )
                if not blocks:
                    blocks.append({"type": "text", "text": ""})
                result.append({"role": "assistant", "content": blocks})
            else:
                result.append({"role": "assistant", "content": message.content})
            continue

        if message.tool_results:
            blocks = [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_result.tool_use_id,
                    "content": tool_result.content,
                    "is_error": tool_result.is_error,
                }
                for tool_result in message.tool_results
            ]
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            result.append({"role": "user", "content": blocks})
        else:
            result.append({"role": "user", "content": message.content})

    return result


def build_messages(
    messages: list[Message],
    protocol: Literal["openai", "anthropic"] = "openai",
) -> list[dict[str, Any]]:
    """先补齐工具配对，再按协议分发序列化。"""
    paired = ensure_tool_pairing(messages)
    if protocol == "openai":
        return build_openai_messages(paired)
    if protocol == "anthropic":
        return build_anthropic_messages(paired)
    raise ValueError(f"Unsupported protocol: {protocol}")

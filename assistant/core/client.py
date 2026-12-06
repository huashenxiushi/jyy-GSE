"""多供应商异步流式 LLM 客户端。

解耦红线：整个项目中仅本文件允许 import openai / anthropic。
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator

import anthropic
import openai

from assistant.core.config import ConfigError, ProviderConfig
from assistant.core.events import (
    StreamEnd,
    StreamEvent,
    TextDelta,
    ThinkingComplete,
    ThinkingDelta,
    ToolCallComplete,
    ToolCallDelta,
    ToolCallStart,
)


class LLMClient(ABC):
    """统一的流式对话抽象。"""

    def __init__(self, provider: ProviderConfig) -> None:
        self.provider = provider

    @abstractmethod
    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """流式产出思考、正文、工具调用与结束事件。"""
        raise NotImplementedError

    async def aclose(self) -> None:
        """释放底层异步客户端连接，默认无需处理。"""
        return None


class OpenAIClient(LLMClient):
    """兼容 OpenAI Chat Completions 协议的供应商（含 DeepSeek）。"""

    def __init__(self, provider: ProviderConfig, client: Any | None = None) -> None:
        super().__init__(provider)
        self._client = client or openai.AsyncOpenAI(
            api_key=provider.api_key,
            base_url=provider.base_url,
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        request_messages: list[dict[str, Any]] = list(messages)
        if system_prompt:
            request_messages = [
                {"role": "system", "content": system_prompt},
                *request_messages,
            ]

        create_kwargs: dict[str, Any] = {
            "model": self.provider.model,
            "messages": request_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            create_kwargs["tools"] = tools

        stream = await self._client.chat.completions.create(**create_kwargs)

        input_tokens = 0
        output_tokens = 0
        cache_read_tokens = 0
        finish_reason = "stop"
        reasoning_accum = ""
        thinking_complete_emitted = False
        active_calls: dict[int, dict[str, Any]] = {}

        async for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                input_tokens = getattr(usage, "prompt_tokens", 0) or 0
                output_tokens = getattr(usage, "completion_tokens", 0) or 0
                details = getattr(usage, "prompt_tokens_details", None)
                cache_read_tokens = (
                    getattr(details, "cached_tokens", 0) or 0
                    if details is not None
                    else 0
                )

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue

            choice = choices[0]
            delta = choice.delta

            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning is None:
                model_extra = getattr(delta, "model_extra", None) or {}
                reasoning = model_extra.get("reasoning_content")
            if reasoning:
                reasoning_accum += reasoning
                yield ThinkingDelta(text=reasoning)

            content = getattr(delta, "content", None)
            if content:
                yield TextDelta(text=content)

            for tool_call_delta in getattr(delta, "tool_calls", None) or []:
                index = getattr(tool_call_delta, "index", 0)
                function = getattr(tool_call_delta, "function", None)
                call_id = getattr(tool_call_delta, "id", None)
                name = getattr(function, "name", None) if function is not None else None
                arguments = (
                    getattr(function, "arguments", None) if function is not None else None
                )

                call = active_calls.setdefault(
                    index,
                    {"id": "", "name": "", "args": "", "started": False},
                )
                if call_id:
                    call["id"] = call_id
                if name:
                    call["name"] = name
                if call["name"] and not call["started"]:
                    call["started"] = True
                    yield ToolCallStart(tool_id=call["id"], tool_name=call["name"])
                if arguments:
                    call["args"] += arguments
                    yield ToolCallDelta(tool_id=call["id"], text=arguments)

            if getattr(choice, "finish_reason", None):
                finish_reason = choice.finish_reason

            if choice.finish_reason and reasoning_accum and not thinking_complete_emitted:
                thinking_complete_emitted = True
                yield ThinkingComplete(thinking=reasoning_accum, signature="")

        if reasoning_accum and not thinking_complete_emitted:
            yield ThinkingComplete(thinking=reasoning_accum, signature="")

        for index in sorted(active_calls):
            call = active_calls[index]
            raw_arguments = call["args"]
            arguments: dict[str, Any] = {}
            parse_error: str | None = None
            if raw_arguments.strip():
                try:
                    parsed = json.loads(raw_arguments)
                except json.JSONDecodeError as exc:
                    parse_error = str(exc)
                else:
                    if isinstance(parsed, dict):
                        arguments = parsed
                    else:
                        parse_error = "arguments must be a JSON object"
            yield ToolCallComplete(
                tool_id=call["id"],
                tool_name=call["name"],
                arguments=arguments,
                raw_arguments=raw_arguments,
                parse_error=parse_error,
            )

        yield StreamEnd(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason=finish_reason,
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=0,
        )

    async def aclose(self) -> None:
        await self._client.close()


class AnthropicClient(LLMClient):
    """Anthropic Messages API 客户端，支持 extended thinking 与工具调用流。"""

    def __init__(self, provider: ProviderConfig, client: Any | None = None) -> None:
        super().__init__(provider)
        self._client = client or anthropic.AsyncAnthropic(
            api_key=provider.api_key,
            base_url=provider.base_url,
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        kwargs: dict[str, Any] = {
            "model": self.provider.model,
            "messages": messages,
            "max_tokens": 4096,
        }
        if system_prompt:
            kwargs["system"] = [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        if self.provider.thinking:
            kwargs["max_tokens"] = 8192
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": 4096}
        if tools:
            cached_tools = [dict(tool) for tool in tools]
            cached_tools[-1] = {
                **cached_tools[-1],
                "cache_control": {"type": "ephemeral"},
            }
            kwargs["tools"] = cached_tools

        thinking_accum = ""
        thinking_signature = ""
        json_accum = ""
        current_tool_id = ""
        current_tool_name = ""
        current_block_type: str | None = None

        async with self._client.messages.stream(**kwargs) as stream:
            async for event in stream:
                event_type = getattr(event, "type", None)

                if event_type == "content_block_start":
                    block = getattr(event, "content_block", None)
                    block_type = getattr(block, "type", None)
                    current_block_type = block_type
                    if block_type == "thinking":
                        thinking_accum = ""
                        thinking_signature = ""
                    elif block_type == "tool_use":
                        current_tool_id = getattr(block, "id", "") or ""
                        current_tool_name = getattr(block, "name", "") or ""
                        json_accum = ""
                        yield ToolCallStart(
                            tool_id=current_tool_id,
                            tool_name=current_tool_name,
                        )

                elif event_type == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    delta_type = getattr(delta, "type", None)
                    if delta_type == "thinking_delta":
                        text = getattr(delta, "thinking", "")
                        if text:
                            thinking_accum += text
                            yield ThinkingDelta(text=text)
                    elif delta_type == "signature_delta":
                        signature = getattr(delta, "signature", "")
                        if signature:
                            thinking_signature += signature
                    elif delta_type == "text_delta":
                        text = getattr(delta, "text", "")
                        if text:
                            yield TextDelta(text=text)
                    elif delta_type == "input_json_delta":
                        partial_json = getattr(delta, "partial_json", "")
                        if partial_json:
                            json_accum += partial_json
                            yield ToolCallDelta(
                                tool_id=current_tool_id,
                                text=partial_json,
                            )

                elif event_type == "content_block_stop":
                    if current_block_type == "thinking":
                        yield ThinkingComplete(
                            thinking=thinking_accum,
                            signature=thinking_signature,
                        )
                    elif current_block_type == "tool_use":
                        arguments: dict[str, Any] = {}
                        parse_error: str | None = None
                        if json_accum.strip():
                            try:
                                parsed = json.loads(json_accum)
                            except json.JSONDecodeError as exc:
                                parse_error = str(exc)
                            else:
                                if isinstance(parsed, dict):
                                    arguments = parsed
                                else:
                                    parse_error = "arguments must be a JSON object"
                        yield ToolCallComplete(
                            tool_id=current_tool_id,
                            tool_name=current_tool_name,
                            arguments=arguments,
                            raw_arguments=json_accum,
                            parse_error=parse_error,
                        )
                    current_block_type = None

            final = await stream.get_final_message()

        usage = getattr(final, "usage", None)
        yield StreamEnd(
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            finish_reason=getattr(final, "stop_reason", None) or "stop",
            cache_read_tokens=(
                getattr(usage, "cache_read_input_tokens", 0) or 0
                if usage is not None
                else 0
            ),
            cache_creation_tokens=(
                getattr(usage, "cache_creation_input_tokens", 0) or 0
                if usage is not None
                else 0
            ),
        )

    async def aclose(self) -> None:
        await self._client.close()


def create_client(provider: ProviderConfig) -> LLMClient:
    """按协议创建对应客户端。"""
    if provider.protocol == "openai":
        return OpenAIClient(provider)
    if provider.protocol == "anthropic":
        return AnthropicClient(provider)
    raise ConfigError(f"Unsupported protocol: {provider.protocol}")

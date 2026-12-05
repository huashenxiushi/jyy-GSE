"""多供应商异步流式 LLM 客户端。

解耦红线：整个项目中仅本文件允许 import openai / anthropic。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator

import anthropic
import openai

from assistant.core.config import ConfigError, ProviderConfig
from assistant.core.events import StreamEnd, StreamEvent, TextDelta, ThinkingDelta


class LLMClient(ABC):
    """统一的流式对话抽象。"""

    def __init__(self, provider: ProviderConfig) -> None:
        self.provider = provider

    @abstractmethod
    async def stream_chat(
        self, messages: list[dict[str, Any]], system_prompt: str = ""
    ) -> AsyncIterator[StreamEvent]:
        """流式产出思考增量、正文增量与结束事件。"""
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
        self, messages: list[dict[str, Any]], system_prompt: str = ""
    ) -> AsyncIterator[StreamEvent]:
        request_messages: list[dict[str, Any]] = list(messages)
        if system_prompt:
            request_messages = [
                {"role": "system", "content": system_prompt},
                *request_messages,
            ]

        stream = await self._client.chat.completions.create(
            model=self.provider.model,
            messages=request_messages,
            stream=True,
            stream_options={"include_usage": True},
        )

        input_tokens = 0
        output_tokens = 0
        finish_reason = "stop"

        async for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                input_tokens = getattr(usage, "prompt_tokens", 0) or 0
                output_tokens = getattr(usage, "completion_tokens", 0) or 0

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
                yield ThinkingDelta(text=reasoning)

            content = getattr(delta, "content", None)
            if content:
                yield TextDelta(text=content)

            if getattr(choice, "finish_reason", None):
                finish_reason = choice.finish_reason

        yield StreamEnd(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason=finish_reason,
        )

    async def aclose(self) -> None:
        await self._client.close()


class AnthropicClient(LLMClient):
    """Anthropic Messages API 客户端，支持 extended thinking 流。"""

    def __init__(self, provider: ProviderConfig, client: Any | None = None) -> None:
        super().__init__(provider)
        self._client = client or anthropic.AsyncAnthropic(
            api_key=provider.api_key,
            base_url=provider.base_url,
        )

    async def stream_chat(
        self, messages: list[dict[str, Any]], system_prompt: str = ""
    ) -> AsyncIterator[StreamEvent]:
        kwargs: dict[str, Any] = {
            "model": self.provider.model,
            "messages": messages,
            "max_tokens": 4096,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if self.provider.thinking:
            kwargs["max_tokens"] = 8192
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": 4096}

        async with self._client.messages.stream(**kwargs) as stream:
            async for event in stream:
                if event.type != "content_block_delta":
                    continue
                delta = event.delta
                if delta.type == "thinking_delta" and getattr(delta, "thinking", ""):
                    yield ThinkingDelta(text=delta.thinking)
                elif delta.type == "text_delta" and getattr(delta, "text", ""):
                    yield TextDelta(text=delta.text)

            final = await stream.get_final_message()

        usage = getattr(final, "usage", None)
        yield StreamEnd(
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            finish_reason=getattr(final, "stop_reason", None) or "stop",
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

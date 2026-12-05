"""LLM 客户端流式解析测试（全部使用 Fake，不发起真实网络请求）。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from assistant.core.client import AnthropicClient, LLMClient, OpenAIClient, create_client
from assistant.core.config import ConfigError, ProviderConfig
from assistant.core.events import StreamEnd, TextDelta, ThinkingDelta


def make_provider(protocol: str = "openai", thinking: bool = False) -> ProviderConfig:
    return ProviderConfig(
        name="test-provider",
        protocol=protocol,
        model="test-model",
        base_url="https://api.example.com",
        api_key="test-key",
        thinking=thinking,
    )


# ---------------------------------------------------------------------------
# OpenAI 兼容协议 Fake
# ---------------------------------------------------------------------------


class FakeAsyncStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self._index = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._index >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk


class FakeCompletions:
    def __init__(self, chunks):
        self._chunks = chunks
        self.last_kwargs = None

    async def create(self, **kwargs):
        self.last_kwargs = kwargs
        return FakeAsyncStream(self._chunks)


class FakeOpenAIClient:
    def __init__(self, chunks):
        self.chat = SimpleNamespace(completions=FakeCompletions(chunks))


def make_openai_chunk(content=None, reasoning=None, finish_reason=None, usage=None):
    delta = SimpleNamespace(content=content, reasoning_content=reasoning, model_extra={})
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


def make_usage_chunk(prompt_tokens: int, completion_tokens: int):
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return SimpleNamespace(choices=[], usage=usage)


# ---------------------------------------------------------------------------
# Anthropic 协议 Fake
# ---------------------------------------------------------------------------


class FakeAnthropicStream:
    def __init__(self, events, final_message):
        self._events = list(events)
        self._final_message = final_message
        self._index = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._index >= len(self._events):
            raise StopAsyncIteration
        event = self._events[self._index]
        self._index += 1
        return event

    async def get_final_message(self):
        return self._final_message


class FakeAnthropicMessages:
    def __init__(self, events, final_message):
        self._events = events
        self._final_message = final_message
        self.last_kwargs = None

    def stream(self, **kwargs):
        self.last_kwargs = kwargs
        return FakeAnthropicStream(self._events, self._final_message)


class FakeAnthropicClient:
    def __init__(self, events, final_message):
        self.messages = FakeAnthropicMessages(events, final_message)


def make_anthropic_event(delta_type: str, **kwargs):
    delta = SimpleNamespace(type=delta_type, **kwargs)
    return SimpleNamespace(type="content_block_delta", delta=delta)


def make_anthropic_final(input_tokens=7, output_tokens=9, stop_reason="end_turn"):
    return SimpleNamespace(
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason=stop_reason,
    )


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------


async def test_openai_client_streams_thinking_text_and_usage():
    chunks = [
        make_openai_chunk(reasoning="先想一想"),
        make_openai_chunk(content="你"),
        make_openai_chunk(content="好", finish_reason="stop"),
        make_usage_chunk(prompt_tokens=11, completion_tokens=22),
    ]
    fake_client = FakeOpenAIClient(chunks)
    client = OpenAIClient(make_provider(), client=fake_client)

    events = [
        event
        async for event in client.stream_chat(
            [{"role": "user", "content": "hi"}], system_prompt="你是助手"
        )
    ]

    assert events[0] == ThinkingDelta(text="先想一想")
    assert events[1] == TextDelta(text="你")
    assert events[2] == TextDelta(text="好")
    assert events[3] == StreamEnd(input_tokens=11, output_tokens=22, finish_reason="stop")

    kwargs = fake_client.chat.completions.last_kwargs
    assert kwargs["messages"][0] == {"role": "system", "content": "你是助手"}
    assert kwargs["messages"][1] == {"role": "user", "content": "hi"}
    assert kwargs["stream"] is True
    assert kwargs["stream_options"] == {"include_usage": True}


async def test_openai_client_reads_reasoning_from_model_extra():
    delta = SimpleNamespace(
        content=None,
        model_extra={"reasoning_content": "来自扩展字段"},
    )
    chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
        usage=None,
    )
    fake_client = FakeOpenAIClient([chunk])
    client = OpenAIClient(make_provider(), client=fake_client)

    events = [event async for event in client.stream_chat([{"role": "user", "content": "hi"}])]

    assert events[0] == ThinkingDelta(text="来自扩展字段")
    assert events[-1].finish_reason == "stop"


async def test_openai_client_omits_system_message_when_prompt_empty():
    fake_client = FakeOpenAIClient([make_openai_chunk(content="ok", finish_reason="stop")])
    client = OpenAIClient(make_provider(), client=fake_client)

    _ = [event async for event in client.stream_chat([{"role": "user", "content": "hi"}])]

    messages = fake_client.chat.completions.last_kwargs["messages"]
    assert messages == [{"role": "user", "content": "hi"}]


async def test_anthropic_client_streams_thinking_text_and_usage():
    events = [
        make_anthropic_event("thinking_delta", thinking="先分析一下"),
        make_anthropic_event("text_delta", text="你好"),
        make_anthropic_event("text_delta", text="呀"),
    ]
    fake_client = FakeAnthropicClient(events, make_anthropic_final())
    client = AnthropicClient(make_provider("anthropic"), client=fake_client)

    streamed = [
        event
        async for event in client.stream_chat(
            [{"role": "user", "content": "hi"}], system_prompt="你是助手"
        )
    ]

    assert streamed[0] == ThinkingDelta(text="先分析一下")
    assert streamed[1] == TextDelta(text="你好")
    assert streamed[2] == TextDelta(text="呀")
    assert streamed[3] == StreamEnd(input_tokens=7, output_tokens=9, finish_reason="end_turn")

    kwargs = fake_client.messages.last_kwargs
    assert kwargs["system"] == "你是助手"
    assert kwargs["messages"] == [{"role": "user", "content": "hi"}]
    assert kwargs["max_tokens"] == 4096
    assert "thinking" not in kwargs


async def test_anthropic_client_enables_extended_thinking():
    events = [make_anthropic_event("thinking_delta", thinking="思考中")]
    fake_client = FakeAnthropicClient(events, make_anthropic_final(stop_reason="max_tokens"))
    client = AnthropicClient(make_provider("anthropic", thinking=True), client=fake_client)

    streamed = [event async for event in client.stream_chat([{"role": "user", "content": "hi"}])]

    kwargs = fake_client.messages.last_kwargs
    assert kwargs["max_tokens"] == 8192
    assert kwargs["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    assert streamed[0] == ThinkingDelta(text="思考中")
    assert streamed[-1].finish_reason == "max_tokens"


def test_create_client_returns_matching_implementation():
    openai_client = create_client(make_provider("openai"))
    anthropic_client = create_client(make_provider("anthropic"))

    assert isinstance(openai_client, OpenAIClient)
    assert isinstance(anthropic_client, AnthropicClient)
    assert isinstance(openai_client, LLMClient)


def test_create_client_rejects_unknown_protocol():
    provider = make_provider("openai").model_copy(update={"protocol": "gemini"})
    with pytest.raises(ConfigError):
        create_client(provider)

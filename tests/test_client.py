"""LLM 客户端流式解析测试（全部使用 Fake，不发起真实网络请求）。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from assistant.core.client import AnthropicClient, LLMClient, OpenAIClient, create_client
from assistant.core.config import ConfigError, ProviderConfig
from assistant.core.events import (
    StreamEnd,
    TextDelta,
    ThinkingComplete,
    ThinkingDelta,
    ToolCallComplete,
    ToolCallDelta,
    ToolCallStart,
)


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


def make_usage_chunk(
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
):
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
    )
    return SimpleNamespace(choices=[], usage=usage)


def make_openai_tool_chunk(
    index, call_id=None, name=None, arguments=None, finish_reason=None
):
    function = SimpleNamespace(name=name, arguments=arguments)
    tool_call = SimpleNamespace(index=index, id=call_id, function=function)
    delta = SimpleNamespace(
        content=None,
        reasoning_content=None,
        model_extra={},
        tool_calls=[tool_call],
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=None)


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


def make_anthropic_block_start(block_type: str, **kwargs):
    block = SimpleNamespace(type=block_type, **kwargs)
    return SimpleNamespace(
        type="content_block_start", index=0, content_block=block
    )


def make_anthropic_block_stop(index: int = 0):
    return SimpleNamespace(type="content_block_stop", index=index)


def make_anthropic_final(
    input_tokens=7,
    output_tokens=9,
    stop_reason="end_turn",
    cache_read=0,
    cache_creation=0,
):
    return SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_creation,
        ),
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
    assert events[3] == ThinkingComplete(thinking="先想一想", signature="")
    assert events[4] == StreamEnd(input_tokens=11, output_tokens=22, finish_reason="stop")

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


async def test_openai_client_parses_interleaved_streaming_tool_calls():
    chunks = [
        make_openai_tool_chunk(0, "call_a", "read_file", '{"file'),
        make_openai_tool_chunk(1, "call_b", "glob", '{"pat'),
        make_openai_tool_chunk(0, arguments='_path": "a.txt"}'),
        make_openai_tool_chunk(1, arguments='tern": "*.py"}'),
        make_openai_chunk(finish_reason="tool_calls"),
        make_usage_chunk(prompt_tokens=13, completion_tokens=7),
    ]
    fake_client = FakeOpenAIClient(chunks)
    client = OpenAIClient(make_provider(), client=fake_client)
    tools = [{"type": "function", "function": {"name": "read_file"}}]

    events = [
        event
        async for event in client.stream_chat(
            [{"role": "user", "content": "hi"}], tools=tools
        )
    ]

    starts = [event for event in events if isinstance(event, ToolCallStart)]
    deltas = [event for event in events if isinstance(event, ToolCallDelta)]
    completes = [event for event in events if isinstance(event, ToolCallComplete)]

    assert starts == [
        ToolCallStart(tool_id="call_a", tool_name="read_file"),
        ToolCallStart(tool_id="call_b", tool_name="glob"),
    ]
    assert [delta.text for delta in deltas] == [
        '{"file',
        '{"pat',
        '_path": "a.txt"}',
        'tern": "*.py"}',
    ]
    assert completes == [
        ToolCallComplete(
            tool_id="call_a",
            tool_name="read_file",
            arguments={"file_path": "a.txt"},
            raw_arguments='{"file_path": "a.txt"}',
        ),
        ToolCallComplete(
            tool_id="call_b",
            tool_name="glob",
            arguments={"pattern": "*.py"},
            raw_arguments='{"pattern": "*.py"}',
        ),
    ]
    assert events[-1] == StreamEnd(
        input_tokens=13, output_tokens=7, finish_reason="tool_calls"
    )
    assert fake_client.chat.completions.last_kwargs["tools"] == tools


async def test_openai_client_tolerates_broken_tool_arguments_json():
    chunks = [
        make_openai_tool_chunk(0, "call_x", "read_file", "not-json"),
        make_openai_chunk(finish_reason="tool_calls"),
    ]
    fake_client = FakeOpenAIClient(chunks)
    client = OpenAIClient(make_provider(), client=fake_client)

    events = [event async for event in client.stream_chat([{"role": "user", "content": "hi"}])]

    completion = next(event for event in events if isinstance(event, ToolCallComplete))
    assert completion.arguments == {}
    assert completion.raw_arguments == "not-json"
    assert completion.parse_error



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
    assert kwargs["system"] == [
        {
            "type": "text",
            "text": "你是助手",
            "cache_control": {"type": "ephemeral"},
        }
    ]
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


async def test_anthropic_client_parses_thinking_signature_and_tool_use():
    events = [
        make_anthropic_block_start("thinking"),
        make_anthropic_event("thinking_delta", thinking="先分析"),
        make_anthropic_event("signature_delta", signature="sig-1"),
        make_anthropic_block_stop(),
        make_anthropic_block_start("text"),
        make_anthropic_event("text_delta", text="我来读"),
        make_anthropic_block_stop(),
        make_anthropic_block_start("tool_use", id="tool_1", name="read_file"),
        make_anthropic_event("input_json_delta", partial_json='{"file_path": '),
        make_anthropic_event("input_json_delta", partial_json='"a.txt"}'),
        make_anthropic_block_stop(),
    ]
    fake_client = FakeAnthropicClient(
        events, make_anthropic_final(stop_reason="tool_use")
    )
    client = AnthropicClient(make_provider("anthropic"), client=fake_client)
    tools = [{"name": "read_file", "description": "read", "input_schema": {}}]

    streamed = [
        event
        async for event in client.stream_chat(
            [{"role": "user", "content": "hi"}], tools=tools
        )
    ]

    assert streamed == [
        ThinkingDelta(text="先分析"),
        ThinkingComplete(thinking="先分析", signature="sig-1"),
        TextDelta(text="我来读"),
        ToolCallStart(tool_id="tool_1", tool_name="read_file"),
        ToolCallDelta(tool_id="tool_1", text='{"file_path": '),
        ToolCallDelta(tool_id="tool_1", text='"a.txt"}'),
        ToolCallComplete(
            tool_id="tool_1",
            tool_name="read_file",
            arguments={"file_path": "a.txt"},
            raw_arguments='{"file_path": "a.txt"}',
        ),
        StreamEnd(input_tokens=7, output_tokens=9, finish_reason="tool_use"),
    ]
    assert fake_client.messages.last_kwargs["tools"] == [
        {
            "name": "read_file",
            "description": "read",
            "input_schema": {},
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert tools == [{"name": "read_file", "description": "read", "input_schema": {}}]



async def test_openai_client_parses_cached_tokens():
    chunks = [
        make_openai_chunk(content="ok", finish_reason="stop"),
        make_usage_chunk(prompt_tokens=10, completion_tokens=2, cached_tokens=6),
    ]
    client = OpenAIClient(make_provider(), client=FakeOpenAIClient(chunks))

    events = [
        event
        async for event in client.stream_chat([{"role": "user", "content": "hi"}])
    ]

    end = events[-1]
    assert isinstance(end, StreamEnd)
    assert end.cache_read_tokens == 6
    assert end.cache_creation_tokens == 0


async def test_openai_client_tolerates_missing_usage_details():
    usage = SimpleNamespace(prompt_tokens=4, completion_tokens=1)
    chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content="ok"), finish_reason="stop")],
        usage=usage,
    )
    client = OpenAIClient(make_provider(), client=FakeOpenAIClient([chunk]))

    events = [
        event
        async for event in client.stream_chat([{"role": "user", "content": "hi"}])
    ]

    assert events[-1].cache_read_tokens == 0


async def test_anthropic_client_parses_cache_tokens():
    events = [make_anthropic_event("text_delta", text="hi")]
    fake_client = FakeAnthropicClient(
        events,
        make_anthropic_final(cache_read=5, cache_creation=3),
    )
    client = AnthropicClient(make_provider("anthropic"), client=fake_client)

    streamed = [
        event async for event in client.stream_chat([{"role": "user", "content": "hi"}])
    ]

    end = streamed[-1]
    assert isinstance(end, StreamEnd)
    assert end.cache_read_tokens == 5
    assert end.cache_creation_tokens == 3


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

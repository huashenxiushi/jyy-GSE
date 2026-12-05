"""FastAPI / WebSocket 后端测试（注入 Fake LLM，无需真实 API Key）。"""

from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncGenerator

import pytest
from fastapi.testclient import TestClient

from assistant.core.client import LLMClient
from assistant.core.config import AppConfig, ProviderConfig
from assistant.core.events import (
    StreamEnd,
    StreamEvent,
    TextDelta,
    ThinkingDelta,
    ToolCallComplete,
    ToolCallDelta,
    ToolCallStart,
)
from assistant.core.tools.registry import create_default_registry
from assistant.server.app import create_app


class FakeLLMClient(LLMClient):
    def __init__(
        self,
        provider,
        events=None,
        responses=None,
        delay=0.0,
        error=None,
        error_after=None,
    ):
        super().__init__(provider)
        self.events = list(events or [])
        self.responses = (
            [list(response) for response in responses] if responses is not None else None
        )
        self.delay = delay
        self.error = error
        self.error_after = error_after
        self.closed = False
        self.calls: list[list[dict]] = []
        self.tools_passed: list = []

    async def stream_chat(
        self,
        messages: list[dict],
        system_prompt: str = "",
        tools: list[dict] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        self.calls.append([dict(message) for message in messages])
        self.tools_passed.append(tools)

        if self.responses is not None:
            call_index = len(self.calls) - 1
            selected = self.responses[min(call_index, len(self.responses) - 1)]
        else:
            selected = self.events

        if self.error is not None and (self.error_after is None or self.error_after <= 0):
            raise self.error
        for index, event in enumerate(selected):
            if self.delay:
                await asyncio.sleep(self.delay)
            yield event
            if self.error is not None and index + 1 >= self.error_after:
                raise self.error
        if self.error is not None:
            raise self.error

    async def aclose(self) -> None:
        self.closed = True


def make_config() -> AppConfig:
    return AppConfig(
        providers=[
            ProviderConfig(
                name="fake-a",
                protocol="openai",
                model="model-a",
                base_url="https://a.example.com",
                api_key="key-a",
                thinking=False,
            ),
            ProviderConfig(
                name="fake-b",
                protocol="anthropic",
                model="model-b",
                base_url="https://b.example.com",
                api_key="key-b",
                thinking=True,
            ),
        ],
        default_provider="fake-a",
    )


@pytest.fixture
def build_client(tmp_path):
    def _build(
        events=None,
        responses=None,
        delay: float = 0.0,
        error: Exception | None = None,
        error_after: int | None = None,
    ):
        created: list[FakeLLMClient] = []

        def factory(provider: ProviderConfig) -> FakeLLMClient:
            client = FakeLLMClient(
                provider,
                events=events,
                responses=responses,
                delay=delay,
                error=error,
                error_after=error_after,
            )
            created.append(client)
            return client

        app = create_app(
            config=make_config(),
            client_factory=factory,
            tool_registry=create_default_registry(tmp_path),
        )
        return app, created

    return _build


def test_index_health_and_providers(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert "会成长的个人助手" in index.text

        assert client.get("/api/health").json() == {"status": "ok"}

        data = client.get("/api/providers").json()
        assert data["current"] == "fake-a"
        assert data["providers"] == [
            {"name": "fake-a", "protocol": "openai", "model": "model-a", "thinking": False},
            {"name": "fake-b", "protocol": "anthropic", "model": "model-b", "thinking": True},
        ]
        dumped = json.dumps(data, ensure_ascii=False)
        assert "key-a" not in dumped
        assert "key-b" not in dumped


def test_switch_provider(build_client):
    app, clients = build_client()
    with TestClient(app) as client:
        response = client.post("/api/provider", json={"name": "fake-b"})
        assert response.status_code == 200
        assert response.json() == {"current": "fake-b"}
        assert clients[0].closed is True
        assert len(clients) == 2
        assert client.get("/api/providers").json()["current"] == "fake-b"

        missing = client.post("/api/provider", json={"name": "ghost"})
        assert missing.status_code == 404


def test_ws_chat_streams_and_persists_history(build_client):
    events = [
        ThinkingDelta(text="先想一想"),
        TextDelta(text="你好"),
        TextDelta(text="呀"),
        StreamEnd(input_tokens=3, output_tokens=5),
    ]
    app, _ = build_client(events=events)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "hi"})
            assert websocket.receive_json() == {"type": "thinking_delta", "text": "先想一想"}
            assert websocket.receive_json() == {"type": "text_delta", "text": "你好"}
            assert websocket.receive_json() == {"type": "text_delta", "text": "呀"}
            done = websocket.receive_json()

        assert done == {
            "type": "done",
            "usage": {"input_tokens": 3, "output_tokens": 5},
            "cancelled": False,
        }
        history = client.get("/api/history").json()["messages"]
        assert history == [
            {"role": "user", "content": "hi", "thinking": None},
            {"role": "assistant", "content": "你好呀", "thinking": "先想一想"},
        ]


def test_clear_history(build_client):
    app, _ = build_client(events=[TextDelta(text="ok"), StreamEnd()])
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "hello"})
            while websocket.receive_json()["type"] != "done":
                pass
        time.sleep(0.1)

        response = client.post("/api/clear")
        assert response.status_code == 200
        assert response.json() == {"status": "cleared"}
        assert client.get("/api/history").json()["messages"] == []


def test_ws_cancel_interrupts_slow_stream(build_client):
    events = [TextDelta(text=str(index)) for index in range(20)]
    app, _ = build_client(events=events, delay=0.05)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "慢一点"})
            assert websocket.receive_json()["type"] == "text_delta"
            websocket.send_json({"type": "cancel"})

            while True:
                message = websocket.receive_json()
                if message["type"] == "done":
                    break

            assert message["cancelled"] is True
            assert message["usage"] == {"input_tokens": 0, "output_tokens": 0}


def test_ws_error_rolls_back_user_message(build_client):
    app, _ = build_client(error=RuntimeError("boom"))
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "会失败"})
            message = websocket.receive_json()

            assert message["type"] == "error"
            assert "boom" in message["message"]

        assert client.get("/api/history").json()["messages"] == []


def test_ws_error_keeps_partial_assistant_message(build_client):
    events = [TextDelta(text="已生成部分"), TextDelta(text="不会出现")]
    app, _ = build_client(events=events, error=RuntimeError("断流"), error_after=1)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "中途断流"})
            assert websocket.receive_json() == {"type": "text_delta", "text": "已生成部分"}
            message = websocket.receive_json()
            assert message["type"] == "error"
            assert "断流" in message["message"]

        history = client.get("/api/history").json()["messages"]
        assert history == [
            {"role": "user", "content": "中途断流", "thinking": None},
            {"role": "assistant", "content": "已生成部分", "thinking": None},
        ]


def test_ws_rejects_invalid_json_and_unknown_type(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_text("not-json")
            assert websocket.receive_json()["type"] == "error"

            websocket.send_json({"type": "unknown"})
            assert websocket.receive_json()["type"] == "error"

            websocket.send_json({"type": "ping"})
            assert websocket.receive_json() == {"type": "pong"}


def test_tools_endpoint_lists_six_builtin_tools(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        data = client.get("/api/tools").json()
        names = {tool["name"] for tool in data["tools"]}
        assert names == {"read_file", "write_file", "edit_file", "run_shell", "glob", "grep"}

        read_tool = next(tool for tool in data["tools"] if tool["name"] == "read_file")
        assert read_tool["category"] == "read"
        assert read_tool["is_read_only"] is True
        assert read_tool["description"]


def test_ws_single_step_tool_flow(build_client, tmp_path):
    (tmp_path / "note.txt").write_text("hello from file", encoding="utf-8")
    first_round = [
        ToolCallStart(tool_id="call_1", tool_name="read_file"),
        ToolCallDelta(tool_id="call_1", text='{"file_path": "note.txt"}'),
        ToolCallComplete(
            tool_id="call_1",
            tool_name="read_file",
            arguments={"file_path": "note.txt"},
            raw_arguments='{"file_path": "note.txt"}',
        ),
        StreamEnd(input_tokens=10, output_tokens=4, finish_reason="tool_calls"),
    ]
    second_round = [
        TextDelta(text="文件内容是 hello from file。"),
        StreamEnd(input_tokens=20, output_tokens=8),
    ]
    app, clients = build_client(responses=[first_round, second_round])

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "读一下 note.txt"})
            events = []
            while True:
                message = websocket.receive_json()
                events.append(message)
                if message["type"] in {"done", "error"}:
                    break

        assert [event["type"] for event in events] == [
            "tool_call_start",
            "tool_use",
            "tool_result",
            "text_delta",
            "done",
        ]
        assert events[0] == {
            "type": "tool_call_start",
            "tool_id": "call_1",
            "tool_name": "read_file",
        }
        assert events[1]["arguments"] == {"file_path": "note.txt"}
        assert events[2]["is_error"] is False
        assert "hello from file" in events[2]["output"]
        assert events[-1] == {
            "type": "done",
            "usage": {"input_tokens": 30, "output_tokens": 12},
            "cancelled": False,
        }

        history = client.get("/api/history").json()["messages"]
        assert history[0] == {"role": "user", "content": "读一下 note.txt", "thinking": None}
        assert history[1]["role"] == "assistant"
        assert history[1]["content"] == ""
        assert history[1]["tool_uses"] == [
            {
                "tool_use_id": "call_1",
                "tool_name": "read_file",
                "arguments": {"file_path": "note.txt"},
            }
        ]
        assert history[2]["role"] == "user"
        assert history[2]["tool_results"][0]["tool_use_id"] == "call_1"
        assert history[2]["tool_results"][0]["is_error"] is False
        assert "hello from file" in history[2]["tool_results"][0]["content"]
        assert history[3] == {
            "role": "assistant",
            "content": "文件内容是 hello from file。",
            "thinking": None,
        }

        fake = clients[0]
        assert fake.tools_passed[0] is not None
        assert len(fake.tools_passed[0]) == 6
        assert fake.tools_passed[1] is None
        second_round_messages = fake.calls[1]
        assert any(
            message.get("role") == "tool"
            and message.get("tool_call_id") == "call_1"
            for message in second_round_messages
        )


def test_ws_tool_failure_is_fed_back_to_model(build_client):
    first_round = [
        ToolCallStart(tool_id="call_1", tool_name="read_file"),
        ToolCallComplete(
            tool_id="call_1",
            tool_name="read_file",
            arguments={"file_path": "missing.txt"},
        ),
        StreamEnd(finish_reason="tool_calls"),
    ]
    second_round = [
        TextDelta(text="文件不存在，请确认路径。"),
        StreamEnd(),
    ]
    app, _ = build_client(responses=[first_round, second_round])

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "读不存在的文件"})
            events = []
            while True:
                message = websocket.receive_json()
                events.append(message)
                if message["type"] in {"done", "error"}:
                    break

        result_event = next(event for event in events if event["type"] == "tool_result")
        assert result_event["is_error"] is True
        assert "file not found" in result_event["output"]
        assert events[-1]["type"] == "done"

        history = client.get("/api/history").json()["messages"]
        tool_result = history[2]["tool_results"][0]
        assert tool_result["is_error"] is True
        assert "file not found" in tool_result["content"]
        assert history[3]["content"] == "文件不存在，请确认路径。"


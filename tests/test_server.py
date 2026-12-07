"""FastAPI / WebSocket 后端测试（注入 Fake LLM，无需真实 API Key）。"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import AsyncGenerator

import pytest
from fastapi.testclient import TestClient

from assistant.core.agents import TaskManager
from assistant.core.client import LLMClient
from assistant.core.config import AppConfig, ProviderConfig
from assistant.core.conversation import Message
from assistant.core.events import (
    StreamEnd,
    StreamEvent,
    TextDelta,
    ThinkingDelta,
    ToolCallComplete,
    ToolCallDelta,
    ToolCallStart,
)
from assistant.core.hooks import HookEngine, load_hooks
from assistant.core.mcp import (
    MCPCallResult,
    MCPManager,
    MCPServerConfig,
    MCPServerInfo,
    MCPToolDef,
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
        self.system_prompts: list[str] = []

    async def stream_chat(
        self,
        messages: list[dict],
        system_prompt: str = "",
        tools: list[dict] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        self.calls.append([dict(message) for message in messages])
        self.tools_passed.append(tools)
        self.system_prompts.append(system_prompt)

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


def make_config_with_context_window(context_window: int) -> AppConfig:
    return AppConfig(
        providers=[
            ProviderConfig(
                name="fake-a",
                protocol="openai",
                model="model-a",
                base_url="https://a.example.com",
                api_key="key-a",
                thinking=False,
                context_window=context_window,
            )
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
        config: AppConfig | None = None,
        **app_kwargs,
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
            config=config or make_config(),
            client_factory=factory,
            tool_registry=create_default_registry(tmp_path),
            sessions_dir=tmp_path / "sessions",
            user_data_dir=tmp_path / "user",
            knowledge_dir=tmp_path / "knowledge",
            **app_kwargs,
        )
        return app, created

    return _build


def done_payload(input_tokens: int, output_tokens: int, total_turns: int) -> dict:
    return {
        "type": "done",
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
        },
        "cancelled": False,
        "stop_reason": "completed",
        "total_turns": total_turns,
    }


def receive_until_done(websocket) -> list[dict]:
    events = []
    while True:
        message = websocket.receive_json()
        events.append(message)
        if message["type"] in {"done", "error"}:
            return events


def test_index_health_providers_and_state(build_client):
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

        state = client.get("/api/state").json()
        assert state["mode"] == "default"
        assert state["running"] is False
        assert state["messages"] == []
        assert state["active_events"] == []
        assert state["usage"] == {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
        }
        assert state["session_id"]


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
            turn_event = websocket.receive_json()
            assert {k: v for k, v in turn_event.items() if k != "speed"} == {
                "type": "turn_complete",
                "turn": 1,
                "usage": {
                    "input_tokens": 3,
                    "output_tokens": 5,
                    "cache_read_tokens": 0,
                    "cache_creation_tokens": 0,
                },
            }
            assert turn_event["speed"]["output_tokens"] == 5
            done = websocket.receive_json()

        assert {k: v for k, v in done.items() if k != "speed"} == done_payload(3, 5, 1)
        assert done["speed"]["output_tokens"] == 5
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
            receive_until_done(websocket)

        time.sleep(0.1)
        session_id = client.get("/api/state").json()["session_id"]
        response = client.post("/api/clear")
        assert response.status_code == 200
        assert response.json() == {"status": "cleared"}
        assert client.get("/api/history").json()["messages"] == []
        assert client.get("/api/state").json()["messages"] == []

        summaries = client.get("/api/sessions").json()["sessions"]
        current = next(item for item in summaries if item["session_id"] == session_id)
        assert current["message_count"] == 0
        assert current["title"] == "新会话"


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
            assert message["stop_reason"] == "cancelled"
            assert message["usage"] == {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
            }


def test_ws_error_rolls_back_user_message(build_client):
    app, _ = build_client(error=RuntimeError("boom"))
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "会失败"})
            message = websocket.receive_json()

            assert message["type"] == "error"
            assert "boom" in message["message"]

        assert client.get("/api/history").json()["messages"] == []
        assert client.get("/api/state").json()["messages"] == []
        summaries = client.get("/api/sessions").json()["sessions"]
        assert summaries[0]["message_count"] == 0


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


def test_tools_endpoint_lists_builtin_tools(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        data = client.get("/api/tools").json()
        names = {tool["name"] for tool in data["tools"]}
        assert names == {
            "read_file",
            "write_file",
            "edit_file",
            "run_shell",
            "glob",
            "grep",
            "load_skill",
            "save_memory",
            "search_knowledge",
            "reindex_knowledge",
            "tool_search",
            "agent",
        }

        read_tool = next(tool for tool in data["tools"] if tool["name"] == "read_file")
        assert read_tool["category"] == "read"
        assert read_tool["is_read_only"] is True
        assert read_tool["description"]
        assert read_tool["deferred"] is False
        assert read_tool["discovered"] is False


def test_ws_tool_flow_runs_react_until_final_answer(build_client, tmp_path):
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
            "turn_complete",
            "tool_use",
            "tool_result",
            "text_delta",
            "turn_complete",
            "done",
        ]
        assert events[0] == {
            "type": "tool_call_start",
            "tool_id": "call_1",
            "tool_name": "read_file",
        }
        assert {k: v for k, v in events[1].items() if k != "speed"} == {
            "type": "turn_complete",
            "turn": 1,
            "usage": {
                "input_tokens": 10,
                "output_tokens": 4,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
            },
        }
        assert events[1]["speed"]["output_tokens"] == 4
        assert events[2]["arguments"] == {"file_path": "note.txt"}
        assert events[3]["is_error"] is False
        assert "hello from file" in events[3]["output"]
        assert "elapsed" in events[3]
        assert events[4] == {"type": "text_delta", "text": "文件内容是 hello from file。"}
        assert {k: v for k, v in events[6].items() if k != "speed"} == done_payload(30, 12, 2)
        assert events[6]["speed"]["output_tokens"] == 12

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
        assert len(fake.tools_passed[0]) == 12
        assert fake.tools_passed[1] is not None
        assert len(fake.tools_passed[1]) == 12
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
            events = receive_until_done(websocket)

        result_event = next(event for event in events if event["type"] == "tool_result")
        assert result_event["is_error"] is True
        assert "file not found" in result_event["output"]
        assert events[-1]["type"] == "done"

        history = client.get("/api/history").json()["messages"]
        tool_result = history[2]["tool_results"][0]
        assert tool_result["is_error"] is True
        assert "file not found" in tool_result["content"]
        assert history[3]["content"] == "文件不存在，请确认路径。"


def test_ws_multi_turn_react_chain(build_client, tmp_path):
    (tmp_path / "alpha.py").write_text("print('hi')", encoding="utf-8")
    responses = [
        [
            ToolCallComplete("call_1", "glob", {"pattern": "**/*.py"}),
            StreamEnd(input_tokens=10, output_tokens=2, finish_reason="tool_calls"),
        ],
        [
            ToolCallComplete("call_2", "read_file", {"file_path": "alpha.py"}),
            StreamEnd(input_tokens=20, output_tokens=3, finish_reason="tool_calls"),
        ],
        [
            TextDelta(text="总结：有一个 Python 文件。"),
            StreamEnd(input_tokens=30, output_tokens=4),
        ],
    ]
    app, clients = build_client(responses=responses)

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "调研项目"})
            events = receive_until_done(websocket)

        types = [event["type"] for event in events]
        assert types.count("tool_use") == 2
        assert types.count("tool_result") == 2
        assert types.count("turn_complete") == 3
        assert {k: v for k, v in events[-1].items() if k != "speed"} == done_payload(60, 9, 3)
        assert events[-1]["speed"]["output_tokens"] == 9

        history = client.get("/api/history").json()["messages"]
        assert [message["role"] for message in history] == [
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        assert history[-1]["content"] == "总结：有一个 Python 文件。"

        fake = clients[0]
        assert len(fake.calls) == 3
        assert all(tools is not None and len(tools) == 12 for tools in fake.tools_passed)


def test_state_active_events_clear_after_committed_turn(build_client, tmp_path):
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "read_file",
                {"file_path": "note.txt"},
            ),
            StreamEnd(input_tokens=1, output_tokens=1, finish_reason="tool_calls"),
        ],
        [
            *[TextDelta(text=str(index)) for index in range(10)],
            StreamEnd(input_tokens=1, output_tokens=1),
        ],
    ]
    app, _ = build_client(responses=responses, delay=0.05)

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "两轮任务"})

        deadline = time.time() + 4
        state = None
        observed_round_two = False
        while time.time() < deadline:
            state = client.get("/api/state").json()
            active_types = {event["type"] for event in state["active_events"]}
            if "text_delta" in active_types and len(state["messages"]) >= 3:
                observed_round_two = True
                break
            if not state["running"] and len(state["messages"]) >= 4:
                break
            time.sleep(0.02)

        assert state is not None
        assert observed_round_two, "未能观测到第二轮进行中的状态"

        active_types = {event["type"] for event in state["active_events"]}
        assert "text_delta" in active_types
        assert "tool_call_start" not in active_types
        assert "tool_use" not in active_types
        assert "tool_result" not in active_types
        assert [message["role"] for message in state["messages"]] == [
            "user",
            "assistant",
            "user",
        ]

        while time.time() < deadline:
            state = client.get("/api/state").json()
            if not state["running"]:
                break
            time.sleep(0.02)

        assert state["messages"][-1]["content"] == "0123456789"


def test_ws_disconnect_does_not_cancel_background_task(build_client):
    events = [TextDelta(text=str(index % 10)) for index in range(20)]
    events.append(StreamEnd(input_tokens=20, output_tokens=20))
    app, _ = build_client(events=events, delay=0.05)

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "长任务"})
            first = websocket.receive_json()
            assert first["type"] == "text_delta"

        # 断线后后台任务仍在跑：状态接口应能读到 running 与已广播事件。
        state = client.get("/api/state").json()
        assert state["running"] is True
        assert any(event["type"] == "text_delta" for event in state["active_events"])

        deadline = time.time() + 4
        while time.time() < deadline:
            state = client.get("/api/state").json()
            if not state["running"] and len(state["messages"]) >= 2:
                break
            time.sleep(0.05)

        assert state is not None
        assert state["running"] is False
        assert [message["role"] for message in state["messages"]] == [
            "user",
            "assistant",
        ]
        assert state["messages"][1]["content"] == "".join(
            str(index % 10) for index in range(20)
        )


def test_mode_switch_plan_limits_tools(build_client):
    app, clients = build_client(
        responses=[[TextDelta(text="只读回答"), StreamEnd()]]
    )
    with TestClient(app) as client:
        assert client.post("/api/mode", json={"mode": "plan"}).json() == {"mode": "plan"}
        assert client.get("/api/state").json()["mode"] == "plan"

        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "看看代码"})
            receive_until_done(websocket)

        names = {
            schema["function"]["name"] for schema in clients[0].tools_passed[0]
        }
        assert names == {
            "read_file",
            "glob",
            "grep",
            "load_skill",
            "search_knowledge",
            "reindex_knowledge",
            "tool_search",
            "agent",
        }

        assert client.post("/api/mode", json={"mode": "default"}).json() == {
            "mode": "default"
        }
        assert client.post("/api/mode", json={"mode": "invalid"}).status_code == 422


def test_sessions_create_load_and_list(build_client):
    app, _ = build_client(
        responses=[[TextDelta(text="答复一"), StreamEnd(input_tokens=1, output_tokens=1)]]
    )
    with TestClient(app) as client:
        first_session = client.get("/api/state").json()["session_id"]

        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "第一问"})
            receive_until_done(websocket)

        sessions = client.get("/api/sessions").json()
        assert sessions["current"] == first_session
        first_summary = next(
            item for item in sessions["sessions"] if item["session_id"] == first_session
        )
        assert first_summary["title"] == "第一问"
        assert first_summary["message_count"] == 2

        second_session = client.post("/api/sessions").json()["session_id"]
        assert second_session != first_session
        assert client.get("/api/state").json()["messages"] == []

        loaded = client.post(f"/api/sessions/{first_session}/load").json()
        assert loaded["session_id"] == first_session
        assert [message["role"] for message in loaded["messages"]] == [
            "user",
            "assistant",
        ]
        assert loaded["messages"][1]["content"] == "答复一"
        assert client.get("/api/state").json()["session_id"] == first_session

        missing = client.post("/api/sessions/not-exist/load")
        assert missing.status_code == 404


def test_multiple_websocket_clients_receive_broadcast(build_client):
    app, _ = build_client(events=[TextDelta(text="广播"), StreamEnd()])
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as first:
            with client.websocket_connect("/ws") as second:
                first.send_json({"type": "chat", "content": "hi"})
                first_events = receive_until_done(first)
                second_events = receive_until_done(second)

        assert [event["type"] for event in first_events] == [
            event["type"] for event in second_events
        ]
        assert first_events[0] == {"type": "text_delta", "text": "广播"}
        assert second_events[0] == {"type": "text_delta", "text": "广播"}


def make_write_responses(file_path: str = "hello.txt", content: str = "hello"):
    return [
        [
            ToolCallComplete(
                "call_1",
                "write_file",
                {"file_path": file_path, "content": content},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="已写入"), StreamEnd()],
    ]


def receive_until_type(websocket, target: str) -> list[dict]:
    events = []
    while True:
        message = websocket.receive_json()
        events.append(message)
        if message["type"] == target:
            return events


def test_approval_request_is_visible_in_state_and_rest_approve(
    build_client, tmp_path
):
    app, _ = build_client(responses=make_write_responses())

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "创建 hello.txt"})
            events = receive_until_type(websocket, "approval_request")
            approval = events[-1]

            assert approval["tool_name"] == "write_file"
            assert approval["arguments"]["file_path"] == "hello.txt"
            assert approval["allow_persist"] is True
            assert approval["description"]
            assert approval["reason"]

            state = client.get("/api/state").json()
            assert state["running"] is True
            assert len(state["pending_approvals"]) == 1
            assert (
                state["pending_approvals"][0]["request_id"]
                == approval["request_id"]
            )

            response = client.post(
                f"/api/approvals/{approval['request_id']}",
                json={"action": "allow_once"},
            )
            assert response.status_code == 200
            assert response.json()["action"] == "allow_once"

            events.extend(receive_until_type(websocket, "done"))

        types = [event["type"] for event in events]
        assert "approval_resolved" in types
        assert "tool_result" in types
        assert types[-1] == "done"
        assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "hello"
        assert client.get("/api/state").json()["pending_approvals"] == []


def test_rest_approval_can_edit_arguments(build_client, tmp_path):
    app, _ = build_client(responses=make_write_responses())

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "写草稿"})
            events = receive_until_type(websocket, "approval_request")
            approval = events[-1]

            response = client.post(
                f"/api/approvals/{approval['request_id']}",
                json={
                    "action": "allow_once",
                    "updated_arguments": {
                        "file_path": "edited.txt",
                        "content": "edited content",
                    },
                    "feedback": "改好了",
                },
            )
            assert response.status_code == 200
            events.extend(receive_until_type(websocket, "done"))

        assert (tmp_path / "edited.txt").read_text(encoding="utf-8") == (
            "edited content"
        )
        tool_result = next(
            event for event in events if event["type"] == "tool_result"
        )
        assert tool_result["is_error"] is False
        assert "User note" in tool_result["output"]


def test_deny_approval_feeds_feedback_back_to_model(build_client, tmp_path):
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "write_file",
                {"file_path": "protected.txt", "content": "bad"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="好的，我改用只读方案"), StreamEnd()],
    ]
    app, _ = build_client(responses=responses)

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "改文件"})
            events = receive_until_type(websocket, "approval_request")
            approval = events[-1]

            websocket.send_json(
                {
                    "type": "approval_response",
                    "request_id": approval["request_id"],
                    "action": "deny",
                    "feedback": "不要修改这个文件",
                }
            )
            events.extend(receive_until_type(websocket, "done"))

        tool_result = next(
            event for event in events if event["type"] == "tool_result"
        )
        assert tool_result["is_error"] is True
        assert "User denied" in tool_result["output"]
        assert "不要修改这个文件" in tool_result["output"]
        assert not (tmp_path / "protected.txt").exists()

        history = client.get("/api/history").json()["messages"]
        assert history[-1]["content"] == "好的，我改用只读方案"


def test_pending_approval_survives_disconnect_and_can_be_resolved_after(
    build_client, tmp_path
):
    app, _ = build_client(responses=make_write_responses())

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "创建文件"})
            events = receive_until_type(websocket, "approval_request")
            approval = events[-1]

        # 模拟手机锁屏断线后重连：待审批项仍应在 state 中。
        state = client.get("/api/state").json()
        assert state["running"] is True
        assert state["pending_approvals"][0]["request_id"] == approval["request_id"]

        response = client.post(
            f"/api/approvals/{approval['request_id']}",
            json={"action": "allow_once"},
        )
        assert response.status_code == 200

        deadline = time.time() + 4
        while time.time() < deadline:
            state = client.get("/api/state").json()
            if not state["running"] and len(state["messages"]) >= 4:
                break
            time.sleep(0.02)

        assert state["running"] is False
        assert state["pending_approvals"] == []
        assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "hello"
        assert state["messages"][-1]["content"] == "已写入"


def test_approval_endpoint_rejects_unknown_and_duplicate(build_client):
    app, _ = build_client(responses=make_write_responses())

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "创建文件"})
            events = receive_until_type(websocket, "approval_request")
            request_id = events[-1]["request_id"]

            missing = client.post(
                "/api/approvals/not-exist", json={"action": "allow_once"}
            )
            assert missing.status_code == 404

            first = client.post(
                f"/api/approvals/{request_id}", json={"action": "allow_once"}
            )
            assert first.status_code == 200
            duplicate = client.post(
                f"/api/approvals/{request_id}", json={"action": "allow_once"}
            )
            assert duplicate.status_code == 409

            receive_until_type(websocket, "done")


def test_new_session_clears_session_allows(build_client):
    app, _ = build_client(responses=make_write_responses())

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "创建文件"})
            events = receive_until_type(websocket, "approval_request")
            request_id = events[-1]["request_id"]

            response = client.post(
                f"/api/approvals/{request_id}",
                json={"action": "allow_session"},
            )
            assert response.status_code == 200
            receive_until_type(websocket, "done")

        rules = client.get("/api/permissions/rules").json()
        assert rules["session_allows"] == [
            {"tool_name": "write_file", "pattern": "hello.txt"}
        ]

        assert client.post("/api/sessions").status_code == 200
        rules = client.get("/api/permissions/rules").json()
        assert rules["session_allows"] == []


def test_permissions_rules_endpoint_and_four_modes(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        data = client.get("/api/permissions/rules").json()
        assert data["rules"] == []
        assert data["session_allows"] == []

        for mode in [
            "plan",
            "default",
            "accept_edits",
            "bypass",
        ]:
            response = client.post("/api/mode", json={"mode": mode})
            assert response.status_code == 200
            assert response.json() == {"mode": mode}
            assert client.get("/api/state").json()["mode"] == mode

        assert client.post("/api/mode", json={"mode": "strict"}).status_code == 422
        assert client.post("/api/mode", json={"mode": "invalid"}).status_code == 422


def test_memory_and_skills_endpoints_are_isolated(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        memory = client.get("/api/memory").json()
        assert memory["entries"] == []
        assert "尚无持久化记忆" in memory["prompt_preview"]

        skills = client.get("/api/skills").json()
        names = {skill["name"] for skill in skills["skills"]}
        assert "summarize-learnings" in names
        assert all(skill["source"] == "builtin" for skill in skills["skills"])
        assert skills["active"] == []


def test_load_skill_end_to_end_and_session_clear(build_client, tmp_path):
    skill_dir = tmp_path / "user" / "skills"
    skill_dir.mkdir(parents=True)
    (skill_dir / "demo-skill.md").write_text(
        "---\n"
        "name: demo-skill\n"
        "description: 演示技能\n"
        "---\n\n"
        "SOP_CONTENT: 执行 $ARGUMENTS\n",
        encoding="utf-8",
    )
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "load_skill",
                {"name": "demo-skill", "arguments": "测试任务"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="技能已加载"), StreamEnd()],
    ]
    app, _ = build_client(responses=responses)

    with TestClient(app) as client:
        skills = client.get("/api/skills").json()
        assert any(skill["name"] == "demo-skill" for skill in skills["skills"])

        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "加载技能"})
            events = receive_until_done(websocket)

        tool_result = next(
            event for event in events if event["type"] == "tool_result"
        )
        assert "SOP_CONTENT: 执行 测试任务" in tool_result["output"]
        assert client.get("/api/skills").json()["active"] == ["demo-skill"]

        assert client.post("/api/sessions").status_code == 200
        assert client.get("/api/skills").json()["active"] == []


def test_save_memory_end_to_end_and_memory_endpoint(build_client, tmp_path):
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "save_memory",
                {
                    "name": "my-pref",
                    "memory_type": "user",
                    "description": "用户偏好简洁",
                    "content": "回复保持简洁。",
                },
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="已记住"), StreamEnd()],
    ]
    app, _ = build_client(responses=responses)

    with TestClient(app) as client:
        assert client.post("/api/mode", json={"mode": "bypass"}).status_code == 200
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "记住我的偏好"})
            events = receive_until_done(websocket)

        tool_result = next(
            event for event in events if event["type"] == "tool_result"
        )
        assert tool_result["is_error"] is False
        assert (tmp_path / "user" / "memory" / "my-pref.md").is_file()

        memory = client.get("/api/memory").json()
        assert [entry["name"] for entry in memory["entries"]] == ["my-pref"]
        assert memory["entries"][0]["scope"] == "user"
        assert "my-pref" in memory["prompt_preview"]


def test_knowledge_rest_endpoints_list_search_doc_and_reindex(build_client, tmp_path):
    kb_dir = tmp_path / "knowledge"
    (kb_dir / "nju").mkdir(parents=True)
    (kb_dir / "nju" / "reimburse.md").write_text(
        "---\n"
        "title: 差旅报销指南\n"
        "tags: [nju, 财务]\n"
        "---\n\n"
        "# 报销流程\n"
        "出差结束后 30 天内提交发票。\n",
        encoding="utf-8",
    )

    app, _ = build_client()
    with TestClient(app) as client:
        listed = client.get("/api/knowledge").json()
        assert listed["total_docs"] == 1
        assert listed["total_chunks"] == 1
        assert listed["index_exists"] is True
        assert listed["documents"][0]["rel_path"] == "nju/reimburse.md"
        assert (kb_dir / "index.md").is_file()

        searched = client.get(
            "/api/knowledge/search",
            params={"q": "发票", "tag": "财务", "prefix": "nju/"},
        ).json()
        assert len(searched["hits"]) == 1
        hit = searched["hits"][0]
        assert hit["citation"] == "knowledge/nju/reimburse.md:6-7"

        doc = client.get(
            "/api/knowledge/doc",
            params={"path": "nju/reimburse.md", "start_line": 6, "end_line": 7},
        ).json()
        assert [item["line"] for item in doc["lines"]] == [6, 7]
        assert "发票" in doc["lines"][1]["text"]

        assert (
            client.get("/api/knowledge/doc", params={"path": "../config.yaml"}).status_code
            == 400
        )
        assert (
            client.get("/api/knowledge/doc", params={"path": "missing.md"}).status_code
            == 404
        )

        reindexed = client.post(
            "/api/knowledge/reindex",
            json={"force": True},
        ).json()
        assert reindexed["stats"]["total_docs"] == 1
        assert reindexed["stats"]["indexed_docs"] == 1


def test_search_knowledge_end_to_end_via_websocket(build_client, tmp_path):
    kb_dir = tmp_path / "knowledge"
    kb_dir.mkdir(parents=True)
    (kb_dir / "faq.md").write_text(
        "# 常用问题\n\n助研津贴需每月 10 号前找导师确认。\n",
        encoding="utf-8",
    )
    responses = [
        [
            ToolCallComplete(
                "call_kb_1",
                "search_knowledge",
                {"query": "助研津贴"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [
            TextDelta(text="助研津贴需每月 10 号前找导师确认 [来源: knowledge/faq.md:1-3]。"),
            StreamEnd(),
        ],
    ]
    app, _ = build_client(responses=responses)

    with TestClient(app) as client:
        assert client.post("/api/mode", json={"mode": "plan"}).status_code == 200
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "助研津贴什么时候确认？"})
            events = receive_until_done(websocket)

        tool_result = next(
            event for event in events if event["type"] == "tool_result"
        )
        assert tool_result["is_error"] is False
        assert "[来源: knowledge/faq.md:1-3]" in tool_result["output"]
        assert "每月 10 号前" in tool_result["output"]


def test_switch_provider_keeps_knowledge_service_alive(build_client, tmp_path):
    kb_dir = tmp_path / "knowledge"
    kb_dir.mkdir(parents=True)
    (kb_dir / "guide.md").write_text(
        "# 切换模型回归\n\n切换 Provider 后知识库连接仍可用。\n",
        encoding="utf-8",
    )

    app, _ = build_client()
    with TestClient(app) as client:
        assert client.post("/api/provider", json={"name": "fake-b"}).status_code == 200

        listed = client.get("/api/knowledge")
        assert listed.status_code == 200
        assert listed.json()["total_docs"] == 1

        searched = client.get("/api/knowledge/search", params={"q": "知识库连接"})
        assert searched.status_code == 200
        assert len(searched.json()["hits"]) == 1


def test_state_includes_context_usage(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        state = client.get("/api/state").json()
        assert state["context_tokens"] == 0
        assert state["context_window"] == 128_000


def test_compact_skipped_for_short_conversation(build_client):
    app, clients = build_client()
    with TestClient(app) as client:
        response = client.post("/api/compact", json={})
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "skipped"
        assert "较短" in data["message"]
        assert clients[0].calls == []


def test_compact_returns_conflict_while_generating(build_client):
    events = [TextDelta(text=str(index)) for index in range(10)]
    app, _ = build_client(events=events, delay=0.05)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "慢任务"})
            assert websocket.receive_json()["type"] == "text_delta"
            assert client.post("/api/compact", json={}).status_code == 409
            websocket.send_json({"type": "cancel"})
            receive_until_done(websocket)


def test_manual_compact_persists_boundary_and_restores(build_client):
    summary = "手动压缩摘要：关键文件 /project/src/auth.py"
    responses = [
        [
            TextDelta(
                text=f"<analysis>草稿</analysis><summary>{summary}</summary>"
            )
        ]
    ]
    app, _ = build_client(responses=responses)

    with TestClient(app) as client:
        session_id = client.get("/api/state").json()["session_id"]
        conversation = app.state.conversation
        session = app.state.current_session
        for index in range(4):
            user = conversation.add_user_message(f"问题 {index} " + "u" * 3_000)
            session.append_message(user)
            assistant = conversation.add_assistant_message(
                f"回答 {index} " + "a" * 3_000
            )
            session.append_message(assistant)

        response = client.post("/api/compact", json={})
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "compacted"
        assert data["before_tokens"] > data["after_tokens"] > 0
        assert data["messages"][0]["role"] == "user"
        assert summary in data["messages"][0]["content"]

        raw = session.path.read_text(encoding="utf-8")
        assert '"compact_boundary"' in raw

        loaded = client.post(f"/api/sessions/{session_id}/load").json()
        assert [message["role"] for message in loaded["messages"]] == [
            message["role"] for message in data["messages"]
        ]
        assert loaded["messages"][0]["content"] == data["messages"][0]["content"]
        state = client.get("/api/state").json()
        assert state["context_tokens"] > 0
        assert state["context_window"] == 128_000


def test_ws_auto_compact_broadcasts_event(build_client):
    responses = [
        [TextDelta(text="<summary>自动压缩摘要</summary>")],
        [TextDelta(text="回答完成"), StreamEnd(input_tokens=1, output_tokens=1)],
    ]
    app, clients = build_client(
        responses=responses,
        config=make_config_with_context_window(8_000),
    )

    with TestClient(app) as client:
        conversation = app.state.conversation
        for index in range(5):
            conversation.add_user_message(f"U{index} " + "x" * 3_000)
            conversation.add_assistant_message(f"A{index} " + "y" * 3_000)

        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "继续"})
            events = receive_until_done(websocket)

        types = [event["type"] for event in events]
        assert "compact" in types
        assert types.index("compact") < types.index("text_delta")
        compact_event = events[types.index("compact")]
        assert compact_event["before_tokens"] > compact_event["after_tokens"]
        assert "已压缩上下文" in compact_event["message"]

        fake = clients[0]
        assert fake.tools_passed[0] is None
        assert len(fake.calls[0]) == 1
        assert fake.calls[0][0]["role"] == "user"
        assert fake.system_prompts[0] != ""

        raw = app.state.current_session.path.read_text(encoding="utf-8")
        assert '"compact_boundary"' in raw


def test_rollback_after_compaction_preserves_audit_log(build_client):
    app, _ = build_client(error=RuntimeError("boom"))

    with TestClient(app) as client:
        session = app.state.current_session
        session.append_message(Message(role="user", content="最早的问题"))
        session.append_message(Message(role="assistant", content="最早的回答"))
        session.append_compact_boundary(
            "压缩摘要",
            [Message(role="assistant", content="保留的答复")],
            summary_content="压缩后的摘要正文",
        )
        app.state.session_manager.load_into_conversation(
            session.session_id,
            app.state.conversation,
        )

        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "会失败的新问题"})
            message = websocket.receive_json()
            assert message["type"] == "error"

        deadline = time.time() + 4
        raw = session.path.read_text(encoding="utf-8")
        while time.time() < deadline and "会失败的新问题" in raw:
            time.sleep(0.02)
            raw = session.path.read_text(encoding="utf-8")

        assert "最早的问题" in raw
        assert "最早的回答" in raw
        assert '"compact_boundary"' in raw
        assert "会失败的新问题" not in raw

        loaded = session.load_messages()
        assert loaded[0].content == "压缩后的摘要正文"
        assert loaded[1].content == "保留的答复"


# ---------------------------------------------------------------------------
# Step 9B：斜杠命令、Hook 通知与配置热重载
# ---------------------------------------------------------------------------


def test_commands_endpoint_lists_builtin_and_skill_commands(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        data = client.get("/api/commands").json()
        names = {command["name"] for command in data["commands"]}
        assert {
            "help",
            "plan",
            "status",
            "compact",
            "skills",
            "hooks",
            "summarize-learnings",
            "commit",
            "review",
            "test",
        } <= names
        assert all(command["type"] for command in data["commands"])

        filtered = client.get("/api/commands", params={"prefix": "/he"}).json()
        assert filtered["commands"][0]["name"] == "help"


def test_command_endpoint_runs_local_ui_and_query_commands(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        status = client.post(
            "/api/command",
            json={"input": "/status"},
        ).json()
        assert status["handled"] is True
        assert status["command_name"] == "status"
        assert status["is_error"] is False
        assert any("当前状态" in text for text in status["system_messages"])

        plan = client.post("/api/command", json={"input": "/plan"}).json()
        assert plan["state_changed"] is True
        assert client.get("/api/state").json()["mode"] == "plan"

        do = client.post("/api/command", json={"input": "/do"}).json()
        assert do["state_changed"] is True
        assert client.get("/api/state").json()["mode"] == "default"

        compacted = client.post(
            "/api/command",
            json={"input": "/compact"},
        ).json()
        assert compacted["state_changed"] is True
        assert any("较短" in text for text in compacted["system_messages"])

        skills = client.post("/api/command", json={"input": "/skills"}).json()
        assert any("summarize-learnings" in text for text in skills["system_messages"])

        hooks = client.post("/api/command", json={"input": "/hooks"}).json()
        assert hooks["handled"] is True

        cleared = client.post("/api/command", json={"input": "/clear"}).json()
        assert cleared["state_changed"] is True


def test_command_review_fork_does_not_pollute_main_history(build_client):
    app, _ = build_client(
        responses=[[TextDelta(text="审查报告：未发现高危问题"), StreamEnd()]]
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/command",
            json={"input": "/review 检查核心代码"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["command_name"] == "review"
        assert data["fork_result"] == "审查报告：未发现高危问题"
        assert data["fork_result"] in data["system_messages"]
        assert any(
            "审查报告" in text for text in data["system_messages"]
        )
        assert client.get("/api/history").json()["messages"] == []
        assert client.get("/api/state").json()["running"] is False


def test_skills_reload_command_updates_endpoint(build_client, tmp_path):
    skill_dir = tmp_path / "user" / "skills"
    skill_dir.mkdir(parents=True)
    (skill_dir / "fresh-skill.md").write_text(
        "---\n"
        "name: fresh-skill\n"
        "description: 动态新增技能\n"
        "---\n\n执行任务\n",
        encoding="utf-8",
    )
    app, _ = build_client()

    with TestClient(app) as client:
        reloaded = client.post(
            "/api/command",
            json={"input": "/skills reload"},
        ).json()
        assert reloaded["state_changed"] is True
        assert any("已重载" in text for text in reloaded["system_messages"])

        names = {
            skill["name"] for skill in client.get("/api/skills").json()["skills"]
        }
        assert "fresh-skill" in names
        command_names = {
            command["name"]
            for command in client.get("/api/commands").json()["commands"]
        }
        assert "fresh-skill" in command_names


def test_hooks_reload_command_keeps_old_config_on_error(build_client, tmp_path):
    local_hooks = tmp_path / ".assistant" / "hooks.local.yaml"
    local_hooks.parent.mkdir(parents=True)
    local_hooks.write_text(
        "hooks:\n"
        "  - id: local-note\n"
        "    event: turn_start\n"
        "    action: {type: prompt, message: LOCAL}\n",
        encoding="utf-8",
    )
    app, _ = build_client()

    with TestClient(app) as client:
        reloaded = client.post(
            "/api/command",
            json={"input": "/hooks reload"},
        ).json()
        assert reloaded["is_error"] is False
        hooks = client.get("/api/hooks").json()
        assert [hook["id"] for hook in hooks["hooks"]] == ["local-note"]
        assert hooks["load_error"] is None

        local_hooks.write_text(
            "hooks:\n"
            "  - id: bad\n"
            "    event: turn_start\n"
            "    reject: true\n"
            "    action: {type: prompt, message: BAD}\n",
            encoding="utf-8",
        )
        failed = client.post(
            "/api/command",
            json={"input": "/hooks reload"},
        ).json()
        assert failed["is_error"] is True
        assert any("已保留旧配置" in text for text in failed["system_messages"])

        hooks = client.get("/api/hooks").json()
        assert [hook["id"] for hook in hooks["hooks"]] == ["local-note"]


def test_hooks_endpoint_load_error_does_not_block_startup(build_client, tmp_path):
    bad_hooks = tmp_path / "hooks" / "hooks.yaml"
    bad_hooks.parent.mkdir(parents=True)
    bad_hooks.write_text(
        "hooks:\n"
        "  - id: bad\n"
        "    event: turn_start\n"
        "    reject: true\n"
        "    action: {type: prompt, message: BAD}\n",
        encoding="utf-8",
    )
    app, _ = build_client(hooks_dir=bad_hooks.parent)

    with TestClient(app) as client:
        data = client.get("/api/hooks").json()
        assert data["hooks"] == []
        assert data["load_error"]


def test_state_changing_command_returns_409_while_generating(build_client):
    events = [TextDelta(text=str(index)) for index in range(10)]
    app, _ = build_client(events=events, delay=0.05)

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "慢任务"})
            assert websocket.receive_json()["type"] == "text_delta"

            assert (
                client.post(
                    "/api/command",
                    json={"input": "/plan"},
                ).status_code
                == 409
            )
            assert (
                client.post(
                    "/api/command",
                    json={"input": "/skills reload"},
                ).status_code
                == 409
            )
            assert (
                client.post(
                    "/api/command",
                    json={"input": "/hooks reload"},
                ).status_code
                == 409
            )
            assert (
                client.post(
                    "/api/command",
                    json={"input": "/mcp reload"},
                ).status_code
                == 409
            )
            allowed = client.post(
                "/api/command",
                json={"input": "/status"},
            )
            assert allowed.status_code == 200
            assert allowed.json()["command_name"] == "status"

            mcp_allowed = client.post(
                "/api/command",
                json={"input": "/mcp"},
            )
            assert mcp_allowed.status_code == 200
            assert mcp_allowed.json()["command_name"] == "mcp"

            tasks_allowed = client.post(
                "/api/command",
                json={"input": "/tasks"},
            )
            assert tasks_allowed.status_code == 200
            assert tasks_allowed.json()["command_name"] == "tasks"

            worktree_allowed = client.post(
                "/api/command",
                json={"input": "/worktree list"},
            )
            assert worktree_allowed.status_code == 200
            assert (
                worktree_allowed.json()["command_name"] == "worktree"
            )

            assert (
                client.post(
                    "/api/command",
                    json={"input": "/tasks cancel"},
                ).status_code
                == 409
            )

            help_resp = client.post(
                "/api/command",
                json={"input": "/help plan"},
            )
            assert help_resp.status_code == 200
            assert help_resp.json()["command_name"] == "help"

            websocket.send_json({"type": "cancel"})
            receive_until_done(websocket)


def test_ws_slash_command_broadcasts_command_result(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "/plan"})
            events = receive_until_type(websocket, "command_result")
            result = events[-1]
            assert result["handled"] is True
            assert result["command_name"] == "plan"
            assert result["state_changed"] is True

            websocket.send_json({"type": "chat", "content": "/status"})
            events = receive_until_type(websocket, "command_result")
            assert events[-1]["command_name"] == "status"


def test_rest_and_ws_command_share_command_id(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            response = client.post(
                "/api/command",
                json={"input": "/status"},
            ).json()
            events = receive_until_type(websocket, "command_result")
            assert events[-1]["command_id"] == response["command_id"]


def test_hook_pre_tool_rejection_broadcasts_hook_notification(build_client):
    hook_engine = HookEngine(
        load_hooks(
            [
                {
                    "id": "block-shell",
                    "event": "pre_tool_use",
                    "if": 'tool == "run_shell"',
                    "reject": True,
                    "action": {
                        "type": "prompt",
                        "message": "命令被 Hook 拦截",
                    },
                }
            ]
        )
    )
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "run_shell",
                {"command": "echo hello"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="改用只读方案"), StreamEnd()],
    ]
    app, _ = build_client(
        responses=responses,
        hook_engine=hook_engine,
    )

    with TestClient(app) as client:
        hooks = client.get("/api/hooks").json()
        assert [hook["id"] for hook in hooks["hooks"]] == ["block-shell"]
        assert hooks["hooks"][0]["condition"] == 'tool == "run_shell"'

        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "执行命令"})
            events = receive_until_done(websocket)

        result = next(
            event for event in events if event["type"] == "tool_result"
        )
        assert result["is_error"] is True
        assert "Hook rejected (block-shell)" in result["output"]
        assert "命令被 Hook 拦截" in result["output"]

        notifications = [
            event for event in events if event["type"] == "hook_notification"
        ]
        assert len(notifications) == 1
        assert notifications[0]["rejected"] is True
        assert notifications[0]["success"] is True


def test_session_transition_hooks_fire_on_http_and_commands(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        engine = app.state.hook_engine
        recorded: list[str] = []

        async def record(event, ctx):
            recorded.append(event)
            return []

        engine.run_hooks = record
        first_session = client.get("/api/state").json()["session_id"]

        recorded.clear()
        assert client.post("/api/clear").status_code == 200
        assert recorded == ["session_end", "session_start"]

        recorded.clear()
        assert client.post("/api/sessions").status_code == 200
        assert recorded == ["session_end", "session_start"]

        recorded.clear()
        client.post("/api/command", json={"input": "/session new"})
        assert recorded == ["session_end", "session_start"]

        recorded.clear()
        client.post(f"/api/sessions/{first_session}/load")
        assert recorded == ["session_end", "session_start"]

        recorded.clear()
        client.post("/api/command", json={"input": "/clear"})
        assert recorded == ["session_end", "session_start"]


# ---------------------------------------------------------------------------
# Step 10B：MCP 状态、热重载与延迟工具 WebSocket 闭环
# ---------------------------------------------------------------------------


class _FakeMCPClient:
    def __init__(self, config: MCPServerConfig, tools: list[MCPToolDef]):
        self.config = config
        self.tools = tools
        self.closed = False
        self._instructions = f"{config.name} instructions"

    async def connect(self) -> MCPServerInfo:
        return MCPServerInfo(
            name=self.config.name,
            transport=self.config.transport,
            instructions=self._instructions,
        )

    async def list_tools(self) -> list[MCPToolDef]:
        return list(self.tools)

    async def call_tool(self, name, arguments):
        return MCPCallResult(text="mcp-pong")

    async def close(self) -> None:
        self.closed = True

    @property
    def instructions(self) -> str:
        return self._instructions


def _fake_mcp_manager() -> MCPManager:
    tool = MCPToolDef(
        name="ping",
        description="Ping the demo MCP server",
        input_schema={"type": "object", "properties": {}},
        read_only_hint=True,
    )
    config = MCPServerConfig(
        name="demo",
        command="python",
        timeout=5,
    )
    return MCPManager(
        [config],
        client_factory=lambda item: _FakeMCPClient(item, [tool]),
    )


def test_mcp_endpoints_and_command_without_config(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        data = client.get("/api/mcp").json()
        assert data["servers"] == []
        assert data["deferred_count"] == 0
        assert data["discovered_count"] == 0
        assert data["load_error"] is None

        reloaded = client.post("/api/mcp/reload")
        assert reloaded.status_code == 200
        assert reloaded.json()["servers"] == []

        status = client.post(
            "/api/command",
            json={"input": "/mcp"},
        ).json()
        assert status["command_name"] == "mcp"
        assert any(
            "MCP Servers" in text for text in status["system_messages"]
        )

        reload_command = client.post(
            "/api/command",
            json={"input": "/mcp reload"},
        ).json()
        assert reload_command["state_changed"] is True
        assert any(
            "已重载" in text
            for text in reload_command["system_messages"]
        )

        invalid = client.post(
            "/api/command",
            json={"input": "/mcp bad"},
        ).json()
        assert invalid["is_error"] is True
        assert any("用法" in text for text in invalid["system_messages"])


def test_mcp_deferred_tool_websocket_end_to_end(build_client):
    responses = [
        [
            ToolCallComplete(
                "search_1",
                "tool_search",
                {"query": "select:mcp__demo__ping"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [
            ToolCallComplete("call_1", "mcp__demo__ping", {}),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="MCP 调用完成"), StreamEnd()],
    ]
    app, _ = build_client(
        responses=responses,
        mcp_manager=_fake_mcp_manager(),
    )

    with TestClient(app) as client:
        tools = client.get("/api/tools").json()["tools"]
        mcp_tool = next(
            tool for tool in tools if tool["name"] == "mcp__demo__ping"
        )
        assert mcp_tool["deferred"] is True
        assert mcp_tool["discovered"] is False

        with client.websocket_connect("/ws") as websocket:
            websocket.send_json(
                {"type": "chat", "content": "调用 ping"}
            )
            events = receive_until_done(websocket)

        results = [
            event for event in events if event["type"] == "tool_result"
        ]
        assert len(results) == 2
        assert "Loaded 1 deferred tool" in results[0]["output"]
        assert results[1]["output"] == "mcp-pong"

        tools = client.get("/api/tools").json()["tools"]
        mcp_tool = next(
            tool for tool in tools if tool["name"] == "mcp__demo__ping"
        )
        assert mcp_tool["discovered"] is True

        state = client.get("/api/mcp").json()
        assert state["servers"][0]["name"] == "demo"
        assert state["servers"][0]["status"] == "connected"
        assert state["deferred_count"] == 1
        assert state["discovered_count"] == 1

        reloaded = client.post("/api/mcp/reload").json()
        assert reloaded["deferred_count"] == 1
        assert reloaded["discovered_count"] == 0
        assert reloaded["errors"] == []


def test_session_transitions_reset_discovered_mcp_tools(build_client):
    app, _ = build_client(
        mcp_manager=_fake_mcp_manager(),
    )
    with TestClient(app) as client:
        registry = app.state.tool_registry
        assert registry.get("mcp__demo__ping") is not None

        registry.mark_discovered("mcp__demo__ping")
        assert registry.is_discovered("mcp__demo__ping") is True
        client.post("/api/clear")
        assert registry.is_discovered("mcp__demo__ping") is False

        registry.mark_discovered("mcp__demo__ping")
        client.post("/api/sessions")
        assert registry.is_discovered("mcp__demo__ping") is False

        registry.mark_discovered("mcp__demo__ping")
        client.post("/api/command", json={"input": "/clear"})
        assert registry.is_discovered("mcp__demo__ping") is False


# ---------------------------------------------------------------------------
# Step 11B：SubAgent / Worktree 命令、REST 与 Hook agent 集成
# ---------------------------------------------------------------------------

GIT_AVAILABLE = shutil.which("git") is not None


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )


def _init_git_repo(repo: Path) -> None:
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / ".gitignore").write_text(".assistant/\n", encoding="utf-8")
    (repo / "shared.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "init")


def _write_agent_hook(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "hooks.yaml").write_text(
        "hooks:\n"
        "  - id: agent-note\n"
        "    event: turn_start\n"
        "    action:\n"
        "      type: agent\n"
        "      prompt: 请只读总结当前任务\n"
        "      timeout: 10\n",
        encoding="utf-8",
    )


def test_agents_endpoint_lists_builtin_roles(build_client):
    app, _ = build_client()
    with TestClient(app) as client:
        data = client.get("/api/agents").json()
        agents = {item["name"]: item for item in data["agents"]}
        assert {
            "explore",
            "plan",
            "general-purpose",
            "worker",
        } <= set(agents)

        worker = agents["worker"]
        assert worker["source"] == "builtin"
        assert worker["isolation"] == "worktree"
        assert worker["permission_mode"] == "accept_edits"
        assert worker["max_turns"] == 20
        assert worker["tools"] is None

        explore = agents["explore"]
        assert explore["permission_mode"] == "plan"
        assert explore["tools"] == [
            "read_file",
            "glob",
            "grep",
            "search_knowledge",
        ]


def test_tasks_rest_endpoints_and_command(build_client):
    manager = TaskManager()

    async def prepare() -> str:
        async def work() -> str:
            return "后台完成"

        task = manager.spawn(
            work,
            agent_id="agent-1",
            trace_id="trace-1",
            agent_type="explore",
            description="后台探索",
        )
        await asyncio.sleep(0.02)
        return task.task_id

    task_id = asyncio.run(prepare())
    app, _ = build_client(task_manager=manager)
    with TestClient(app) as client:
        app.state.trace_manager.start_record(
            trace_id="trace-1",
            agent_id="agent-1",
            agent_type="explore",
            description="后台探索",
            mode="plan",
        )

        payload = client.get("/api/tasks").json()
        assert [task["task_id"] for task in payload["tasks"]] == [task_id]
        assert payload["tasks"][0]["status"] == "completed"
        assert payload["tasks"][0]["agent_type"] == "explore"
        assert payload["traces"][0]["agent_id"] == "agent-1"
        assert payload["traces"][0]["status"] == "running"

        listed = client.post(
            "/api/command",
            json={"input": "/tasks"},
        ).json()
        assert listed["is_error"] is False
        text = "\n".join(listed["system_messages"])
        assert "## 后台 SubAgent 任务" in text
        assert "## 最近 Trace" in text
        assert task_id in text
        assert "agent-1" in text

        cancelled = client.post(f"/api/tasks/{task_id}/cancel")
        assert cancelled.status_code == 200
        assert cancelled.json()["cancelled"] is False
        assert cancelled.json()["status"] == "completed"

        assert client.post("/api/tasks/missing/cancel").status_code == 404

        cancel_cmd = client.post(
            "/api/command",
            json={"input": f"/tasks cancel {task_id}"},
        ).json()
        assert cancel_cmd["is_error"] is False
        assert any(
            "无需取消" in message
            for message in cancel_cmd["system_messages"]
        )


@pytest.mark.skipif(not GIT_AVAILABLE, reason="需要安装 git")
def test_worktree_command_and_rest_endpoints(build_client, tmp_path):
    _init_git_repo(tmp_path)
    app, _ = build_client()

    with TestClient(app) as client:
        created = client.post(
            "/api/command",
            json={"input": "/worktree create demo"},
        ).json()
        assert created["is_error"] is False
        assert created["state_changed"] is True
        assert any(
            "已创建 Worktree" in message
            for message in created["system_messages"]
        )

        listing = client.get("/api/worktrees").json()["worktrees"]
        assert [item["slug"] for item in listing] == ["demo"]
        info = listing[0]
        assert info["branch"] == "worktree-demo"
        assert info["changes"]["has_changes"] is False
        assert Path(info["path"]).is_dir()

        listed = client.post(
            "/api/command",
            json={"input": "/worktree list"},
        ).json()
        assert any(
            "demo" in message
            for message in listed["system_messages"]
        )

        (Path(info["path"]) / "shared.txt").write_text(
            "changed\n",
            encoding="utf-8",
        )
        protected = client.post(
            "/api/worktrees/demo/remove",
            json={"force": False},
        )
        assert protected.status_code == 409

        missing = client.post(
            "/api/worktrees/missing/remove",
            json={"force": False},
        )
        assert missing.status_code == 404

        forced = client.post(
            "/api/worktrees/demo/remove",
            json={"force": True},
        )
        assert forced.status_code == 200
        assert forced.json()["status"] == "removed"
        assert client.get("/api/worktrees").json()["worktrees"] == []

        multi = client.post(
            "/api/command",
            json={"input": "/worktree create feat/demo"},
        ).json()
        assert multi["is_error"] is False
        listing = client.get("/api/worktrees").json()["worktrees"]
        assert [item["slug"] for item in listing] == ["feat/demo"]

        removed_multi = client.post(
            "/api/worktrees/feat/demo/remove",
            json={"force": False},
        )
        assert removed_multi.status_code == 200
        assert removed_multi.json()["slug"] == "feat/demo"
        assert client.get("/api/worktrees").json()["worktrees"] == []


def test_subagent_tool_end_to_end_and_websocket_events(build_client):
    responses = [
        [
            ToolCallComplete(
                "call_agent",
                "agent",
                {
                    "prompt": "探索代码结构",
                    "subagent_type": "explore",
                    "description": "探索",
                },
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="子 Agent 调研结果"), StreamEnd()],
        [TextDelta(text="主 Agent 总结"), StreamEnd()],
    ]
    app, _ = build_client(responses=responses)

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "调研一下"})
            events = receive_until_done(websocket)

        subagent_events = [
            event for event in events if event["type"] == "subagent_event"
        ]
        assert len(subagent_events) == 2
        assert {
            event["event_type"] for event in subagent_events
        } == {"started", "completed"}
        assert all(
            event["agent_type"] == "explore"
            for event in subagent_events
        )
        assert all(
            event["is_error"] is False
            for event in subagent_events
        )

        result = next(
            event for event in events if event["type"] == "tool_result"
        )
        assert result["is_error"] is False
        assert "子 Agent 调研结果" in result["output"]

        text = "".join(
            event["text"]
            for event in events
            if event["type"] == "text_delta"
        )
        assert "主 Agent 总结" in text


def test_hook_agent_action_runs_and_survives_reload(
    build_client,
    tmp_path,
):
    hooks_dir = tmp_path / "hooks"
    _write_agent_hook(hooks_dir)
    responses = [
        [TextDelta(text="HOOK-ONE"), StreamEnd()],
        [TextDelta(text="主回答一"), StreamEnd()],
        [TextDelta(text="HOOK-TWO"), StreamEnd()],
        [TextDelta(text="主回答二"), StreamEnd()],
    ]
    app, _ = build_client(responses=responses, hooks_dir=hooks_dir)

    with TestClient(app) as client:
        hooks = client.get("/api/hooks").json()["hooks"]
        assert [hook["action_type"] for hook in hooks] == ["agent"]

        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "第一问"})
            events = receive_until_done(websocket)

        notes = [
            event
            for event in events
            if event["type"] == "hook_notification"
        ]
        assert len(notes) == 1
        assert notes[0]["success"] is True
        assert "HOOK-ONE" in notes[0]["output"]
        first_text = "".join(
            event["text"]
            for event in events
            if event["type"] == "text_delta"
        )
        assert "主回答一" in first_text

        reloaded = client.post(
            "/api/command",
            json={"input": "/hooks reload"},
        ).json()
        assert reloaded["is_error"] is False

        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "第二问"})
            events = receive_until_done(websocket)

        notes = [
            event
            for event in events
            if event["type"] == "hook_notification"
        ]
        assert len(notes) == 1
        assert notes[0]["success"] is True
        assert "HOOK-TWO" in notes[0]["output"]
        second_text = "".join(
            event["text"]
            for event in events
            if event["type"] == "text_delta"
        )
        assert "主回答二" in second_text


def test_hook_agent_auto_denies_permission_request(build_client, tmp_path):
    hooks_dir = tmp_path / "hooks"
    _write_agent_hook(hooks_dir)
    outside = Path(tmp_path.anchor) / "gse-hook-outside.txt"
    responses = [
        [
            ToolCallComplete(
                "read_outside",
                "read_file",
                {"file_path": str(outside)},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="HOOK-DENIED-OK"), StreamEnd()],
        [TextDelta(text="主回答"), StreamEnd()],
    ]
    app, clients = build_client(
        responses=responses,
        hooks_dir=hooks_dir,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json(
                {"type": "chat", "content": "触发只读 Hook"}
            )
            events = receive_until_done(websocket)

        notes = [
            event
            for event in events
            if event["type"] == "hook_notification"
        ]
        assert len(notes) == 1
        assert notes[0]["success"] is True
        assert "HOOK-DENIED-OK" in notes[0]["output"]

        fake = clients[0]
        assert "只读子 Agent" in fake.system_prompts[0]
        assert "不要修改任何文件" in fake.system_prompts[0]

        denied_context = "\n".join(
            str(message.get("content", ""))
            for message in fake.calls[1]
        )
        assert "Hook 只读子 Agent 不支持交互审批" in denied_context


def test_create_session_reuses_empty_current_session(build_client):
    app, _ = build_client(
        responses=[[TextDelta(text="你好！"), StreamEnd(input_tokens=5, output_tokens=4)]]
    )
    with TestClient(app) as client:
        initial_id = client.get("/api/state").json()["session_id"]

        # 当前会话没有任何消息时，多次点击新会话应保持原会话不重复创建
        first_reuse = client.post("/api/sessions").json()
        assert first_reuse == {
            "session_id": initial_id,
            "reused": True,
            "project_id": None,
        }

        cmd_reuse = client.post(
            "/api/command", json={"input": "/session new"}
        ).json()
        assert cmd_reuse["is_error"] is False
        assert client.get("/api/state").json()["session_id"] == initial_id
        assert len(client.get("/api/sessions").json()["sessions"]) == 1

        # 发送一条消息后，再次新建应创建全新会话
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "第一句"})
            receive_until_done(websocket)

        created = client.post("/api/sessions").json()
        assert created["reused"] is False
        assert created["session_id"] != initial_id
        assert len(client.get("/api/sessions").json()["sessions"]) == 2

        # 切回旧会话再点新建时，直接复用已存在的空闲空会话，不再多建第 3 个
        assert client.post(f"/api/sessions/{initial_id}/load").status_code == 200
        reused_existing = client.post("/api/sessions").json()
        assert reused_existing == {
            "session_id": created["session_id"],
            "reused": True,
            "project_id": None,
        }
        assert len(client.get("/api/sessions").json()["sessions"]) == 2


def test_delete_session_endpoint_and_command(build_client):
    app, _ = build_client(
        responses=[
            [TextDelta(text="回答一"), StreamEnd(input_tokens=5, output_tokens=5)],
            [TextDelta(text="回答二"), StreamEnd(input_tokens=5, output_tokens=5)],
        ]
    )
    with TestClient(app) as client:
        first_id = client.get("/api/state").json()["session_id"]
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "会话一"})
            receive_until_done(websocket)

        second_id = client.post("/api/sessions").json()["session_id"]
        assert second_id != first_id
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "会话二"})
            receive_until_done(websocket)

        # 删除不存在的会话返回 404
        assert client.delete("/api/sessions/non-existent").status_code == 404

        # 删除当前会话（second_id）：自动切回剩余会话（first_id）并加载其历史
        deleted_cur = client.delete(f"/api/sessions/{second_id}")
        assert deleted_cur.status_code == 200
        body = deleted_cur.json()
        assert body["deleted"] == second_id
        assert body["switched"] is True
        assert body["current"] == first_id
        assert body["messages"][0]["content"] == "会话一"

        # 剩余仅 first_id 时，再通过 /session delete 删除当前会话，自动创建新空会话
        cmd_res = client.post(
            "/api/command", json={"input": "/session delete"}
        ).json()
        assert cmd_res["is_error"] is False
        new_id = client.get("/api/state").json()["session_id"]
        assert new_id not in {first_id, second_id}
        assert client.get("/api/state").json()["messages"] == []
        sessions = client.get("/api/sessions").json()["sessions"]
        assert [s["session_id"] for s in sessions] == [new_id]


def test_ws_reports_tokens_per_sec_in_turn_complete_and_done(build_client):
    app, _ = build_client(
        events=[
            TextDelta(text="第一段"),
            TextDelta(text="第二段"),
            StreamEnd(input_tokens=12, output_tokens=24),
        ],
        delay=0.04,
    )
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "测速"})
            events = receive_until_done(websocket)

        turn_evt = next(
            event for event in events if event["type"] == "turn_complete"
        )
        done_evt = next(event for event in events if event["type"] == "done")

        assert turn_evt["speed"]["output_tokens"] == 24
        assert turn_evt["speed"]["elapsed"] > 0
        assert turn_evt["speed"]["tokens_per_sec"] > 0

        assert done_evt["speed"]["output_tokens"] == 24
        assert done_evt["speed"]["elapsed"] > 0
        assert done_evt["speed"]["tokens_per_sec"] > 0

        state = client.get("/api/state").json()
        assert state["last_speed"]["output_tokens"] == 24
        assert state["last_speed"]["tokens_per_sec"] > 0


def test_switch_session_while_model_is_generating(build_client):
    slow_a = [TextDelta(text=f"A{i}") for i in range(12)] + [
        StreamEnd(input_tokens=10, output_tokens=12)
    ]
    fast_b = [TextDelta(text="B回复"), StreamEnd(input_tokens=5, output_tokens=3)]
    app, _ = build_client(responses=[slow_a, fast_b], delay=0.04)

    with TestClient(app) as client:
        session_a = client.get("/api/state").json()["session_id"]

        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "慢问题A"})
            first = websocket.receive_json()
            assert first["type"] == "text_delta"

            # 会话 A 仍在生成期间，直接新建/切到会话 B 不再报 409
            created = client.post("/api/sessions")
            assert created.status_code == 200
            session_b = created.json()["session_id"]
            assert session_b != session_a

            # 此时 state 显示会话 B 未在运行，但 running_sessions 含 session_a
            state_b = client.get("/api/state").json()
            assert state_b["session_id"] == session_b
            assert state_b["running"] is False
            assert session_a in state_b["running_sessions"]

            # 删除仍在后台运行的 session_a 仍受 409 保护
            assert client.delete(f"/api/sessions/{session_a}").status_code == 409

            # 在会话 B 中可以正常发消息并拿到回复，不与 A 串台
            websocket.send_json({"type": "chat", "content": "快问题B"})
            events_b = []
            while True:
                msg = websocket.receive_json()
                events_b.append(msg)
                if msg["type"] == "done":
                    break
            text_b = "".join(
                evt["text"] for evt in events_b if evt["type"] == "text_delta"
            )
            assert text_b == "B回复"

            # 等待后台会话 A 完成，切回 A 校验完整持久化历史
            deadline = time.time() + 4
            while time.time() < deadline:
                sessions_info = client.get("/api/sessions").json()
                if session_a not in sessions_info["running_sessions"]:
                    break
                time.sleep(0.05)

            loaded_a = client.post(f"/api/sessions/{session_a}/load").json()
            assert loaded_a["session_id"] == session_a
            assert loaded_a["running"] is False
            assert [m["role"] for m in loaded_a["messages"]] == [
                "user",
                "assistant",
            ]
            assert loaded_a["messages"][1]["content"] == "".join(
                f"A{i}" for i in range(12)
            )


def test_projects_and_session_pin_assign_endpoints(build_client, tmp_path):
    app, _ = build_client(
        events=[TextDelta(text="收到"), StreamEnd(input_tokens=4, output_tokens=2)]
    )
    repo_dir = tmp_path / "demo_proj"
    repo_dir.mkdir()

    with TestClient(app) as client:
        initial_id = client.get("/api/state").json()["session_id"]

        # 非法目录与空项目名返回 400
        assert (
            client.post(
                "/api/projects",
                json={"name": "无效", "path": str(tmp_path / "does_not_exist")},
            ).status_code
            == 400
        )
        assert (
            client.post("/api/projects", json={"name": "", "path": ""}).status_code
            == 400
        )

        # 创建绑定目录的项目
        created_proj = client.post(
            "/api/projects",
            json={"name": "我的仓库", "path": str(repo_dir)},
        )
        assert created_proj.status_code == 200
        project = created_proj.json()["project"]
        pid = project["project_id"]
        assert project["name"] == "我的仓库"
        assert project["path"] == str(repo_dir.resolve())

        # GET /api/projects 与 /api/sessions 均包含项目列表
        assert [p["project_id"] for p in client.get("/api/projects").json()["projects"]] == [pid]
        assert [p["project_id"] for p in client.get("/api/sessions").json()["projects"]] == [pid]

        # 在该项目下新建会话：不会误复用「最近」的空会话
        proj_session_resp = client.post("/api/sessions", json={"project_id": pid})
        assert proj_session_resp.status_code == 200
        proj_session_id = proj_session_resp.json()["session_id"]
        assert proj_session_resp.json()["reused"] is False
        assert proj_session_resp.json()["project_id"] == pid
        assert proj_session_id != initial_id

        # 在同项目下再次点击新建，直接复用当前空闲空会话
        proj_reuse = client.post("/api/sessions", json={"project_id": pid}).json()
        assert proj_reuse == {
            "session_id": proj_session_id,
            "reused": True,
            "project_id": pid,
        }

        # 置顶与归类会话
        patched = client.patch(
            f"/api/sessions/{initial_id}",
            json={"pinned": True, "project_id": pid},
        )
        assert patched.status_code == 200
        assert patched.json() == {
            "session_id": initial_id,
            "pinned": True,
            "project_id": pid,
        }

        # 未知会话或未知项目返回 404
        assert (
            client.patch("/api/sessions/missing-id", json={"pinned": True}).status_code
            == 404
        )
        assert (
            client.patch(
                f"/api/sessions/{initial_id}",
                json={"project_id": "proj-unknown"},
            ).status_code
            == 404
        )

        # 删除项目仅解绑会话，不删除会话本身
        assert client.delete(f"/api/projects/{pid}").status_code == 200
        assert client.delete(f"/api/projects/{pid}").status_code == 404
        sessions = {
            s["session_id"]: s for s in client.get("/api/sessions").json()["sessions"]
        }
        assert initial_id in sessions
        assert proj_session_id in sessions
        assert sessions[initial_id]["pinned"] is True
        assert sessions[initial_id]["project_id"] is None
        assert sessions[proj_session_id]["project_id"] is None


def test_project_bound_local_directory_scopes_tools_and_state(
    build_client,
    tmp_path,
):
    other_repo = tmp_path / "external_repo"
    other_repo.mkdir()
    (other_repo / "other_secret.txt").write_text(
        "BOUND-REPO-CONTENT-42\n",
        encoding="utf-8",
    )

    app, _ = build_client(
        responses=[
            [
                ToolCallStart(tool_id="call_read_1", tool_name="read_file"),
                ToolCallComplete(
                    tool_id="call_read_1",
                    tool_name="read_file",
                    arguments={"file_path": "other_secret.txt"},
                ),
                StreamEnd(input_tokens=10, output_tokens=8),
            ],
            [
                TextDelta(text="已读取外部仓库文件"),
                StreamEnd(input_tokens=18, output_tokens=6),
            ],
        ]
    )

    with TestClient(app) as client:
        default_state = client.get("/api/state").json()
        default_session_id = default_state["session_id"]
        default_work_dir = default_state["work_dir"]
        assert default_state["project"] is None
        assert Path(default_work_dir).resolve() != other_repo.resolve()

        # 创建绑定到 external_repo 的项目，并在其中新建会话
        proj = client.post(
            "/api/projects",
            json={"name": "ExternalRepo", "path": str(other_repo)},
        ).json()["project"]
        proj_session_id = client.post(
            "/api/sessions",
            json={"project_id": proj["project_id"]},
        ).json()["session_id"]

        scoped_state = client.get("/api/state").json()
        assert scoped_state["session_id"] == proj_session_id
        assert scoped_state["work_dir"] == str(other_repo.resolve())
        assert scoped_state["project"]["project_id"] == proj["project_id"]

        # 在该项目会话中执行 read_file("other_secret.txt")，应从绑定的 external_repo 读取
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "读一下 other_secret.txt"})
            events = receive_until_done(websocket)

        tool_results = [e for e in events if e["type"] == "tool_result"]
        assert len(tool_results) == 1
        assert tool_results[0]["is_error"] is False
        assert "BOUND-REPO-CONTENT-42" in tool_results[0]["output"]

        # 切回未绑定项目的默认会话，工作目录立刻恢复默认 project_root
        assert client.post(f"/api/sessions/{default_session_id}/load").status_code == 200
        restored_state = client.get("/api/state").json()
        assert restored_state["work_dir"] == default_work_dir
        assert restored_state["project"] is None


def test_undo_last_turn_endpoint_restores_user_message_and_ui_cleanup(
    build_client,
    tmp_path,
):
    app, _ = build_client(
        responses=[
            [TextDelta(text="第一轮回答"), StreamEnd(input_tokens=6, output_tokens=5)],
            [
                ToolCallStart(tool_id="call_undo_1", tool_name="glob"),
                ToolCallComplete(
                    tool_id="call_undo_1",
                    tool_name="glob",
                    arguments={"pattern": "*.py"},
                ),
                StreamEnd(input_tokens=10, output_tokens=6),
            ],
            [TextDelta(text="第二轮回答"), StreamEnd(input_tokens=15, output_tokens=5)],
        ]
    )

    with TestClient(app) as client:
        # 校验前端页面已移除清空按钮、聊天框撤销按钮与消息数字，并在消息下方渲染时间与撤销
        html = client.get("/").text
        assert 'id="undoBtn"' not in html
        assert 'id="clearBtn"' not in html
        assert "sb-item-count" not in html
        assert "user-msg-footer" in html
        assert "user-undo-btn" in html

        # 空会话撤销返回 400
        assert client.post("/api/sessions/undo").status_code == 400

        session_id = client.get("/api/state").json()["session_id"]

        with client.websocket_connect("/ws") as websocket:
            websocket.send_json({"type": "chat", "content": "第一轮问题"})
            receive_until_done(websocket)
            websocket.send_json({"type": "chat", "content": "第二轮问题"})
            receive_until_done(websocket)

        state_before = client.get("/api/state").json()
        assert len(state_before["message_timestamps"]) == len(state_before["messages"])
        assert isinstance(state_before["message_timestamps"][0], float)

        # 撤销第 2 轮（含工具调用与结果）：返回原提问，历史只剩第 1 轮
        undo_second = client.post("/api/sessions/undo")
        assert undo_second.status_code == 200
        body2 = undo_second.json()
        assert body2["undone"] is True
        assert body2["user_message"] == "第二轮问题"
        assert [(m["role"], m["content"]) for m in body2["messages"]] == [
            ("user", "第一轮问题"),
            ("assistant", "第一轮回答"),
        ]
        assert len(body2["message_timestamps"]) == 2

        # 重新加载会话确认磁盘 JSONL 已同步截断
        reloaded = client.post(f"/api/sessions/{session_id}/load").json()
        assert [(m["role"], m["content"]) for m in reloaded["messages"]] == [
            ("user", "第一轮问题"),
            ("assistant", "第一轮回答"),
        ]

        # 继续撤销第 1 轮：返回第一轮问题且会话变空
        undo_first = client.post("/api/sessions/undo")
        assert undo_first.status_code == 200
        body1 = undo_first.json()
        assert body1["user_message"] == "第一轮问题"
        assert body1["messages"] == []

        # 再次撤销返回 400
        assert client.post("/api/sessions/undo").status_code == 400

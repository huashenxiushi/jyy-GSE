"""Agent ReAct 循环、工具分批与 Plan Mode 单元测试。"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

from assistant.core.agent import (
    EFFORT_MAX_ITERATIONS,
    PLAN_MODE_PROMPT,
    Agent,
    StreamCollector,
    partition_tool_calls,
)
from assistant.core.client import LLMClient
from assistant.core.config import ProviderConfig
from assistant.core.context import RecoveryState
from assistant.core.conversation import ConversationManager
from assistant.core.agents import AgentLoader, TaskManager
from assistant.core.events import (
    AgentCompactNotification,
    AgentError,
    AgentHookNotification,
    AgentLoopComplete,
    AgentPermissionRequest,
    AgentSubAgentEvent,
    AgentTextDelta,
    AgentToolCallStart,
    AgentToolResult,
    AgentToolUse,
    AgentTurnComplete,
    ApprovalDecision,
    StreamEnd,
    StreamEvent,
    TextDelta,
    ToolCallComplete,
    ToolCallStart,
)
from assistant.core.hooks import HookEngine, load_hooks
from assistant.core.permissions.checker import create_default_checker
from assistant.core.permissions.modes import PermissionMode
from assistant.core.prompts import (
    PLAN_MODE_CONCISE_REMINDER,
    PLAN_MODE_FULL_REMINDER,
)
from assistant.core.memory.store import MemoryStore
from assistant.core.skills.loader import SkillLoader
from assistant.core.tools.base import Tool, ToolResult
from assistant.core.tools.load_skill import LoadSkillTool
from assistant.core.tools.registry import ToolRegistry, create_default_registry
from assistant.core.tools.tool_search import ToolSearchTool


class ScriptedClient(LLMClient):
    """按调用顺序回放预设事件的 Fake 客户端。"""

    def __init__(
        self,
        provider: ProviderConfig,
        responses: list[list[StreamEvent]],
        delay: float = 0.0,
        error: Exception | None = None,
    ) -> None:
        super().__init__(provider)
        self.responses = [list(response) for response in responses]
        self.delay = delay
        self.error = error
        self.calls: list[list[dict]] = []
        self.tools_passed: list[list[dict] | None] = []
        self.system_prompts: list[str] = []

    async def stream_chat(
        self,
        messages: list[dict],
        system_prompt: str = "",
        tools: list[dict] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        self.calls.append(messages)
        self.tools_passed.append(tools)
        self.system_prompts.append(system_prompt)

        if self.error is not None:
            raise self.error

        index = len(self.calls) - 1
        selected = self.responses[min(index, len(self.responses) - 1)]
        for event in selected:
            if self.delay:
                await asyncio.sleep(self.delay)
            yield event

    async def aclose(self) -> None:
        return None


class SlowParams(BaseModel):
    tag: str = "default"


class SlowReadTool(Tool):
    name = "slow_read"
    description = "用于测试并发与取消的只读工具"
    params_model = SlowParams
    category = "read"
    is_concurrency_safe = True

    def __init__(self, work_dir, delay: float = 0.0) -> None:
        super().__init__(work_dir)
        self.delay = delay

    async def execute(self, params: BaseModel) -> ToolResult:
        parsed = cast(SlowParams, params)
        if self.delay:
            await asyncio.sleep(self.delay)
        return ToolResult(output=f"done:{parsed.tag}")


def make_provider() -> ProviderConfig:
    return ProviderConfig(
        name="fake",
        protocol="openai",
        model="fake-model",
        base_url="https://example.com",
        api_key="fake-key",
        thinking=False,
    )


def make_conversation(content: str = "开始") -> ConversationManager:
    conversation = ConversationManager()
    conversation.add_user_message(content)
    return conversation


async def collect_events(agent: Agent, conversation: ConversationManager, **kwargs: Any):
    return [event async for event in agent.run(conversation, **kwargs)]


async def test_react_chain_runs_three_turns_and_saves_messages(tmp_path):
    (tmp_path / "alpha.py").write_text("print('hi')", encoding="utf-8")
    registry = create_default_registry(tmp_path)
    responses = [
        [
            ToolCallStart(tool_id="call_1", tool_name="glob"),
            ToolCallComplete(
                tool_id="call_1",
                tool_name="glob",
                arguments={"pattern": "**/*.py"},
            ),
            StreamEnd(input_tokens=10, output_tokens=2, finish_reason="tool_calls"),
        ],
        [
            ToolCallStart(tool_id="call_2", tool_name="read_file"),
            ToolCallComplete(
                tool_id="call_2",
                tool_name="read_file",
                arguments={"file_path": "alpha.py"},
            ),
            StreamEnd(input_tokens=20, output_tokens=3, finish_reason="tool_calls"),
        ],
        [
            TextDelta(text="总结："),
            TextDelta(text="项目里有一个 Python 文件。"),
            StreamEnd(input_tokens=30, output_tokens=4),
        ],
    ]
    client = ScriptedClient(make_provider(), responses)
    conversation = make_conversation("帮我调研一下")
    saved = []
    agent = Agent(client, registry, "openai", on_message=saved.append)

    events = await collect_events(agent, conversation)

    tool_starts = [event for event in events if isinstance(event, AgentToolCallStart)]
    tool_uses = [event for event in events if isinstance(event, AgentToolUse)]
    tool_results = [event for event in events if isinstance(event, AgentToolResult)]
    turn_completes = [event for event in events if isinstance(event, AgentTurnComplete)]
    assert [event.tool_name for event in tool_starts] == ["glob", "read_file"]
    assert [event.tool_name for event in tool_uses] == ["glob", "read_file"]
    assert [event.is_error for event in tool_results] == [False, False]
    assert [event.turn for event in turn_completes] == [1, 2, 3]

    final = events[-1]
    assert isinstance(final, AgentLoopComplete)
    assert final.stop_reason == "completed"
    assert final.total_turns == 3
    assert (final.total_input_tokens, final.total_output_tokens) == (60, 9)

    assert [message.role for message in conversation.get_messages()] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert conversation.get_messages()[-1].content.startswith("总结")
    # assistant(tool_uses) + tool_results 各两轮 + 最终答复
    assert len(saved) == 5
    assert all(client.tools_passed), "每一轮都应携带工具 Schema"


def test_partition_tool_calls_groups_safe_calls_and_keeps_order():
    registry = create_default_registry()
    calls = [
        ToolCallComplete("1", "read_file", {"file_path": "a"}),
        ToolCallComplete("2", "read_file", {"file_path": "b"}),
        ToolCallComplete("3", "edit_file", {"file_path": "c", "old_text": "a", "new_text": "b"}),
        ToolCallComplete("4", "read_file", {"file_path": "d"}),
    ]

    batches = partition_tool_calls(calls, registry)

    assert [
        (batch.concurrent, [call.tool_id for call in batch.calls])
        for batch in batches
    ] == [(True, ["1", "2"]), (False, ["3"]), (True, ["4"])]


def test_partition_tool_calls_treats_parse_error_as_serial():
    registry = create_default_registry()
    calls = [
        ToolCallComplete("1", "read_file", {}, parse_error="bad json"),
        ToolCallComplete("2", "read_file", {"file_path": "a"}),
    ]

    batches = partition_tool_calls(calls, registry)

    assert [(batch.concurrent, [call.tool_id for call in batch.calls]) for batch in batches] == [
        (False, ["1"]),
        (True, ["2"]),
    ]


async def test_concurrent_read_only_tools_are_faster_and_keep_order(tmp_path):
    registry = ToolRegistry()
    registry.register(SlowReadTool(tmp_path, delay=0.2))
    responses = [
        [
            ToolCallComplete("call_1", "slow_read", {"tag": "a"}),
            ToolCallComplete("call_2", "slow_read", {"tag": "b"}),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="完成"), StreamEnd()],
    ]
    client = ScriptedClient(make_provider(), responses)
    conversation = make_conversation()
    agent = Agent(client, registry, "openai")

    started = time.perf_counter()
    events = await collect_events(agent, conversation)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.35, f"两个 0.2s 只读工具应并发执行，实际耗时 {elapsed:.3f}s"
    results = [event for event in events if isinstance(event, AgentToolResult)]
    assert [result.output for result in results] == ["done:a", "done:b"]


async def test_max_iterations_stop(tmp_path):
    registry = ToolRegistry()
    registry.register(SlowReadTool(tmp_path))
    responses = [
        [
            ToolCallComplete("call_1", "slow_read", {"tag": "a"}),
            StreamEnd(finish_reason="tool_calls"),
        ]
    ]
    client = ScriptedClient(make_provider(), responses)
    conversation = make_conversation()
    agent = Agent(client, registry, "openai", max_iterations=2)

    events = await collect_events(agent, conversation)

    assert isinstance(events[-2], AgentError)
    assert "最大迭代轮次上限（2 轮）" in events[-2].message
    final = events[-1]
    assert isinstance(final, AgentLoopComplete)
    assert final.stop_reason == "max_iterations"
    assert final.total_turns == 2


async def test_effort_low_maps_to_ten_iterations(tmp_path):
    assert EFFORT_MAX_ITERATIONS == {"low": 10, "medium": 20, "high": 40}

    registry = ToolRegistry()
    registry.register(SlowReadTool(tmp_path))
    responses = [
        [
            ToolCallComplete("call_1", "slow_read", {"tag": "a"}),
            StreamEnd(finish_reason="tool_calls"),
        ]
    ]
    client = ScriptedClient(make_provider(), responses)
    conversation = make_conversation()
    agent = Agent(client, registry, "openai")

    events = await collect_events(agent, conversation, effort="low")

    final = events[-1]
    assert isinstance(final, AgentLoopComplete)
    assert final.stop_reason == "max_iterations"
    assert final.total_turns == 10


async def test_cancel_event_keeps_tool_pairing(tmp_path):
    registry = ToolRegistry()
    registry.register(SlowReadTool(tmp_path, delay=0.05))
    responses = [
        [
            ToolCallComplete("call_1", "slow_read", {"tag": "a"}),
            StreamEnd(finish_reason="tool_calls"),
        ]
    ]
    client = ScriptedClient(make_provider(), responses)
    conversation = make_conversation()
    agent = Agent(client, registry, "openai")
    cancel_event = asyncio.Event()

    events = []
    async for event in agent.run(conversation, cancel_event=cancel_event):
        events.append(event)
        if isinstance(event, AgentToolUse):
            cancel_event.set()

    final = events[-1]
    assert isinstance(final, AgentLoopComplete)
    assert final.stop_reason == "cancelled"

    messages = conversation.get_messages()
    assert [message.role for message in messages] == ["user", "assistant", "user"]
    assert messages[1].tool_uses[0].tool_use_id == "call_1"
    assert messages[2].tool_results[0].tool_use_id == "call_1"
    assert messages[2].tool_results[0].is_error is True


async def test_consecutive_tool_errors_stop_after_three_turns(tmp_path):
    registry = create_default_registry(tmp_path)
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "read_file",
                {"file_path": "missing.txt"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ]
    ]
    client = ScriptedClient(make_provider(), responses)
    conversation = make_conversation()
    agent = Agent(client, registry, "openai")

    events = await collect_events(agent, conversation)

    assert isinstance(events[-2], AgentError)
    assert "连续多次工具调用失败" in events[-2].message
    final = events[-1]
    assert isinstance(final, AgentLoopComplete)
    assert final.stop_reason == "consecutive_tool_errors"
    assert final.total_turns == 3


async def test_llm_error_produces_error_and_stop_reason(tmp_path):
    registry = create_default_registry(tmp_path)
    client = ScriptedClient(
        make_provider(),
        responses=[],
        error=RuntimeError("boom"),
    )
    conversation = make_conversation()
    agent = Agent(client, registry, "openai")

    events = await collect_events(agent, conversation)

    assert isinstance(events[0], AgentError)
    assert "boom" in events[0].message
    final = events[-1]
    assert isinstance(final, AgentLoopComplete)
    assert final.stop_reason == "error"
    # Agent 不负责回滚 user 消息（由上层/服务端处理）
    assert [message.role for message in conversation.get_messages()] == ["user"]


async def test_stream_collector_accumulates_response():
    from assistant.core.events import AgentThinkingDelta, ThinkingComplete, ThinkingDelta

    collector = StreamCollector()

    async def stream():
        yield ThinkingDelta(text="想")
        yield ThinkingComplete(thinking="想清楚了", signature="sig")
        yield TextDelta(text="答")
        yield ToolCallComplete("call_1", "read_file", {"file_path": "a"})
        yield StreamEnd(input_tokens=5, output_tokens=6, finish_reason="tool_calls")

    forwarded = [event async for event in collector.consume(stream())]
    assert isinstance(forwarded[0], AgentThinkingDelta)
    assert isinstance(forwarded[1], AgentTextDelta)
    assert collector.response.text == "答"
    assert collector.response.thinking == "想"
    assert collector.response.tool_calls[0].tool_id == "call_1"
    assert (collector.response.input_tokens, collector.response.output_tokens) == (5, 6)


async def test_plan_mode_exposes_only_read_only_tools(tmp_path):
    registry = create_default_registry(tmp_path)
    client = ScriptedClient(
        make_provider(),
        responses=[[TextDelta(text="只读计划"), StreamEnd()]],
    )
    conversation = make_conversation()
    agent = Agent(client, registry, "openai", mode="plan")

    events = await collect_events(agent, conversation)

    schemas = client.tools_passed[0] or []
    names = {schema["function"]["name"] for schema in schemas}
    assert names == {"read_file", "glob", "grep"}
    assert PLAN_MODE_PROMPT in client.system_prompts[0]
    assert isinstance(events[-1], AgentLoopComplete)


async def test_default_mode_exposes_all_six_tools(tmp_path):
    registry = create_default_registry(tmp_path)
    client = ScriptedClient(
        make_provider(),
        responses=[[TextDelta(text="普通模式"), StreamEnd()]],
    )
    conversation = make_conversation()
    agent = Agent(client, registry, "openai")

    await collect_events(agent, conversation)

    schemas = client.tools_passed[0] or []
    assert len(schemas) == 6
    assert PLAN_MODE_PROMPT not in client.system_prompts[0]


async def test_plan_mode_blocks_write_tool(tmp_path):
    target = tmp_path / "blocked.txt"
    registry = create_default_registry(tmp_path)
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "write_file",
                {"file_path": "blocked.txt", "content": "should not be written"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="已拦截"), StreamEnd()],
    ]
    client = ScriptedClient(make_provider(), responses)
    conversation = make_conversation()
    agent = Agent(client, registry, "openai", mode="plan")

    events = await collect_events(agent, conversation)

    result = next(event for event in events if isinstance(event, AgentToolResult))
    assert result.is_error is True
    assert "not allowed in plan mode" in result.output
    assert not target.exists()


async def _run_with_decisions(
    agent: Agent,
    conversation: ConversationManager,
    decisions: list[ApprovalDecision],
) -> list:
    events = []
    index = 0
    async for event in agent.run(conversation):
        events.append(event)
        if isinstance(event, AgentPermissionRequest):
            decision = decisions[index]
            index += 1
            event.future.set_result(decision)
    return events


def _make_permission_agent(tmp_path, responses, mode="default"):
    registry = create_default_registry(tmp_path)
    checker = create_default_checker(
        tmp_path,
        mode=PermissionMode(mode),
        user_rules_path=tmp_path / "user-permissions.yaml",
    )
    client = ScriptedClient(make_provider(), responses)
    agent = Agent(
        client,
        registry,
        "openai",
        mode=mode,
        permission_checker=checker,
    )
    return agent, client, checker


async def test_hitl_allow_once_executes_write_tool(tmp_path):
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "write_file",
                {"file_path": "hello.txt", "content": "hello"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="已写入"), StreamEnd()],
    ]
    agent, _client, _checker = _make_permission_agent(tmp_path, responses)
    conversation = make_conversation("创建文件")

    events = await _run_with_decisions(
        agent,
        conversation,
        [ApprovalDecision(action="allow_once")],
    )

    requests = [
        event for event in events if isinstance(event, AgentPermissionRequest)
    ]
    assert len(requests) == 1
    assert requests[0].tool_name == "write_file"
    assert requests[0].arguments["file_path"] == "hello.txt"
    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "hello"

    result = next(event for event in events if isinstance(event, AgentToolResult))
    assert result.is_error is False
    assert isinstance(events[-1], AgentLoopComplete)
    assert events[-1].stop_reason == "completed"


async def test_hitl_updated_arguments_are_used(tmp_path):
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "write_file",
                {"file_path": "draft.txt", "content": "original"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="已按修改写入"), StreamEnd()],
    ]
    agent, _client, _checker = _make_permission_agent(tmp_path, responses)
    conversation = make_conversation("写草稿")

    await _run_with_decisions(
        agent,
        conversation,
        [
            ApprovalDecision(
                action="allow_once",
                updated_arguments={
                    "file_path": "draft.txt",
                    "content": "edited from mobile",
                },
            )
        ],
    )

    assert (tmp_path / "draft.txt").read_text(encoding="utf-8") == (
        "edited from mobile"
    )


async def test_hitl_updated_arguments_recheck_blocks_outside_write(tmp_path):
    outside = Path(tmp_path.anchor) / "outside-hitl.txt"
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "write_file",
                {"file_path": "inside.txt", "content": "safe"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="已取消越权写入"), StreamEnd()],
    ]
    agent, _client, _checker = _make_permission_agent(tmp_path, responses)
    conversation = make_conversation("写文件")

    events = await _run_with_decisions(
        agent,
        conversation,
        [
            ApprovalDecision(
                action="allow_once",
                updated_arguments={
                    "file_path": str(outside),
                    "content": "escape",
                },
            )
        ],
    )

    result = next(event for event in events if isinstance(event, AgentToolResult))
    assert result.is_error is True
    assert "Permission denied" in result.output
    assert not outside.exists()


async def test_hitl_updated_arguments_recheck_blocks_dangerous_command(tmp_path):
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "run_shell",
                {"command": "echo hello"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="已拦截危险改动"), StreamEnd()],
    ]
    agent, _client, _checker = _make_permission_agent(tmp_path, responses)
    conversation = make_conversation("执行命令")

    events = await _run_with_decisions(
        agent,
        conversation,
        [
            ApprovalDecision(
                action="allow_once",
                updated_arguments={"command": "rm -rf /"},
            )
        ],
    )

    result = next(event for event in events if isinstance(event, AgentToolResult))
    assert result.is_error is True
    assert "Permission denied" in result.output


async def test_hitl_deny_feedback_keeps_loop_running(tmp_path):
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
    agent, client, _checker = _make_permission_agent(tmp_path, responses)
    conversation = make_conversation("改文件")

    events = await _run_with_decisions(
        agent,
        conversation,
        [ApprovalDecision(action="deny", feedback="不要修改这个文件")],
    )

    result = next(event for event in events if isinstance(event, AgentToolResult))
    assert result.is_error is True
    assert "User denied" in result.output
    assert "不要修改这个文件" in result.output
    assert not (tmp_path / "protected.txt").exists()
    assert len(client.calls) == 2
    assert isinstance(events[-1], AgentLoopComplete)
    assert events[-1].stop_reason == "completed"

    tool_result_message = conversation.get_messages()[2]
    assert tool_result_message.tool_results[0].content.endswith(
        "不要修改这个文件"
    )


async def test_hitl_allow_session_skips_second_request(tmp_path):
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "write_file",
                {"file_path": "same.txt", "content": "one"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [
            ToolCallComplete(
                "call_2",
                "write_file",
                {"file_path": "same.txt", "content": "two"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="两次都写入完成"), StreamEnd()],
    ]
    agent, client, checker = _make_permission_agent(tmp_path, responses)
    conversation = make_conversation("连续写两次")

    events = await _run_with_decisions(
        agent,
        conversation,
        [ApprovalDecision(action="allow_session")],
    )

    requests = [
        event for event in events if isinstance(event, AgentPermissionRequest)
    ]
    assert len(requests) == 1
    assert len(client.calls) == 3
    assert (tmp_path / "same.txt").read_text(encoding="utf-8") == "two"
    assert checker.session_allows == [
        {"tool_name": "write_file", "pattern": "same.txt"}
    ]


async def test_structured_prompt_injects_reminder_without_polluting_history(tmp_path):
    registry = create_default_registry(tmp_path)
    memory_store = MemoryStore(
        tmp_path,
        user_memory_dir=tmp_path / "user-memory",
        project_memory_dir=tmp_path / "project-memory",
    )
    memory_store.save(
        name="prefer-concise",
        memory_type="user",
        description="用户偏好简洁回复",
        content="保持简洁。",
    )
    skill_loader = SkillLoader(
        tmp_path,
        user_skills_dir=tmp_path / "user-skills",
        project_skills_dir=tmp_path / "project-skills",
    )
    responses = [
        [
            TextDelta(text="好的"),
            StreamEnd(
                input_tokens=5,
                output_tokens=2,
                cache_read_tokens=3,
                cache_creation_tokens=1,
            ),
        ]
    ]
    client = ScriptedClient(make_provider(), responses)
    conversation = make_conversation("你好")
    agent = Agent(
        client,
        registry,
        "openai",
        work_dir=tmp_path,
        instructions="CUSTOM_INSTRUCTIONS",
        memory_store=memory_store,
        skill_loader=skill_loader,
        use_structured_prompt=True,
    )

    events = await collect_events(agent, conversation)

    stable_prompt = client.system_prompts[0]
    assert "会成长的个人助手" in stable_prompt
    assert "CUSTOM_INSTRUCTIONS" not in stable_prompt

    first_message = client.calls[0][0]
    assert first_message["role"] == "user"
    dynamic = first_message["content"]
    assert "<system-reminder>" in dynamic
    assert "CUSTOM_INSTRUCTIONS" in dynamic
    assert "prefer-concise" in dynamic
    assert "summarize-learnings" in dynamic

    assert all(
        "<system-reminder>" not in message.content
        for message in conversation.get_messages()
    )

    turn = next(event for event in events if isinstance(event, AgentTurnComplete))
    assert (turn.cache_read_tokens, turn.cache_creation_tokens) == (3, 1)
    final = events[-1]
    assert isinstance(final, AgentLoopComplete)
    assert (
        final.total_cache_read_tokens,
        final.total_cache_creation_tokens,
    ) == (3, 1)


async def test_structured_plan_mode_uses_dynamic_plan_reminder(tmp_path):
    registry = create_default_registry(tmp_path)
    responses = [[TextDelta(text="这是计划"), StreamEnd()]]
    client = ScriptedClient(make_provider(), responses)
    conversation = make_conversation("规划一下")
    agent = Agent(
        client,
        registry,
        "openai",
        mode="plan",
        work_dir=tmp_path,
        use_structured_prompt=True,
    )

    await collect_events(agent, conversation)

    assert PLAN_MODE_PROMPT not in client.system_prompts[0]
    messages = client.calls[0]
    assert PLAN_MODE_FULL_REMINDER in messages[0]["content"]
    assert "<system-reminder>" in messages[0]["content"]
    assert sum(1 for message in messages if message["role"] == "user") == 1
    assert messages[-1]["role"] == "user"


async def test_plan_mode_keeps_message_zero_stable_across_turns(tmp_path):
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    registry = create_default_registry(tmp_path)
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "read_file",
                {"file_path": "note.txt"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [
            ToolCallComplete(
                "call_2",
                "read_file",
                {"file_path": "note.txt"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="计划完成"), StreamEnd()],
    ]
    client = ScriptedClient(make_provider(), responses)
    conversation = make_conversation("多轮规划")
    agent = Agent(
        client,
        registry,
        "openai",
        mode="plan",
        work_dir=tmp_path,
        use_structured_prompt=True,
    )

    events = await collect_events(agent, conversation)

    assert isinstance(events[-1], AgentLoopComplete)
    assert len(client.calls) == 3
    first_messages = [call[0] for call in client.calls]
    assert first_messages[0] == first_messages[1] == first_messages[2]
    assert all(
        PLAN_MODE_FULL_REMINDER in call[0]["content"]
        for call in client.calls
    )
    assert all(
        sum(1 for message in call if message["role"] == "user") == 1
        for call in client.calls
    )

    assert client.calls[0][-1]["role"] == "user"
    for call in client.calls[1:]:
        last = call[-1]
        assert last["role"] == "tool"
        assert PLAN_MODE_CONCISE_REMINDER in last["content"]
        assert "<system-reminder>" in last["content"]


# ---------------------------------------------------------------------------
# Step 9A：动态 Skill 白名单与 Hook 生命周期
# ---------------------------------------------------------------------------


def _write_skill(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


async def test_active_skill_whitelist_narrows_next_round_and_blocks(tmp_path):
    user_dir = tmp_path / "user-skills"
    _write_skill(
        user_dir / "demo-skill.md",
        "---\n"
        "name: demo-skill\n"
        "description: 演示白名单技能\n"
        "allowed_tools: [read_file]\n"
        "---\n\n请读取文件。\n",
    )
    loader = SkillLoader(
        tmp_path,
        user_skills_dir=user_dir,
        project_skills_dir=tmp_path / "project-skills",
    )
    registry = create_default_registry(tmp_path)
    active_skills: dict[str, str] = {}
    active_skill_tools: dict[str, tuple[str, ...]] = {}

    def on_activate_skill(skill, rendered: str) -> None:
        active_skills[skill.name] = rendered
        active_skill_tools[skill.name] = skill.allowed_tools

    registry.register(
        LoadSkillTool(
            loader,
            work_dir=tmp_path,
            on_activate_skill=on_activate_skill,
        )
    )

    responses = [
        [
            ToolCallComplete(
                "call_load",
                "load_skill",
                {"name": "demo-skill"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [
            ToolCallComplete(
                "call_write",
                "write_file",
                {"file_path": "blocked.txt", "content": "bad"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="已改用只读方案"), StreamEnd()],
    ]
    client = ScriptedClient(make_provider(), responses)
    conversation = make_conversation("加载技能并写文件")
    agent = Agent(
        client,
        registry,
        "openai",
        skill_loader=loader,
        active_skills=active_skills,
        active_skill_tools=active_skill_tools,
    )

    events = await collect_events(agent, conversation)

    first_round_tools = {
        schema["function"]["name"] for schema in client.tools_passed[0] or []
    }
    second_round_tools = {
        schema["function"]["name"] for schema in client.tools_passed[1] or []
    }
    assert first_round_tools == {
        "read_file",
        "write_file",
        "edit_file",
        "run_shell",
        "glob",
        "grep",
        "load_skill",
    }
    assert second_round_tools == {"read_file", "load_skill"}

    results = [event for event in events if isinstance(event, AgentToolResult)]
    assert len(results) == 2
    assert results[1].is_error is True
    assert "not allowed by active skill whitelist" in results[1].output
    assert not (tmp_path / "blocked.txt").exists()
    assert isinstance(events[-1], AgentLoopComplete)
    assert events[-1].stop_reason == "completed"


async def test_agent_emits_hook_lifecycle_notifications(tmp_path):
    hooks = load_hooks(
        [
            {
                "id": "turn-start",
                "event": "turn_start",
                "action": {"type": "prompt", "message": "TURN_START"},
            },
            {
                "id": "pre-send",
                "event": "pre_send",
                "action": {"type": "prompt", "message": "PRE_SEND"},
            },
            {
                "id": "post-receive",
                "event": "post_receive",
                "action": {"type": "prompt", "message": "POST_RECEIVE"},
            },
            {
                "id": "turn-end",
                "event": "turn_end",
                "action": {"type": "prompt", "message": "TURN_END"},
            },
        ]
    )
    client = ScriptedClient(
        make_provider(),
        [[TextDelta(text="答复"), StreamEnd()]],
    )
    agent = Agent(
        client,
        create_default_registry(tmp_path),
        "openai",
        hook_engine=HookEngine(hooks),
    )

    events = await collect_events(agent, make_conversation("你好"))

    hook_events = [
        event for event in events if isinstance(event, AgentHookNotification)
    ]
    assert [event.hook_id for event in hook_events] == [
        "turn-start",
        "pre-send",
        "post-receive",
        "turn-end",
    ]
    assert all(event.success for event in hook_events)

    first_request = client.calls[0]
    assert "Hook Reminders" in first_request[0]["content"]
    assert "TURN_START" in first_request[0]["content"]
    assert "PRE_SEND" in first_request[0]["content"]


async def test_agent_pre_tool_reject_feeds_error_and_continues(tmp_path):
    hooks = load_hooks(
        [
            {
                "id": "block-shell",
                "event": "pre_tool_use",
                "if": 'tool == "run_shell"',
                "reject": True,
                "action": {"type": "prompt", "message": "命令被拦截"},
            }
        ]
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
        [TextDelta(text="改用只读工具"), StreamEnd()],
    ]
    client = ScriptedClient(make_provider(), responses)
    agent = Agent(
        client,
        create_default_registry(tmp_path),
        "openai",
        hook_engine=HookEngine(hooks),
    )

    events = await collect_events(agent, make_conversation("执行命令"))

    result = next(event for event in events if isinstance(event, AgentToolResult))
    assert result.is_error is True
    assert "Hook rejected (block-shell)" in result.output
    assert "命令被拦截" in result.output

    hook_events = [
        event for event in events if isinstance(event, AgentHookNotification)
    ]
    assert len(hook_events) == 1
    assert hook_events[0].event == "pre_tool_use"
    assert hook_events[0].rejected is True

    assert isinstance(events[-1], AgentLoopComplete)
    assert events[-1].stop_reason == "completed"


async def test_agent_concurrent_tools_all_receive_hooks(tmp_path):
    (tmp_path / "a.txt").write_text("A", encoding="utf-8")
    (tmp_path / "b.txt").write_text("B", encoding="utf-8")
    hooks = load_hooks(
        [
            {
                "id": "pre",
                "event": "pre_tool_use",
                "action": {"type": "prompt", "message": "pre-$TOOL_NAME"},
            },
            {
                "id": "post",
                "event": "post_tool_use",
                "action": {"type": "prompt", "message": "post-$TOOL_NAME"},
            },
        ]
    )
    responses = [
        [
            ToolCallComplete("call_a", "read_file", {"file_path": "a.txt"}),
            ToolCallComplete("call_b", "read_file", {"file_path": "b.txt"}),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="读完"), StreamEnd()],
    ]
    client = ScriptedClient(make_provider(), responses)
    agent = Agent(
        client,
        create_default_registry(tmp_path),
        "openai",
        hook_engine=HookEngine(hooks),
    )

    events = await collect_events(agent, make_conversation("并行读文件"))

    hook_events = [
        event for event in events if isinstance(event, AgentHookNotification)
    ]
    pre_events = [event for event in hook_events if event.event == "pre_tool_use"]
    post_events = [event for event in hook_events if event.event == "post_tool_use"]
    assert len(pre_events) == 2
    assert len(post_events) == 2
    assert all("pre-read_file" in event.output for event in pre_events)
    assert all("post-read_file" in event.output for event in post_events)

    results = [event for event in events if isinstance(event, AgentToolResult)]
    assert [event.tool_id for event in results] == ["call_a", "call_b"]
    assert all(event.is_error is False for event in results)


async def test_agent_post_tool_only_hooks_fire_after_concurrent_gather(tmp_path):
    (tmp_path / "a.txt").write_text("A", encoding="utf-8")
    (tmp_path / "b.txt").write_text("B", encoding="utf-8")
    hooks = load_hooks(
        [
            {
                "id": "post-only",
                "event": "post_tool_use",
                "action": {"type": "prompt", "message": "post-$TOOL_NAME"},
            }
        ]
    )
    responses = [
        [
            ToolCallComplete("call_a", "read_file", {"file_path": "a.txt"}),
            ToolCallComplete("call_b", "read_file", {"file_path": "b.txt"}),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="完成"), StreamEnd()],
    ]
    client = ScriptedClient(make_provider(), responses)
    agent = Agent(
        client,
        create_default_registry(tmp_path),
        "openai",
        hook_engine=HookEngine(hooks),
    )

    events = await collect_events(agent, make_conversation("并行读文件"))

    post_events = [
        event
        for event in events
        if isinstance(event, AgentHookNotification)
        and event.event == "post_tool_use"
    ]
    assert len(post_events) == 2


async def test_agent_permission_request_hook_notification(tmp_path):
    hooks = load_hooks(
        [
            {
                "id": "perm-note",
                "event": "permission_request",
                "action": {"type": "prompt", "message": "需要审批"},
            }
        ]
    )
    responses = [
        [
            ToolCallComplete(
                "call_1",
                "write_file",
                {"file_path": "hello.txt", "content": "hello"},
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="已写入"), StreamEnd()],
    ]
    agent, _client, _checker = _make_permission_agent(tmp_path, responses)
    agent.hook_engine = HookEngine(hooks)
    conversation = make_conversation("创建文件")

    events = await _run_with_decisions(
        agent,
        conversation,
        [ApprovalDecision(action="allow_once")],
    )

    permission_notes = [
        event
        for event in events
        if isinstance(event, AgentHookNotification)
        and event.event == "permission_request"
    ]
    assert len(permission_notes) == 1
    assert permission_notes[0].hook_id == "perm-note"


async def test_turn_end_fires_after_tool_results_in_order(tmp_path):
    (tmp_path / "a.txt").write_text("A", encoding="utf-8")
    hooks = load_hooks(
        [
            {
                "id": "pre",
                "event": "pre_tool_use",
                "action": {"type": "prompt", "message": "pre"},
            },
            {
                "id": "post",
                "event": "post_tool_use",
                "action": {"type": "prompt", "message": "post"},
            },
            {
                "id": "turn-end",
                "event": "turn_end",
                "action": {"type": "prompt", "message": "end"},
            },
        ]
    )
    responses = [
        [
            ToolCallComplete("call_1", "read_file", {"file_path": "a.txt"}),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="完成"), StreamEnd()],
    ]
    client = ScriptedClient(make_provider(), responses)
    conversation = make_conversation("读文件")
    agent = Agent(
        client,
        create_default_registry(tmp_path),
        "openai",
        hook_engine=HookEngine(hooks),
    )

    events = []
    first_turn_end_checked = False
    async for event in agent.run(conversation):
        events.append(event)
        if (
            isinstance(event, AgentHookNotification)
            and event.event == "turn_end"
            and not first_turn_end_checked
        ):
            first_turn_end_checked = True
            assert any(
                message.tool_results
                for message in conversation.get_messages()
            ), "turn_end 必须在工具结果写入历史之后触发"

    hook_events = [
        (event.hook_id, event.event)
        for event in events
        if isinstance(event, AgentHookNotification)
    ]
    assert hook_events[:3] == [
        ("pre", "pre_tool_use"),
        ("post", "post_tool_use"),
        ("turn-end", "turn_end"),
    ]


async def test_parse_error_skips_tool_hooks(tmp_path):
    hooks = load_hooks(
        [
            {
                "id": "pre",
                "event": "pre_tool_use",
                "action": {"type": "prompt", "message": "pre"},
            },
            {
                "id": "post",
                "event": "post_tool_use",
                "action": {"type": "prompt", "message": "post"},
            },
        ]
    )
    responses = [
        [
            ToolCallComplete(
                "bad",
                "read_file",
                {},
                parse_error="bad json",
            ),
            StreamEnd(finish_reason="tool_calls"),
        ],
        [TextDelta(text="完成"), StreamEnd()],
    ]
    client = ScriptedClient(make_provider(), responses)
    agent = Agent(
        client,
        create_default_registry(tmp_path),
        "openai",
        hook_engine=HookEngine(hooks),
    )

    events = await collect_events(agent, make_conversation("坏参数"))

    assert not [
        event
        for event in events
        if isinstance(event, AgentHookNotification)
        and event.event in ("pre_tool_use", "post_tool_use")
    ]


def test_record_recovery_only_for_active_skills(tmp_path):
    recovery = RecoveryState()
    agent = Agent(
        ScriptedClient(make_provider(), []),
        create_default_registry(tmp_path),
        "openai",
        enable_context_compression=True,
        recovery_state=recovery,
    )
    call = ToolCallComplete(
        "call_1",
        "load_skill",
        {"name": "fork-skill"},
    )
    result = ToolResult(output="FORK_SOP")

    agent._record_recovery(call, result, {"name": "fork-skill"})
    assert recovery.snapshot_skills() == []

    agent.active_skills["inline-skill"] = "INLINE_SOP"
    inline_call = ToolCallComplete(
        "call_2",
        "load_skill",
        {"name": "inline-skill"},
    )
    agent._record_recovery(inline_call, result, {"name": "inline-skill"})

    records = recovery.snapshot_skills()
    assert len(records) == 1
    assert records[0].name == "inline-skill"
    assert records[0].body == "INLINE_SOP"


async def test_manual_compact_triggers_compact_hook(tmp_path):
    hooks = load_hooks(
        [
            {
                "id": "compact-note",
                "event": "compact",
                "action": {"type": "prompt", "message": "COMPACTED"},
            }
        ]
    )
    client = ScriptedClient(
        make_provider(),
        [[TextDelta(text="<summary>压缩摘要</summary>"), StreamEnd()]],
    )
    agent = Agent(
        client,
        create_default_registry(tmp_path),
        "openai",
        hook_engine=HookEngine(hooks),
        sessions_dir=tmp_path,
        session_id="manual-compact",
    )
    conversation = ConversationManager()
    for index in range(3):
        conversation.add_user_message(f"u{index}")
        conversation.add_assistant_message(f"a{index}")
    conversation.add_user_message("latest")

    notification = await agent.manual_compact(conversation)

    assert isinstance(notification, AgentCompactNotification)
    hook_events = agent._drain_hook_events()
    assert [event.hook_id for event in hook_events] == ["compact-note"]
    assert agent.hook_engine.consume_prompt_messages() == ["COMPACTED"]


# ---------------------------------------------------------------------------
# Step 10A：ToolSearch 延迟加载与 plan 模式
# ---------------------------------------------------------------------------


class _AgentEmptyParams(BaseModel):
    pass


class _AgentDeferredTool(Tool):
    params_model = _AgentEmptyParams
    should_defer = True

    def __init__(
        self,
        name: str,
        description: str,
        category: str = "read",
    ) -> None:
        super().__init__()
        self.name = name
        self.description = description
        self.category = category

    async def execute(self, params: BaseModel) -> ToolResult:
        return ToolResult(output="pong")


def _agent_schema_names(schemas: list[dict[str, Any]]) -> set[str]:
    return {
        schema.get("function", {}).get("name", schema.get("name", ""))
        for schema in schemas
    }


async def test_tool_search_loads_deferred_schema_next_turn(tmp_path):
    registry = create_default_registry(tmp_path)
    registry.register(
        ToolSearchTool(
            registry,
            protocol_getter=lambda: "openai",
            work_dir=tmp_path,
        )
    )
    registry.register(
        _AgentDeferredTool(
            "mcp__demo__ping",
            "Deferred ping tool for MCP demo",
        )
    )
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
        [TextDelta(text="完成"), StreamEnd()],
    ]
    client = ScriptedClient(make_provider(), responses)
    agent = Agent(
        client,
        registry,
        "openai",
        use_structured_prompt=True,
        work_dir=tmp_path,
    )

    events = await collect_events(agent, make_conversation("调用 ping"))

    first_names = _agent_schema_names(client.tools_passed[0] or [])
    assert "tool_search" in first_names
    assert "mcp__demo__ping" not in first_names

    first_message = client.calls[0][0]["content"]
    assert "## Deferred Tools" in first_message
    assert "mcp__demo__ping" in first_message
    assert '"inputSchema"' not in first_message

    second_names = _agent_schema_names(client.tools_passed[1] or [])
    assert "mcp__demo__ping" in second_names
    assert "## Deferred Tools" not in client.calls[1][0]["content"]

    results = [
        event for event in events if isinstance(event, AgentToolResult)
    ]
    assert "Loaded 1 deferred tool" in results[0].output
    assert "mcp__demo__ping" in results[0].output
    assert results[1].output == "pong"
    assert isinstance(events[-1], AgentLoopComplete)
    assert events[-1].stop_reason == "completed"


def test_plan_mode_reveals_only_discovered_readonly_deferred(tmp_path):
    registry = create_default_registry(tmp_path)
    registry.register(
        _AgentDeferredTool("mcp__demo__read", "Read tool", "read")
    )
    registry.register(
        _AgentDeferredTool(
            "mcp__demo__write",
            "Write tool",
            "command",
        )
    )
    agent = Agent(
        ScriptedClient(make_provider(), []),
        registry,
        "openai",
        work_dir=tmp_path,
    )

    hidden = _agent_schema_names(agent._active_schemas("plan"))
    assert "mcp__demo__read" not in hidden
    assert "mcp__demo__write" not in hidden

    registry.mark_discovered("mcp__demo__read")
    registry.mark_discovered("mcp__demo__write")
    visible = _agent_schema_names(agent._active_schemas("plan"))
    assert "mcp__demo__read" in visible
    assert "mcp__demo__write" not in visible


async def test_agent_injects_subagent_catalog_and_background_notifications(
    tmp_path,
):
    loader = AgentLoader(
        tmp_path,
        user_agents_dir=tmp_path / "u",
        project_agents_dir=tmp_path / "p",
    )
    manager = TaskManager()

    async def background_work() -> str:
        return "后台探索完成摘要"

    manager.spawn(
        background_work,
        agent_id="child-1",
        trace_id="trace-1",
        agent_type="explore",
        description="后台探索",
    )
    await asyncio.sleep(0.05)

    client = ScriptedClient(
        make_provider(),
        [[TextDelta(text="主回复"), StreamEnd()]],
    )
    agent = Agent(
        client,
        create_default_registry(tmp_path),
        "openai",
        use_structured_prompt=True,
        agent_loader=loader,
        task_manager=manager,
        work_dir=tmp_path,
    )
    conversation = make_conversation("你好")

    events = await collect_events(agent, conversation)

    first_message = client.calls[0][0]["content"]
    assert "## Available SubAgents" in first_message
    assert "- explore:" in first_message
    assert "## Background SubAgent Notifications" in first_message
    assert "后台探索完成摘要" in first_message

    subagent_events = [
        event for event in events if isinstance(event, AgentSubAgentEvent)
    ]
    assert len(subagent_events) == 1
    assert subagent_events[0].event_type == "completed"
    assert subagent_events[0].agent_id == "child-1"

    assert [message.role for message in conversation.get_messages()] == [
        "user",
        "assistant",
    ]


async def test_unstructured_prompt_injects_background_notifications(tmp_path):
    manager = TaskManager()

    async def background_work() -> str:
        return "非结构化后台摘要"

    manager.spawn(
        background_work,
        agent_id="child-2",
        trace_id="trace-2",
        agent_type="explore",
        description="后台探索",
    )
    await asyncio.sleep(0.05)

    client = ScriptedClient(
        make_provider(),
        [[TextDelta(text="主回复"), StreamEnd()]],
    )
    agent = Agent(
        client,
        create_default_registry(tmp_path),
        "openai",
        use_structured_prompt=False,
        task_manager=manager,
    )
    conversation = make_conversation("你好")

    events = await collect_events(agent, conversation)

    first_message = client.calls[0][0]["content"]
    assert "<system-reminder>" in first_message
    assert "## Background SubAgent Notifications" in first_message
    assert "非结构化后台摘要" in first_message

    subagent_events = [
        event for event in events if isinstance(event, AgentSubAgentEvent)
    ]
    assert len(subagent_events) == 1
    assert subagent_events[0].event_type == "completed"
    assert subagent_events[0].agent_id == "child-2"
    assert [message.role for message in conversation.get_messages()] == [
        "user",
        "assistant",
    ]

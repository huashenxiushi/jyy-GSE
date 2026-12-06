"""Step 8 上下文压缩：Layer 1 落盘、用量锚点、Layer 2 摘要与信息保留测试。"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from assistant.core.agent import Agent
from assistant.core.client import LLMClient
from assistant.core.config import ProviderConfig
from assistant.core.context import (
    COMPACT_BRIDGE_ACK,
    CompactCircuitBreaker,
    CompactEvent,
    RecoveryState,
    apply_tool_result_budget,
    auto_compact,
    build_compact_messages,
    build_recovery_attachment,
    compute_compact_threshold,
    extract_summary,
    is_spill_readback,
    persist_tool_result,
    spill_dir,
    spill_single_tool_result,
)
from assistant.core.context import manager as context_manager
from assistant.core.conversation import (
    CHARS_PER_TOKEN,
    ConversationManager,
    Message,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    estimate_tokens,
)
from assistant.core.events import (
    AgentLoopComplete,
    StreamEnd,
    StreamEvent,
    TextDelta,
    ToolCallComplete,
    ToolCallStart,
)
from assistant.core.session import SessionManager
from assistant.core.tools.base import Tool, ToolResult
from assistant.core.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------


def make_provider(protocol: str = "openai") -> ProviderConfig:
    return ProviderConfig(
        name="fake",
        protocol=protocol,  # type: ignore[arg-type]
        model="fake-model",
        base_url="https://example.com",
        api_key="fake-key",
    )


class FakeLLMClient(LLMClient):
    """按调用顺序回放文本流或抛出预设异常。"""

    def __init__(
        self,
        provider: ProviderConfig | None = None,
        responses: list[list[StreamEvent]] | None = None,
        errors: list[Exception | None] | None = None,
    ) -> None:
        super().__init__(provider or make_provider())
        self.responses = [list(response) for response in (responses or [])]
        self.errors = list(errors or [])
        self.calls: list[dict[str, Any]] = []

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        index = len(self.calls)
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "system_prompt": system_prompt,
                "tools": tools,
            }
        )
        if index < len(self.errors) and self.errors[index] is not None:
            raise self.errors[index]
        if not self.responses:
            return
        selected = self.responses[min(index, len(self.responses) - 1)]
        for event in selected:
            yield event

    async def aclose(self) -> None:
        return None


def make_long_conversation(
    turns: int = 5,
    chars: int = 2_000,
) -> ConversationManager:
    conversation = ConversationManager()
    for index in range(turns):
        conversation.add_user_message(f"用户问题 {index} " + "a" * chars)
        conversation.add_assistant_message(f"助手回答 {index} " + "b" * chars)
    return conversation


def summary_response(body: str) -> list[StreamEvent]:
    return [
        TextDelta(
            text=f"<analysis>内部草稿不应保留</analysis><summary>{body}</summary>"
        )
    ]


# ---------------------------------------------------------------------------
# Token 估算与用量锚点
# ---------------------------------------------------------------------------


def test_estimate_tokens_counts_all_blocks():
    message = Message(
        role="assistant",
        content="abcd",
        thinking="ef",
        thinking_blocks=(ThinkingBlock("gh"),),
        tool_uses=(ToolUseBlock("id", "tool", {}),),
        tool_results=(ToolResultBlock("id", "tool", "ij"),),
    )
    # 4 + 2 + 2 + (4 + 2) + 2 = 16 字符 → int(16 / 3.5) = 4
    assert estimate_tokens([message]) == 4
    assert estimate_tokens([]) == 0


def test_usage_anchor_anthropic_and_openai_protocols():
    anthropic = ConversationManager()
    anthropic.add_user_message("hi")
    anthropic.record_usage_anchor(
        input_tokens=100,
        output_tokens=20,
        cache_read_tokens=30,
        cache_creation_tokens=10,
        protocol="anthropic",
    )
    assert anthropic.baseline_tokens == 160
    assert anthropic.current_tokens() == 160

    openai = ConversationManager()
    openai.add_user_message("hi")
    openai.record_usage_anchor(
        input_tokens=100,
        output_tokens=20,
        cache_read_tokens=30,
        protocol="openai",
    )
    # OpenAI / DeepSeek 的 prompt_tokens 已含 cached_tokens，绝不重复叠加。
    assert openai.baseline_tokens == 120
    assert openai.current_tokens() == 120


def test_usage_anchor_incremental_and_replace_history():
    conversation = ConversationManager()
    conversation.add_user_message("hi")
    conversation.record_usage_anchor(
        input_tokens=100,
        output_tokens=10,
        protocol="openai",
    )
    conversation.add_assistant_message("reply")
    expected = 110 + int(len("reply") / CHARS_PER_TOKEN)
    assert conversation.current_tokens() == expected

    conversation.replace_history([Message(role="user", content="fresh")])
    assert conversation.baseline_tokens == 0
    assert conversation.anchor_count == 0
    assert conversation.current_tokens() == int(5 / CHARS_PER_TOKEN)


def test_usage_anchor_resets_on_rollback_clear_and_pop():
    conversation = ConversationManager()
    conversation.add_user_message("a")
    conversation.add_assistant_message("b")
    conversation.add_user_message("c")
    conversation.record_usage_anchor(input_tokens=500, protocol="openai")

    conversation.rollback_to(1)
    assert conversation.baseline_tokens == 0
    assert conversation.anchor_count == 0

    conversation.record_usage_anchor(input_tokens=500, protocol="openai")
    conversation.clear()
    assert conversation.baseline_tokens == 0
    assert conversation.anchor_count == 0

    conversation.add_user_message("draft")
    conversation.record_usage_anchor(input_tokens=500, protocol="openai")
    assert conversation.pop_last_if_user() is not None
    assert conversation.baseline_tokens == 0
    assert conversation.anchor_count == 0


# ---------------------------------------------------------------------------
# Layer 1：单条落盘、聚合预算、回读豁免
# ---------------------------------------------------------------------------


def test_single_result_spill_and_preview(tmp_path):
    session_dir = spill_dir(tmp_path, "session-1")
    content = "HEAD" + "x" * 3_000

    preview, spilled = spill_single_tool_result(
        "call_1",
        content,
        session_dir,
        threshold=500,
    )

    assert spilled is True
    file_path = session_dir / "call_1.txt"
    assert file_path.read_text(encoding="utf-8") == content
    assert preview.startswith(context_manager.PERSISTED_TAG)
    assert str(file_path) in preview
    assert "HEAD" in preview

    unchanged, not_spilled = spill_single_tool_result(
        "call_2",
        content,
        session_dir,
        exempt=True,
        threshold=500,
    )
    assert not_spilled is False
    assert unchanged == content


def test_persist_tool_result_sanitizes_ids_against_traversal(tmp_path):
    session_dir = spill_dir(tmp_path, "session-1")
    file_path = persist_tool_result("../../evil/../x", "payload", session_dir)

    assert file_path.parent == session_dir
    assert file_path.name == "evilx.txt"
    assert file_path.read_text(encoding="utf-8") == "payload"

    fallback = persist_tool_result("///", "payload-2", session_dir)
    assert fallback.name == "tool.txt"


def test_spill_single_result_falls_back_to_truncation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    def boom(*args: Any, **kwargs: Any) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(context_manager, "persist_tool_result", boom)
    preview, spilled = spill_single_tool_result(
        "call_1",
        "y" * 1_000,
        tmp_path / "tool-results",
        threshold=100,
    )

    assert spilled is True
    assert preview.startswith("y" * 100)
    assert "[truncated" in preview


def test_aggregate_budget_replaces_only_largest_without_mutating(tmp_path):
    session_dir = spill_dir(tmp_path, "session-1")
    blocks = [
        ToolResultBlock("call_1", "tool_a", "1" * 10_000),
        ToolResultBlock("call_2", "tool_b", "2" * 10_000),
        ToolResultBlock("call_3", "tool_c", "3" * 10_000),
    ]

    result = apply_tool_result_budget(
        blocks,
        session_dir,
        aggregate_limit=25_000,
    )

    assert len(result) == 3
    assert blocks[0].content == "1" * 10_000
    assert blocks[1].content == "2" * 10_000
    assert blocks[2].content == "3" * 10_000
    spilled = [block for block in result if block.content.startswith(context_manager.PERSISTED_TAG)]
    assert len(spilled) == 1
    assert sum(len(block.content) for block in result) <= 25_000
    persisted = session_dir / "call_1.txt"
    assert persisted.read_text(encoding="utf-8") == "1" * 10_000

    exempted = apply_tool_result_budget(
        blocks,
        session_dir,
        exempt_ids={"call_1"},
        aggregate_limit=1_000,
    )
    assert exempted[0].content == "1" * 10_000
    assert exempted[1].content.startswith(context_manager.PERSISTED_TAG)


def test_is_spill_readback_requires_exact_directory(tmp_path):
    session_dir = spill_dir(tmp_path, "session-1")
    session_dir.mkdir(parents=True)
    inside = session_dir / "call_1.txt"
    inside.write_text("data", encoding="utf-8")
    evil_dir = tmp_path / "session-1" / "tool-results-evil"
    evil_dir.mkdir()
    evil = evil_dir / "call_1.txt"
    evil.write_text("data", encoding="utf-8")

    assert is_spill_readback(
        "read_file",
        {"file_path": str(inside)},
        session_dir,
    )
    assert is_spill_readback(
        "read_file",
        {"file_path": "session-1/tool-results/call_1.txt"},
        session_dir,
        work_dir=tmp_path,
    )
    assert not is_spill_readback(
        "read_file",
        {"file_path": str(evil)},
        session_dir,
    )
    assert not is_spill_readback(
        "read_file",
        {"file_path": "session-1/tool-results/call_1.txt"},
        session_dir,
        work_dir=tmp_path / "elsewhere",
    )
    assert not is_spill_readback(
        "grep",
        {"file_path": str(inside)},
        session_dir,
    )


def test_exempted_preview_is_not_wrapped_twice_by_aggregate_budget(tmp_path):
    session_dir = spill_dir(tmp_path, "session-1")
    preview, spilled = spill_single_tool_result(
        "call_preview",
        "p" * 3_000,
        session_dir,
        threshold=500,
    )
    assert spilled is True
    blocks = [
        ToolResultBlock("call_preview", "tool_a", preview),
        ToolResultBlock("call_b", "tool_b", "b" * 5_000),
    ]

    result = apply_tool_result_budget(blocks, session_dir, aggregate_limit=10)

    assert result[0].content == preview
    assert result[0].content.count(context_manager.PERSISTED_TAG) == 1


def test_batch_results_never_nest_persisted_output(tmp_path):
    agent = Agent(
        client=FakeLLMClient(),
        registry=ToolRegistry(),
        protocol="openai",
        work_dir=tmp_path,
        enable_context_compression=True,
        sessions_dir=tmp_path,
        session_id="session-1",
    )
    session_dir = spill_dir(tmp_path, "session-1")
    session_dir.mkdir(parents=True, exist_ok=True)
    readback_file = session_dir / "readback.txt"
    readback_file.write_text("raw", encoding="utf-8")

    blocks = [
        ToolResultBlock("call_big", "big_tool", "a" * 60_000),
        *[
            ToolResultBlock(f"call_mid_{index}", "mid_tool", "b" * 30_000)
            for index in range(5)
        ],
        ToolResultBlock("readback", "read_file", "c" * 300_000),
    ]

    prepared = agent._prepare_tool_results(
        blocks,
        {"readback": {"file_path": str(readback_file)}},
    )

    assert prepared[0].content.startswith(context_manager.PERSISTED_TAG)
    assert prepared[0].content.count(context_manager.PERSISTED_TAG) == 1
    assert prepared[-1].content == "c" * 300_000


def test_adaptive_fence_upgrades_for_tilde_runs():
    assert context_manager._adaptive_fence("plain content") == "~~~~"
    assert context_manager._adaptive_fence("before\n~~~~\nafter") == "~~~~~"
    assert context_manager._adaptive_fence("~~~~~~") == "~~~~~~~"

    state = RecoveryState()
    state.record_file_read("/tmp/fence.md", "code\n~~~~\nmore")
    attachment = build_recovery_attachment(state, None)
    assert "~~~~~\n" in attachment


def test_registry_truncate_flag_keeps_backward_compatibility():
    class HugeParams(BaseModel):
        pass

    class HugeTool(Tool):
        name = "huge"
        description = "returns a huge payload"
        params_model = HugeParams
        category = "read"

        async def execute(self, params: BaseModel) -> ToolResult:
            return ToolResult(output="z" * 40_000)

    registry = ToolRegistry()
    registry.register(HugeTool())

    import asyncio

    default_result = asyncio.run(registry.execute_tool("huge", {}))
    assert "[truncated, total 40000 chars]" in default_result.output
    assert len(default_result.output) < 40_000

    full_result = asyncio.run(registry.execute_tool("huge", {}, truncate=False))
    assert len(full_result.output) == 40_000


# ---------------------------------------------------------------------------
# Layer 2：阈值、熔断、尾部保留与协议合规
# ---------------------------------------------------------------------------


def test_compute_compact_threshold_soft_and_hard():
    assert compute_compact_threshold(128_000, manual=False) == 95_000
    assert compute_compact_threshold(128_000, manual=True) == 105_000


async def test_soft_threshold_circuit_breaker_opens_after_three_failures(tmp_path):
    conversation = make_long_conversation(turns=5)
    conversation.record_usage_anchor(
        input_tokens=100_000,
        protocol="anthropic",
    )
    breaker = CompactCircuitBreaker()
    client = FakeLLMClient(errors=[RuntimeError("boom")] * 4)
    session_dir = tmp_path / "tool-results"

    for _ in range(3):
        result = await auto_compact(
            conversation,
            client,
            128_000,
            session_dir,
            protocol="anthropic",
            breaker=breaker,
        )
        assert isinstance(result, str)
        assert result.startswith("摘要生成失败")

    assert breaker.is_open() is True
    open_result = await auto_compact(
        conversation,
        client,
        128_000,
        session_dir,
        protocol="anthropic",
        breaker=breaker,
    )
    assert isinstance(open_result, str)
    assert "熔断" in open_result
    assert len(client.calls) == 3


async def test_hard_threshold_bypasses_open_breaker_and_resets_on_success(tmp_path):
    conversation = make_long_conversation(turns=5)
    conversation.record_usage_anchor(
        input_tokens=110_000,
        protocol="anthropic",
    )
    breaker = CompactCircuitBreaker()
    for _ in range(3):
        breaker.record_failure()
    assert breaker.is_open() is True

    client = FakeLLMClient(responses=[summary_response("关键事实摘要")])
    result = await auto_compact(
        conversation,
        client,
        128_000,
        tmp_path / "tool-results",
        protocol="anthropic",
        breaker=breaker,
    )

    assert not isinstance(result, str)
    assert result is not None
    assert result.before_tokens == 110_000
    assert result.after_tokens > 0
    assert breaker.is_open() is False
    assert conversation.get_messages()[0].role == "user"
    assert "关键事实摘要" in conversation.get_messages()[0].content


async def test_summary_call_uses_single_user_message_and_no_tools(tmp_path):
    conversation = make_long_conversation(turns=5)
    client = FakeLLMClient(
        responses=[summary_response("结构化摘要内容")]
    )
    result = await auto_compact(
        conversation,
        client,
        8_000,
        tmp_path / "tool-results",
        protocol="openai",
    )

    assert result is not None and not isinstance(result, str)
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["tools"] is None
    assert len(call["messages"]) == 1
    assert call["messages"][0]["role"] == "user"
    assert "<analysis>" in call["system_prompt"]
    assert "Primary Request and Intent" in call["system_prompt"]
    assert "<analysis>" not in result.boundary.summary
    assert result.boundary.summary == "结构化摘要内容"


async def test_manual_compact_allows_small_prefix(tmp_path):
    conversation = ConversationManager()
    conversation.add_user_message("早期问题")
    for index in range(5):
        conversation.add_user_message(f"u{index}")
        conversation.add_assistant_message(f"a{index}")

    client = FakeLLMClient(responses=[summary_response("手动压缩小前缀")])
    result = await auto_compact(
        conversation,
        client,
        128_000,
        tmp_path / "tool-results",
        protocol="openai",
        manual=True,
    )

    assert isinstance(result, CompactEvent)
    assert result.boundary.summary == "手动压缩小前缀"
    assert conversation.get_messages()[0].content.startswith(
        "本次会话延续自之前的对话"
    )

    small = ConversationManager()
    small.add_user_message("早期问题")
    for index in range(5):
        small.add_user_message(f"u{index}")
        small.add_assistant_message(f"a{index}")
    auto_client = FakeLLMClient(responses=[summary_response("不应触发")])
    auto_result = await auto_compact(
        small,
        auto_client,
        8_000,
        tmp_path / "tool-results-auto",
        protocol="openai",
        manual=False,
    )
    assert auto_result is None
    assert auto_client.calls == []


async def test_prompt_too_long_drops_oldest_turn_groups_and_retries(tmp_path):
    conversation = ConversationManager()
    for index in range(6):
        marker = "OLDEST_FACT" if index == 0 else f"FACT_{index}"
        conversation.add_user_message(f"{marker} " + "u" * 2_000)
        conversation.add_assistant_message(f"ANSWER_{index} " + "a" * 2_000)

    client = FakeLLMClient(
        responses=[summary_response("重试后摘要")],
        errors=[RuntimeError("Error code: 400 - prompt is too long")],
    )
    result = await auto_compact(
        conversation,
        client,
        8_000,
        tmp_path / "tool-results",
        protocol="openai",
    )

    assert result is not None and not isinstance(result, str)
    assert len(client.calls) == 2
    second_transcript = client.calls[1]["messages"][0]["content"]
    assert "OLDEST_FACT" not in second_transcript
    assert "FACT_1" in second_transcript


def test_extract_summary_strips_analysis_and_handles_missing_tags():
    llm_output = (
        "<analysis>思考草稿</analysis>\n"
        "<summary>正式摘要</summary>"
    )
    assert extract_summary(llm_output) == "正式摘要"
    assert extract_summary("<analysis>只有草稿</analysis>") == ""


def test_keep_start_alignment_never_splits_tool_pair():
    messages = [
        Message(role="user", content="u0"),
        Message(
            role="assistant",
            content="",
            tool_uses=(ToolUseBlock("tool_1", "read_file", {}),),
        ),
        Message(
            role="user",
            tool_results=(ToolResultBlock("tool_1", "read_file", "content"),),
        ),
        Message(role="assistant", content="done"),
        Message(role="user", content="recent"),
        Message(role="assistant", content="ok"),
        Message(role="user", content="latest"),
    ]

    keep_start = context_manager._compute_keep_start_index(messages)

    assert keep_start == 1
    assert messages[keep_start].role == "assistant"
    assert messages[keep_start].tool_uses


def test_build_compact_messages_inserts_bridge_when_tail_starts_with_user():
    summary_content = "压缩摘要正文"
    keep_tail = [
        Message(role="user", content="近期用户消息"),
        Message(role="assistant", content="近期助手消息"),
    ]

    rebuilt = build_compact_messages(summary_content, keep_tail)

    assert [message.role for message in rebuilt] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert rebuilt[0].content == summary_content
    assert rebuilt[1].content == COMPACT_BRIDGE_ACK

    conversation = ConversationManager()
    conversation.replace_history(rebuilt)
    for protocol in ("openai", "anthropic"):
        api_messages = conversation.to_api_messages(protocol)
        roles = [message["role"] for message in api_messages]
        assert roles == ["user", "assistant", "user", "assistant"]

    no_bridge = build_compact_messages(
        summary_content,
        [Message(role="assistant", content="tail")],
    )
    assert [message.role for message in no_bridge] == ["user", "assistant"]


def test_recovery_attachment_supports_both_tool_schemas():
    state = RecoveryState()
    for index in range(7):
        state.record_file_read(f"/tmp/file_{index}.py", f"content_{index}")
        time.sleep(0.001)
    state.record_skill_invocation("systematic-debugging", "SOP: reproduce first")

    attachment = build_recovery_attachment(
        state,
        [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file.\nMore details.",
                },
            },
            {"name": "grep", "description": "Search text."},
        ],
    )

    assert attachment.count("### /tmp/file_") == 5
    assert "/tmp/file_6.py" in attachment
    assert "/tmp/file_0.py" not in attachment
    assert "systematic-debugging" in attachment
    assert "SOP: reproduce first" in attachment
    assert "- read_file — Read a file." in attachment
    assert "- grep — Search text." in attachment
    assert "以上恢复上下文是重建的" in attachment


# ---------------------------------------------------------------------------
# 端到端信息保留
# ---------------------------------------------------------------------------


async def test_information_retention_after_auto_compact(tmp_path):
    conversation = ConversationManager()
    filler = "。" + "背景" * 4_000

    conversation.add_user_message(
        "请修复 /project/src/auth.py 里的 ERR_4551 报错。"
        "另外请记住：回复不要用感叹号。" + filler
    )
    conversation.add_assistant_message(
        "",
        tool_uses=(
            ToolUseBlock(
                "call_read",
                "read_file",
                {"file_path": "/project/src/auth.py"},
            ),
        ),
    )
    conversation.add_tool_results_message(
        [
            ToolResultBlock(
                "call_read",
                "read_file",
                "def login():\n    raise RuntimeError('ERR_4551')\n" + filler,
            )
        ]
    )
    conversation.add_assistant_message("已定位 ERR_4551 的根因。" + filler)
    conversation.add_user_message("继续修复并保持简洁。" + filler)
    conversation.add_assistant_message("修复方案如下。" + filler)
    conversation.add_user_message("RECENT_TAIL_MARKER 请继续")
    conversation.add_assistant_message("RECENT_TAIL_ANSWER")

    summary_body = (
        "1. Primary Request and Intent: 修复 /project/src/auth.py 的 ERR_4551；"
        "用户偏好：回复不要用感叹号。\n"
        "4. Errors and Fixes: ERR_4551 已定位并修复。"
    )
    client = FakeLLMClient(responses=[summary_response(summary_body)])
    recovery = RecoveryState()
    recovery.record_file_read(
        "/project/src/auth.py",
        "def login():\n    raise RuntimeError('ERR_4551')",
    )
    recovery.record_skill_invocation(
        "systematic-debugging",
        "SOP: 先复现，再插桩，最后最小修复。",
    )
    transcript_path = str(tmp_path / "session.jsonl")

    result = await auto_compact(
        conversation,
        client,
        8_000,
        spill_dir(tmp_path, "session-1"),
        protocol="openai",
        recovery=recovery,
        tool_schemas=[
            {
                "type": "function",
                "function": {"name": "read_file", "description": "Read a file."},
            }
        ],
        transcript_path=transcript_path,
    )

    assert result is not None and not isinstance(result, str)
    rebuilt = conversation.get_messages()
    first = rebuilt[0].content
    assert "ERR_4551" in first
    assert "/project/src/auth.py" in first
    assert "回复不要用感叹号" in first
    assert "## 最近读过的文件" in first
    assert "def login():" in first
    assert "## 已激活的技能" in first
    assert "systematic-debugging" in first
    assert "SOP: 先复现，再插桩，最后最小修复。" in first
    assert "## 可用工具" in first
    assert "- read_file — Read a file." in first
    assert transcript_path in first
    assert "以上恢复上下文是重建的" in first

    assert any(
        "RECENT_TAIL_MARKER" in message.content for message in rebuilt[1:]
    )
    assert result.boundary.keep
    assert result.boundary.summary_content == first


# ---------------------------------------------------------------------------
# JSONL compact_boundary 持久化与恢复
# ---------------------------------------------------------------------------


def test_session_compact_boundary_roundtrip_keeps_audit_log(tmp_path):
    manager = SessionManager(tmp_path / "sessions")
    session = manager.create_session()
    session.append_message(Message(role="user", content="最早的问题"))
    session.append_message(Message(role="assistant", content="最早的回答"))

    keep = (
        Message(role="user", content="保留的用户消息"),
        Message(role="assistant", content="保留的答复"),
    )
    session.append_compact_boundary(
        "早期摘要",
        list(keep),
        summary_content="压缩摘要正文",
    )
    session.append_message(Message(role="assistant", content="边界后的新答复"))

    loaded = session.load_messages()
    assert [message.role for message in loaded] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "assistant",
    ]
    assert loaded[0].content == "压缩摘要正文"
    assert loaded[1].content == COMPACT_BRIDGE_ACK
    assert loaded[2].content == "保留的用户消息"
    assert loaded[4].content == "边界后的新答复"

    raw = session.path.read_text(encoding="utf-8")
    assert "最早的问题" in raw
    assert '"compact_boundary"' in raw
    assert len([line for line in raw.splitlines() if line.strip()]) == 4

    summaries = manager.list_sessions()
    assert summaries[0].title == "最早的问题"
    assert summaries[0].message_count == 3


def test_session_load_uses_only_last_compact_boundary(tmp_path):
    manager = SessionManager(tmp_path / "sessions")
    session = manager.create_session()
    session.append_message(Message(role="user", content="第一问"))
    session.append_message(Message(role="assistant", content="第一答"))
    session.append_compact_boundary(
        "第一次摘要",
        [Message(role="assistant", content="第一次保留")],
        summary_content="第一次压缩正文",
    )
    session.append_message(Message(role="user", content="边界后的问题"))
    session.append_compact_boundary(
        "第二次摘要",
        [Message(role="user", content="第二次保留")],
        summary_content="第二次压缩正文",
    )
    session.append_message(Message(role="assistant", content="第二次后的答复"))

    loaded = session.load_messages()
    assert [message.role for message in loaded] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert loaded[0].content == "第二次压缩正文"
    assert loaded[1].content == COMPACT_BRIDGE_ACK
    assert loaded[2].content == "第二次保留"
    assert loaded[3].content == "第二次后的答复"

    raw = session.path.read_text(encoding="utf-8")
    assert "第一问" in raw
    assert "第一次摘要" in raw


def test_session_boundary_without_summary_content_falls_back(tmp_path):
    manager = SessionManager(tmp_path / "sessions")
    session = manager.create_session()
    session.append_message(Message(role="user", content="原问题"))
    session.append_compact_boundary("兜底摘要", [])

    loaded = session.load_messages()
    assert len(loaded) == 1
    assert loaded[0].role == "user"
    assert "兜底摘要" in loaded[0].content


# ---------------------------------------------------------------------------
# Agent / Registry 集成
# ---------------------------------------------------------------------------


class BigToolParams(BaseModel):
    pass


class BigTool(Tool):
    name = "big_tool"
    description = "返回超大输出用于测试 Layer 1"
    params_model = BigToolParams
    category = "read"
    is_concurrency_safe = True

    async def execute(self, params: BaseModel) -> ToolResult:
        return ToolResult(output="y" * 60_000)


def make_big_tool_client() -> FakeLLMClient:
    return FakeLLMClient(
        responses=[
            [
                ToolCallStart(tool_id="call_1", tool_name="big_tool"),
                ToolCallComplete(
                    tool_id="call_1",
                    tool_name="big_tool",
                    arguments={},
                ),
                StreamEnd(
                    input_tokens=10,
                    output_tokens=2,
                    finish_reason="tool_calls",
                ),
            ],
            [TextDelta(text="完成"), StreamEnd(input_tokens=5, output_tokens=1)],
        ]
    )


async def _run_agent(agent: Agent, conversation: ConversationManager) -> list[Any]:
    return [event async for event in agent.run(conversation)]


def test_agent_context_compression_spills_large_tool_result(tmp_path):
    import asyncio

    registry = ToolRegistry()
    registry.register(BigTool(work_dir=tmp_path))
    conversation = ConversationManager()
    conversation.add_user_message("跑一下大输出工具")
    agent = Agent(
        client=make_big_tool_client(),
        registry=registry,
        protocol="openai",
        work_dir=tmp_path,
        enable_context_compression=True,
        sessions_dir=tmp_path,
        session_id="session-1",
    )

    events = asyncio.run(_run_agent(agent, conversation))

    assert not any(
        event.__class__.__name__ == "AgentError" for event in events
    )
    tool_results = [
        message.tool_results
        for message in conversation.get_messages()
        if message.tool_results
    ]
    assert len(tool_results) == 1
    content = tool_results[0][0].content
    assert content.startswith(context_manager.PERSISTED_TAG)
    persisted = tmp_path / "session-1" / "tool-results" / "call_1.txt"
    assert persisted.read_text(encoding="utf-8") == "y" * 60_000
    loop_event = events[-1]
    assert isinstance(loop_event, AgentLoopComplete)
    assert loop_event.stop_reason == "completed"


def test_agent_without_compression_keeps_registry_truncation(tmp_path):
    import asyncio

    registry = ToolRegistry()
    registry.register(BigTool(work_dir=tmp_path))
    conversation = ConversationManager()
    conversation.add_user_message("跑一下大输出工具")
    agent = Agent(
        client=make_big_tool_client(),
        registry=registry,
        protocol="openai",
        work_dir=tmp_path,
    )

    asyncio.run(_run_agent(agent, conversation))

    tool_results = [
        message.tool_results
        for message in conversation.get_messages()
        if message.tool_results
    ]
    content = tool_results[0][0].content
    assert "[truncated, total 60000 chars]" in content
    assert not content.startswith(context_manager.PERSISTED_TAG)

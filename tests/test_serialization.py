"""双协议序列化与工具配对测试。"""

from __future__ import annotations

from assistant.core.conversation import (
    Message,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from assistant.core.serialization import (
    build_anthropic_messages,
    build_messages,
    build_openai_messages,
    ensure_tool_pairing,
)


def _assistant_with_tool(
    content: str = "我来读取",
    thinking: str = "先看文件",
    signature: str = "",
) -> Message:
    return Message(
        role="assistant",
        content=content,
        thinking=thinking,
        thinking_blocks=(ThinkingBlock(thinking=thinking, signature=signature),),
        tool_uses=(
            ToolUseBlock(
                tool_use_id="call_1",
                tool_name="read_file",
                arguments={"file_path": "a.txt"},
            ),
        ),
    )


def _tool_result_user(content: str = "文件内容") -> Message:
    return Message(
        role="user",
        tool_results=(
            ToolResultBlock(
                tool_use_id="call_1",
                tool_name="read_file",
                content=content,
            ),
        ),
    )


def test_openai_plain_messages_unchanged():
    messages = [
        Message(role="user", content="hi"),
        Message(role="assistant", content="hello"),
    ]
    assert build_openai_messages(messages) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_openai_tool_use_and_tool_result_with_reasoning():
    serialized = build_openai_messages([_assistant_with_tool(), _tool_result_user()])

    assert serialized[0] == {
        "role": "assistant",
        "content": "我来读取",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{"file_path": "a.txt"}',
                },
            }
        ],
        "reasoning_content": "先看文件",
    }
    assert serialized[1] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "文件内容",
    }


def test_openai_assistant_tool_message_without_text_uses_null_content():
    message = Message(
        role="assistant",
        tool_uses=(ToolUseBlock("call_1", "read_file", {"file_path": "a.txt"}),),
    )
    serialized = build_openai_messages([message])
    assert serialized[0]["content"] is None


def test_anthropic_thinking_tool_use_and_tool_result():
    serialized = build_anthropic_messages(
        [_assistant_with_tool(signature="sig-1"), _tool_result_user()]
    )

    assert serialized[0] == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "先看文件", "signature": "sig-1"},
            {"type": "text", "text": "我来读取"},
            {
                "type": "tool_use",
                "id": "call_1",
                "name": "read_file",
                "input": {"file_path": "a.txt"},
            },
        ],
    }
    assert serialized[1] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": "文件内容",
                "is_error": False,
            }
        ],
    }


def test_anthropic_omits_empty_signature_thinking_block():
    message = Message(
        role="assistant",
        content="答案",
        thinking_blocks=(ThinkingBlock(thinking="无签名思考", signature=""),),
    )
    assert build_anthropic_messages([message]) == [
        {"role": "assistant", "content": [{"type": "text", "text": "答案"}]}
    ]


def test_anthropic_empty_assistant_blocks_fall_back_to_empty_text():
    message = Message(
        role="assistant",
        content="",
        thinking_blocks=(ThinkingBlock(thinking="无签名思考", signature=""),),
    )
    assert build_anthropic_messages([message]) == [
        {"role": "assistant", "content": [{"type": "text", "text": ""}]}
    ]


def test_ensure_tool_pairing_adds_synthetic_result_for_dangling_tool_use():
    assistant = Message(
        role="assistant",
        tool_uses=(ToolUseBlock("call_1", "read_file", {"file_path": "a.txt"}),),
    )
    repaired = ensure_tool_pairing([assistant])

    assert len(repaired) == 2
    assert repaired[0] is assistant
    assert repaired[1].role == "user"
    result = repaired[1].tool_results[0]
    assert result.tool_use_id == "call_1"
    assert result.is_error is True
    assert "interrupted" in result.content


def test_ensure_tool_pairing_inserts_user_before_next_assistant():
    assistant = Message(
        role="assistant",
        tool_uses=(ToolUseBlock("call_1", "read_file", {"file_path": "a.txt"}),),
    )
    next_assistant = Message(role="assistant", content="继续")
    repaired = ensure_tool_pairing([assistant, next_assistant])

    assert [message.role for message in repaired] == ["assistant", "user", "assistant"]
    assert repaired[1].tool_results[0].tool_use_id == "call_1"


def test_ensure_tool_pairing_appends_missing_results_to_existing_user_message():
    assistant = Message(
        role="assistant",
        tool_uses=(
            ToolUseBlock("call_1", "read_file", {}),
            ToolUseBlock("call_2", "glob", {}),
        ),
    )
    partial_user = Message(
        role="user",
        content="补充说明",
        tool_results=(ToolResultBlock("call_1", "read_file", "ok"),),
    )
    repaired = ensure_tool_pairing([assistant, partial_user])

    assert len(repaired) == 2
    assert repaired[1].content == "补充说明"
    assert {result.tool_use_id for result in repaired[1].tool_results} == {
        "call_1",
        "call_2",
    }
    assert repaired[1].tool_results[1].is_error is True


def test_ensure_tool_pairing_keeps_complete_pair_unchanged():
    assistant = _assistant_with_tool()
    result_user = _tool_result_user()
    repaired = ensure_tool_pairing([assistant, result_user])
    assert repaired == [assistant, result_user]


def test_build_messages_repairs_pairing_and_dispatches_protocol():
    assistant = Message(
        role="assistant",
        tool_uses=(ToolUseBlock("call_1", "read_file", {"file_path": "a.txt"}),),
    )
    openai_messages = build_messages([assistant], "openai")
    assert openai_messages[1]["role"] == "tool"
    assert openai_messages[1]["tool_call_id"] == "call_1"
    assert "[Tool call interrupted before completion]" in openai_messages[1]["content"]

    anthropic_messages = build_messages([assistant], "anthropic")
    assert anthropic_messages[1]["role"] == "user"
    assert anthropic_messages[1]["content"][0]["type"] == "tool_result"

"""JSONL 会话持久化、容错恢复与 SessionManager 单元测试。"""

from __future__ import annotations

import json
import re
import time

import pytest

from assistant.core.conversation import (
    ConversationManager,
    Message,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from assistant.core.session import (
    SessionManager,
    generate_session_id,
    record_to_message,
)


def make_manager(tmp_path) -> SessionManager:
    return SessionManager(tmp_path / "sessions")


def test_generate_session_id_format():
    session_id = generate_session_id()
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{4}", session_id)


def test_create_session_creates_file_immediately(tmp_path):
    manager = make_manager(tmp_path)
    session = manager.create_session()

    assert session.path.is_file()
    assert session.path.parent == tmp_path / "sessions"
    summaries = manager.list_sessions()
    assert [summary.session_id for summary in summaries] == [session.session_id]
    assert summaries[0].title == "新会话"
    assert summaries[0].message_count == 0


def test_append_and_load_roundtrip_preserves_tool_blocks(tmp_path):
    manager = make_manager(tmp_path)
    session = manager.create_session()

    conversation = ConversationManager()
    conversation.add_user_message("你好")
    conversation.add_assistant_message(
        "",
        thinking="先查一下",
        tool_uses=[ToolUseBlock("tool_1", "read_file", {"file_path": "a.txt"})],
        thinking_blocks=[ThinkingBlock(thinking="先查一下", signature="secret-signature")],
    )
    conversation.add_tool_results_message(
        [ToolResultBlock("tool_1", "read_file", "文件内容", is_error=False)]
    )
    conversation.add_assistant_message("完成")

    for message in conversation.get_messages():
        session.append_message(message)

    loaded = session.load_messages()
    assert [message.role for message in loaded] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert loaded[0].content == "你好"
    assert loaded[1].thinking == "先查一下"
    assert loaded[1].thinking_blocks == ()
    assert loaded[1].tool_uses == (
        ToolUseBlock("tool_1", "read_file", {"file_path": "a.txt"}),
    )
    assert loaded[2].tool_results == (
        ToolResultBlock("tool_1", "read_file", "文件内容", is_error=False),
    )
    assert loaded[3].content == "完成"

    raw = session.path.read_text(encoding="utf-8")
    assert "secret-signature" not in raw
    assert '"signature"' not in raw


def test_load_skips_corrupted_and_invalid_lines(tmp_path):
    manager = make_manager(tmp_path)
    session = manager.create_session()
    session.append_message(Message(role="user", content="合法消息"))

    with session.path.open("a", encoding="utf-8") as handle:
        handle.write('{"role": "user", "content": "被截断\n')
        handle.write("[1, 2, 3]\n")
        handle.write(
            json.dumps({"role": "system", "content": "非法角色", "ts": 1.0}) + "\n"
        )
        handle.write(json.dumps({"role": "assistant", "content": "缺少 ts"}) + "\n")

    loaded = session.load_messages()
    assert [message.content for message in loaded] == ["合法消息"]


def test_record_to_message_rejects_non_dict_and_bad_tool_fields():
    assert record_to_message("null") is None
    assert record_to_message('"text"') is None
    assert (
        record_to_message(
            json.dumps(
                {
                    "role": "assistant",
                    "content": "",
                    "ts": 1.0,
                    "tool_uses": [{"tool_use_id": "x", "tool_name": "y", "arguments": []}],
                }
            )
        )
        is None
    )


def test_list_sessions_computes_title_count_and_order(tmp_path):
    manager = make_manager(tmp_path)
    older = manager.create_session()
    older.append_message(
        Message(role="user", content="这是第一条很长很长很长的用户消息，用来验证标题截断")
    )
    older.append_message(Message(role="assistant", content="答复"))

    time.sleep(0.02)
    newer = manager.create_session()

    summaries = manager.list_sessions()
    assert [summary.session_id for summary in summaries] == [
        newer.session_id,
        older.session_id,
    ]

    older_summary = summaries[1]
    assert older_summary.title == "这是第一条很长很长很长的用户消息，用来验证标题截断"[:40]
    assert older_summary.message_count == 2
    assert older_summary.created_at <= older_summary.updated_at
    assert summaries[0].title == "新会话"


def test_get_session_blocks_path_traversal(tmp_path):
    manager = make_manager(tmp_path)
    manager.create_session()

    assert manager.get_session("../escape") is None
    assert manager.get_session("..\\escape") is None
    assert manager.get_session("nested/id") is None
    assert manager.get_session("") is None


def test_delete_session_removes_file(tmp_path):
    manager = make_manager(tmp_path)
    session = manager.create_session()

    assert manager.delete_session(session.session_id) is True
    assert not session.path.exists()
    assert manager.delete_session(session.session_id) is False


def test_load_into_conversation_restores_without_rewriting_file(tmp_path):
    manager = make_manager(tmp_path)
    session = manager.create_session()

    conversation = ConversationManager()
    conversation.add_user_message("第一问")
    conversation.add_assistant_message(
        "",
        tool_uses=[ToolUseBlock("tool_1", "glob", {"pattern": "*.py"})],
    )
    conversation.add_tool_results_message(
        [ToolResultBlock("tool_1", "glob", "a.py", is_error=False)]
    )
    conversation.add_assistant_message("第一答")
    for message in conversation.get_messages():
        session.append_message(message)

    before = session.path.read_text(encoding="utf-8")
    restored = ConversationManager()
    loaded_session = manager.load_into_conversation(
        session.session_id,
        restored,
    )

    assert loaded_session.session_id == session.session_id
    assert [message.role for message in restored.get_messages()] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert restored.get_messages()[1].tool_uses[0].tool_use_id == "tool_1"
    assert restored.get_messages()[2].tool_results[0].content == "a.py"
    assert restored.get_messages()[3].content == "第一答"
    assert session.path.read_text(encoding="utf-8") == before


def test_load_into_conversation_raises_for_missing_session(tmp_path):
    manager = make_manager(tmp_path)
    with pytest.raises(FileNotFoundError):
        manager.load_into_conversation("20260101-000000-dead", ConversationManager())


def test_clear_truncates_session_file(tmp_path):
    manager = make_manager(tmp_path)
    session = manager.create_session()
    session.append_message(Message(role="user", content="要清空"))

    session.clear()

    assert session.path.read_text(encoding="utf-8") == ""
    assert session.load_messages() == []

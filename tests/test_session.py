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


def test_projects_crud_and_local_directory_validation(tmp_path):
    manager = make_manager(tmp_path)
    repo_a = tmp_path / "repo_alpha"
    repo_a.mkdir()
    repo_b = tmp_path / "repo_beta"
    repo_b.mkdir()

    proj_a = manager.create_project(name="项目A", path=str(repo_a))
    assert proj_a.name == "项目A"
    assert proj_a.path == str(repo_a.resolve())

    # 仅填本地目录时自动取目录名作为项目名
    proj_b = manager.create_project(path=str(repo_b))
    assert proj_b.name == "repo_beta"
    assert proj_b.path == str(repo_b.resolve())

    # 纯逻辑分组（不绑定本地目录）也允许
    proj_logical = manager.create_project(name="纯分组")
    assert proj_logical.path == ""

    # 非法路径或空名称报错
    with pytest.raises(ValueError, match="本地目录不存在"):
        manager.create_project(name="坏路径", path=str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="项目名称不能为空"):
        manager.create_project(name="   ", path="")

    assert [p.project_id for p in manager.list_projects()] == [
        proj_a.project_id,
        proj_b.project_id,
        proj_logical.project_id,
    ]
    assert manager.get_project(proj_a.project_id) == proj_a

    # 在项目A下创建会话并删除项目A：会话记录保留且回到「最近」
    session = manager.create_session(project_id=proj_a.project_id)
    session.append_message(Message(role="user", content="保留这条消息"))
    assert manager.get_session_meta(session.session_id)["project_id"] == proj_a.project_id

    assert manager.delete_project(proj_a.project_id) is True
    assert manager.delete_project(proj_a.project_id) is False
    assert manager.get_project(proj_a.project_id) is None
    assert manager.get_session_meta(session.session_id)["project_id"] is None
    assert session.path.is_file()
    assert [m.content for m in session.load_messages()] == ["保留这条消息"]


def test_session_meta_pin_assign_and_delete_cleanup(tmp_path):
    manager = make_manager(tmp_path)
    proj = manager.create_project(name="工作区")
    session = manager.create_session()

    updated = manager.update_session_meta(
        session.session_id,
        pinned=True,
        project_id=proj.project_id,
    )
    assert updated == {"pinned": True, "project_id": proj.project_id}

    summaries = manager.list_sessions()
    assert summaries[0].pinned is True
    assert summaries[0].project_id == proj.project_id

    # 取消置顶与移出项目
    cleared = manager.update_session_meta(
        session.session_id,
        pinned=False,
        project_id=None,
    )
    assert cleared == {"pinned": False, "project_id": None}

    with pytest.raises(FileNotFoundError):
        manager.update_session_meta("20260101-000000-dead", pinned=True)
    with pytest.raises(ValueError, match="项目不存在"):
        manager.update_session_meta(session.session_id, project_id="proj-missing")

    # 删除会话同时清理 _meta.json 中的对应条目
    manager.update_session_meta(session.session_id, pinned=True)
    assert manager.delete_session(session.session_id) is True
    meta_raw = json.loads((tmp_path / "sessions" / "_meta.json").read_text(encoding="utf-8"))
    assert session.session_id not in meta_raw["sessions"]


def test_pop_last_turn_handles_tools_and_compact_boundary(tmp_path):
    manager = make_manager(tmp_path)
    session = manager.create_session()
    conversation = ConversationManager()

    # 第 1 轮普通对话
    u1 = conversation.add_user_message("第一问")
    a1 = conversation.add_assistant_message("第一答")
    # 第 2 轮含工具调用的多步对话
    u2 = conversation.add_user_message("第二问")
    a2_tool = conversation.add_assistant_message(
        "",
        tool_uses=[ToolUseBlock("t1", "read_file", {"file_path": "a.txt"})],
    )
    tr2 = conversation.add_tool_results_message(
        [ToolResultBlock("t1", "read_file", "内容", is_error=False)]
    )
    a2_final = conversation.add_assistant_message("第二答")

    for msg in (u1, a1, u2, a2_tool, tr2, a2_final):
        session.append_message(msg)

    # 内存与磁盘都应整轮弹出第 2 轮（含 tool_use 和 tool_result）
    assert conversation.pop_last_turn() == "第二问"
    assert [m.content for m in conversation.get_messages()] == ["第一问", "第一答"]

    assert session.pop_last_turn() == "第二问"
    assert [m.content for m in session.load_messages()] == ["第一问", "第一答"]

    # 再撤第 1 轮后变空，继续撤返回 None
    assert session.pop_last_turn() == "第一问"
    assert session.load_messages() == []
    assert session.pop_last_turn() is None

    # 压缩边界保护：可撤销边界之后的新轮次，但不越过边界破坏摘要
    session.append_compact_boundary("早期摘要", [], "摘要正文")
    session.append_message(Message(role="user", content="压缩后提问"))
    session.append_message(Message(role="assistant", content="压缩后回答"))

    assert session.pop_last_turn() == "压缩后提问"
    assert session.pop_last_turn() is None
    loaded = session.load_messages()
    assert len(loaded) == 1
    assert loaded[0].content == "摘要正文"

"""对话历史管理测试。"""

from __future__ import annotations

import pytest

from assistant.core.conversation import ConversationManager, Message


def test_add_multiple_turns_and_export_formats():
    conversation = ConversationManager()

    conversation.add_user_message("你好")
    conversation.add_assistant_message("你好，有什么可以帮你？", thinking="先礼貌问候")
    conversation.add_user_message("讲个笑话")
    conversation.add_assistant_message("好的，从前有座山。")

    assert conversation.message_count == 4
    assert conversation.to_api_messages() == [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好，有什么可以帮你？"},
        {"role": "user", "content": "讲个笑话"},
        {"role": "assistant", "content": "好的，从前有座山。"},
    ]
    assert conversation.to_public_history() == [
        {"role": "user", "content": "你好", "thinking": None},
        {
            "role": "assistant",
            "content": "你好，有什么可以帮你？",
            "thinking": "先礼貌问候",
        },
        {"role": "user", "content": "讲个笑话", "thinking": None},
        {"role": "assistant", "content": "好的，从前有座山。", "thinking": None},
    ]


def test_get_messages_returns_copy():
    conversation = ConversationManager()
    conversation.add_user_message("第一条")

    snapshot = conversation.get_messages()
    snapshot.clear()

    assert conversation.message_count == 1
    assert conversation.get_messages() == [Message(role="user", content="第一条")]


def test_pop_last_if_user_rolls_back_unfinished_turn():
    conversation = ConversationManager()
    conversation.add_user_message("还没回复的消息")

    removed = conversation.pop_last_if_user()

    assert removed == Message(role="user", content="还没回复的消息")
    assert conversation.message_count == 0


def test_pop_last_if_user_keeps_completed_assistant_turn():
    conversation = ConversationManager()
    conversation.add_user_message("你好")
    conversation.add_assistant_message("你好呀")

    assert conversation.pop_last_if_user() is None
    assert conversation.message_count == 2


def test_clear_removes_all_messages():
    conversation = ConversationManager()
    conversation.add_user_message("你好")
    conversation.add_assistant_message("你好呀")

    conversation.clear()

    assert conversation.message_count == 0
    assert conversation.to_api_messages() == []


@pytest.mark.parametrize("content", ["", "   ", "\n\t "])
def test_empty_user_message_raises(content):
    conversation = ConversationManager()
    with pytest.raises(ValueError):
        conversation.add_user_message(content)

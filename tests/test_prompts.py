"""结构化提示词与动态上下文测试。"""

from __future__ import annotations

import re

from assistant.core.prompts import (
    STABLE_SECTIONS,
    build_plan_mode_reminder,
    build_runtime_context,
    build_system_prompt,
    detect_environment,
)


def test_stable_sections_are_ordered_by_priority():
    prompt = build_system_prompt()
    indexes = [prompt.index(section.content.strip()) for section in STABLE_SECTIONS]
    assert indexes == sorted(indexes)
    assert len(STABLE_SECTIONS) == 7


def test_system_prompt_has_no_second_level_timestamp():
    prompt = build_system_prompt()
    assert re.search(r"\d{2}:\d{2}:\d{2}", prompt) is None


def test_custom_prompt_is_included_as_extra_section():
    prompt = build_system_prompt(custom_prompt="CUSTOM_LAB3_PROMPT")
    assert "CUSTOM_LAB3_PROMPT" in prompt
    assert "会成长的个人助手" in prompt


def test_runtime_context_wraps_and_orders_dynamic_content(tmp_path):
    env = detect_environment(tmp_path)
    content = build_runtime_context(
        env,
        instructions="INSTRUCTIONS_MARK",
        memory_prompt="MEMORY_MARK",
        skill_catalog=[("alpha-skill", "描述")],
        active_skills={"alpha-skill": "SOP_MARK"},
    )

    assert content.startswith("<system-reminder>")
    assert content.endswith("</system-reminder>")
    labels = [
        "## Environment",
        "## Project Instructions",
        "## Auto Memory",
        "## Available Skills Catalog",
        "## Active Skills",
    ]
    indexes = [content.index(label) for label in labels]
    assert indexes == sorted(indexes)
    assert "INSTRUCTIONS_MARK" in content
    assert "MEMORY_MARK" in content
    assert "alpha-skill" in content
    assert "SOP_MARK" in content


def test_environment_uses_date_only(tmp_path):
    env = detect_environment(tmp_path)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", env.date)
    assert env.work_dir == str(tmp_path.resolve())
    assert env.shell
    assert isinstance(env.is_git_repo, bool)


def test_plan_mode_reminder_turn_frequency():
    full = build_plan_mode_reminder(1)
    assert build_plan_mode_reminder(6) == full
    assert build_plan_mode_reminder(11) == full

    concise = build_plan_mode_reminder(2)
    assert full != concise
    for turn in (2, 3, 4, 5):
        assert build_plan_mode_reminder(turn) == concise

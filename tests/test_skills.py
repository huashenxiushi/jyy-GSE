"""Skill 解析、加载优先级与 load_skill 工具测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from assistant.core.skills.loader import SkillLoader
from assistant.core.skills.parser import (
    SkillParseError,
    parse_skill_file,
    substitute_arguments,
)
from assistant.core.tools.load_skill import LoadSkillParams, LoadSkillTool


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _skill_md(name: str, description: str, body: str) -> str:
    return (
        "---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        "---\n\n"
        f"{body}\n"
    )


def test_parse_single_file_skill(tmp_path):
    path = tmp_path / "demo-skill.md"
    _write(path, _skill_md("demo-skill", "演示技能", "步骤一\n步骤二"))

    skill = parse_skill_file(path, "user")

    assert skill.name == "demo-skill"
    assert skill.description == "演示技能"
    assert skill.prompt_body == "步骤一\n步骤二"
    assert skill.is_directory is False


def test_parse_directory_skill(tmp_path):
    path = tmp_path / "demo-skill" / "SKILL.md"
    _write(path, _skill_md("demo-skill", "目录技能", "SOP"))

    skill = parse_skill_file(path, "project")

    assert skill.is_directory is True
    assert skill.source == "project"


def test_parse_skill_file_tolerates_crlf(tmp_path):
    path = tmp_path / "crlf-skill.md"
    content = _skill_md("crlf-skill", "Windows 换行", "CRLF_BODY")
    path.write_bytes(content.replace("\n", "\r\n").encode("utf-8"))

    skill = parse_skill_file(path, "user")

    assert skill.name == "crlf-skill"
    assert skill.description == "Windows 换行"
    assert skill.prompt_body == "CRLF_BODY"


def test_parse_skill_rejects_invalid_name_and_missing_description(tmp_path):
    invalid_name = tmp_path / "bad.md"
    _write(invalid_name, _skill_md("Bad Name", "描述", "body"))
    with pytest.raises(SkillParseError):
        parse_skill_file(invalid_name, "user")

    missing_description = tmp_path / "bad2.md"
    _write(missing_description, "---\nname: valid-name\n---\n\nbody")
    with pytest.raises(SkillParseError):
        parse_skill_file(missing_description, "user")


def test_skill_loader_priority_project_over_user_over_builtin(tmp_path):
    user_dir = tmp_path / "user-skills"
    project_dir = tmp_path / "project-skills"
    _write(
        user_dir / "shared-skill.md",
        _skill_md("shared-skill", "用户版本", "USER"),
    )
    _write(
        project_dir / "shared-skill.md",
        _skill_md("shared-skill", "项目版本", "PROJECT"),
    )

    loader = SkillLoader(
        tmp_path,
        user_skills_dir=user_dir,
        project_skills_dir=project_dir,
    )
    loaded = loader.load_all()

    assert loaded["shared-skill"].source == "project"
    assert loaded["shared-skill"].description == "项目版本"
    assert "summarize-learnings" in loaded

    (project_dir / "shared-skill.md").unlink()
    reloaded = loader.load_all()
    assert reloaded["shared-skill"].source == "user"


def test_user_skill_overrides_builtin(tmp_path):
    user_dir = tmp_path / "user-skills"
    _write(
        user_dir / "summarize-learnings.md",
        _skill_md("summarize-learnings", "用户自定义总结", "CUSTOM"),
    )
    loader = SkillLoader(tmp_path, user_skills_dir=user_dir)

    skill = loader.load_all()["summarize-learnings"]

    assert skill.source == "user"
    assert skill.description == "用户自定义总结"


def test_skill_loader_skips_bad_files(tmp_path):
    project_dir = tmp_path / "project-skills"
    _write(project_dir / "broken.md", "no frontmatter")
    _write(
        project_dir / "good-skill.md",
        _skill_md("good-skill", "正常", "OK"),
    )

    loader = SkillLoader(tmp_path, project_skills_dir=project_dir)
    loaded = loader.load_all()

    assert "good-skill" in loaded
    assert "broken" not in loaded


def test_substitute_arguments_and_append_fallback():
    assert substitute_arguments("执行 $ARGUMENTS", "任务") == "执行 任务"
    appended = substitute_arguments("执行步骤", "额外任务")
    assert appended.startswith("执行步骤")
    assert "## User Request" in appended
    assert "额外任务" in appended


def test_skill_loader_hot_reload(tmp_path):
    user_dir = tmp_path / "user-skills"
    path = user_dir / "hot-skill.md"
    _write(path, _skill_md("hot-skill", "热加载", "OLD_BODY"))

    loader = SkillLoader(tmp_path, user_skills_dir=user_dir)
    loader.load_all()
    _write(path, _skill_md("hot-skill", "热加载", "NEW_BODY"))

    skill = loader.get("hot-skill")

    assert skill is not None
    assert skill.prompt_body == "NEW_BODY"


async def test_load_skill_tool_activates_and_substitutes(tmp_path):
    user_dir = tmp_path / "user-skills"
    _write(
        user_dir / "demo-skill.md",
        _skill_md("demo-skill", "演示", "请处理 $ARGUMENTS"),
    )
    loader = SkillLoader(tmp_path, user_skills_dir=user_dir)
    activated: list[tuple[str, str]] = []
    tool = LoadSkillTool(
        loader,
        on_activate=lambda name, body: activated.append((name, body)),
        work_dir=tmp_path,
    )

    result = await tool.execute(
        LoadSkillParams(name="demo-skill", arguments="这个任务")
    )

    assert result.is_error is False
    assert "请处理 这个任务" in result.output
    assert activated == [("demo-skill", "请处理 这个任务")]


async def test_load_skill_tool_unknown_lists_catalog(tmp_path):
    loader = SkillLoader(tmp_path)
    tool = LoadSkillTool(loader, work_dir=tmp_path)

    result = await tool.execute(LoadSkillParams(name="missing-skill"))

    assert result.is_error is True
    assert "not found" in result.output
    assert "summarize-learnings" in result.output


async def test_load_skill_tool_notes_directory_path(tmp_path):
    project_dir = tmp_path / "project-skills"
    skill_dir = project_dir / "dir-skill"
    _write(skill_dir / "SKILL.md", _skill_md("dir-skill", "目录型", "SOP"))
    loader = SkillLoader(tmp_path, project_skills_dir=project_dir)
    tool = LoadSkillTool(loader, work_dir=tmp_path)

    result = await tool.execute(LoadSkillParams(name="dir-skill"))

    assert result.is_error is False
    assert str(skill_dir) in result.output

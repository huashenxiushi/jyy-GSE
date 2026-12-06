"""Skill Markdown 解析与参数替换。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

VALID_SKILL_NAME_RE = re.compile(r"^[a-z][a-z0-9-]*$")

SkillSource = Literal["project", "user", "builtin"]


class SkillParseError(Exception):
    """Skill 文件格式非法。"""


@dataclass(frozen=True)
class SkillDef:
    name: str
    description: str
    prompt_body: str
    source: SkillSource
    source_path: Path | None = None
    is_directory: bool = False


def parse_skill_file(path: Path, source: SkillSource) -> SkillDef:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SkillParseError(f"无法读取 Skill 文件: {exc}") from exc
    text = text.replace("\r\n", "\n")

    if not text.startswith("---"):
        raise SkillParseError("Skill 文件必须以 YAML frontmatter 开头")

    end = text.find("\n---", 3)
    if end == -1:
        raise SkillParseError("Skill 文件缺少 frontmatter 结束标记")

    try:
        meta = yaml.safe_load(text[3:end])
    except yaml.YAMLError as exc:
        raise SkillParseError(f"Skill frontmatter YAML 非法: {exc}") from exc
    if not isinstance(meta, dict):
        raise SkillParseError("Skill frontmatter 必须是映射")

    name = meta.get("name")
    description = meta.get("description")
    if not isinstance(name, str) or not VALID_SKILL_NAME_RE.match(name):
        raise SkillParseError(f"非法 Skill name: {name!r}")
    if not isinstance(description, str) or not description.strip():
        raise SkillParseError("Skill description 不能为空")

    body = text[end + 4 :].strip()
    return SkillDef(
        name=name,
        description=description.strip(),
        prompt_body=body,
        source=source,
        source_path=path,
        is_directory=path.name == "SKILL.md",
    )


def substitute_arguments(prompt_body: str, arguments: str) -> str:
    if "$ARGUMENTS" in prompt_body:
        return prompt_body.replace("$ARGUMENTS", arguments)
    if arguments.strip():
        return f"{prompt_body.rstrip()}\n\n## User Request\n\n{arguments.strip()}"
    return prompt_body

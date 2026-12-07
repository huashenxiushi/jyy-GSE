"""Skill Markdown 解析、执行模式归一化与参数替换。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal

import yaml

if TYPE_CHECKING:
    from assistant.core.tools.registry import ToolRegistry

VALID_SKILL_NAME_RE = re.compile(r"^[a-z][a-z0-9-]*$")

SkillSource = Literal["project", "user", "builtin"]
SkillMode = Literal["inline", "fork"]
SkillContextMode = Literal["full", "recent", "none"]

SYSTEM_EXEMPT_TOOLS = frozenset({"load_skill", "tool_search"})
"""系统级工具：永远不受 Skill 白名单收窄影响。"""


class SkillParseError(Exception):
    """Skill 文件格式非法。"""


class SkillValidationError(ValueError):
    """Skill 工具白名单等语义校验失败。"""


@dataclass(frozen=True)
class SkillDef:
    name: str
    description: str
    prompt_body: str
    source: SkillSource
    source_path: Path | None = None
    is_directory: bool = False
    mode: SkillMode = "inline"
    context: SkillContextMode = "full"
    allowed_tools: tuple[str, ...] = ()
    model: str | None = None


def resolve_mode_and_context(
    meta: dict[str, Any],
) -> tuple[SkillMode, SkillContextMode]:
    """解析 mode/context，并兼容外部生态 `context: fork` 写法。"""
    raw_mode = meta.get("mode", "inline")
    raw_context = meta.get("context", "full")

    if not isinstance(raw_mode, str):
        raise SkillParseError(f"非法 Skill mode: {raw_mode!r}")
    if not isinstance(raw_context, str):
        raise SkillParseError(f"非法 Skill context: {raw_context!r}")

    mode = raw_mode.strip().lower()
    context = raw_context.strip().lower()

    mode_explicit = "mode" in meta
    if context == "fork":
        if not mode_explicit:
            mode = "fork"
        context = "full"

    if mode not in ("inline", "fork"):
        raise SkillParseError(f"非法 Skill mode: {raw_mode!r}")
    if context not in ("full", "recent", "none"):
        raise SkillParseError(f"非法 Skill context: {raw_context!r}")

    return mode, context  # type: ignore[return-value]


def _parse_allowed_tools(meta: dict[str, Any]) -> tuple[str, ...]:
    raw = meta.get("allowed_tools")
    if raw is None:
        raw = meta.get("allowed-tools")
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise SkillParseError("Skill allowed_tools 必须是字符串列表")

    tools: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise SkillParseError("Skill allowed_tools 必须是字符串列表")
        name = item.strip()
        if name and name not in tools:
            tools.append(name)
    return tuple(tools)


def _parse_model(meta: dict[str, Any]) -> str | None:
    raw = meta.get("model")
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise SkillParseError("Skill model 必须是非空字符串")
    value = raw.strip()
    return value or None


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

    mode, context = resolve_mode_and_context(meta)
    body = text[end + 4 :].strip()
    return SkillDef(
        name=name,
        description=description.strip(),
        prompt_body=body,
        source=source,
        source_path=path,
        is_directory=path.name == "SKILL.md",
        mode=mode,
        context=context,
        allowed_tools=_parse_allowed_tools(meta),
        model=_parse_model(meta),
    )


def validate_skill_tools(
    skills: Iterable[SkillDef],
    registry: "ToolRegistry",
) -> None:
    """启动期强校验：所有 Skill 白名单引用的工具必须已注册。"""
    registered = {tool.name for tool in registry.list_tools()}
    for skill in skills:
        missing = [
            name for name in skill.allowed_tools if name not in registered
        ]
        if missing:
            raise SkillValidationError(
                f"Skill '{skill.name}' references unknown tool(s): "
                f"{', '.join(sorted(missing))}"
            )


def substitute_arguments(prompt_body: str, arguments: str) -> str:
    if "$ARGUMENTS" in prompt_body:
        return prompt_body.replace("$ARGUMENTS", arguments)
    if arguments.strip():
        return f"{prompt_body.rstrip()}\n\n## User Request\n\n{arguments.strip()}"
    return prompt_body

"""SubAgent 角色定义解析。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from assistant.core.permissions.modes import PermissionMode

AgentSource = Literal["builtin", "user", "project"]
AgentIsolation = Literal["", "worktree"]

VALID_AGENT_NAME_RE = re.compile(r"^[a-z][a-z0-9-]*$")


class AgentParseError(Exception):
    """SubAgent Markdown 定义非法。"""


@dataclass(frozen=True)
class AgentDefinition:
    name: str
    description: str
    system_prompt: str
    source: AgentSource = "builtin"
    source_path: Path | None = None
    tools: tuple[str, ...] | None = None
    disallowed_tools: tuple[str, ...] = ()
    model: str | None = None
    permission_mode: PermissionMode | None = None
    max_turns: int = 15
    isolation: AgentIsolation = ""
    background: bool = False


def normalize_permission_mode(raw: Any) -> PermissionMode | None:
    if raw is None:
        return None
    if isinstance(raw, PermissionMode):
        return raw
    if not isinstance(raw, str):
        raise AgentParseError(f"非法 permission mode: {raw!r}")
    value = raw.strip()
    if not value:
        return None
    key = value.lower().replace("_", "")
    mapping = {
        "plan": PermissionMode.PLAN,
        "default": PermissionMode.DEFAULT,
        "acceptedits": PermissionMode.ACCEPT_EDITS,
        "bypass": PermissionMode.BYPASS,
        "bypasspermissions": PermissionMode.BYPASS,
    }
    mode = mapping.get(key)
    if mode is None:
        raise AgentParseError(f"非法 permission mode: {raw!r}")
    return mode


def _string_list(
    value: Any,
    field_name: str,
) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise AgentParseError(f"{field_name} 必须是字符串列表")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise AgentParseError(f"{field_name} 必须是字符串列表")
        name = item.strip()
        if name and name not in result:
            result.append(name)
    return tuple(result)


def _first_value(meta: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in meta:
            return meta[key]
    return None


def parse_agent_markdown(
    text: str,
    *,
    source: AgentSource = "project",
    source_path: Path | None = None,
) -> AgentDefinition:
    normalized = text.replace("\r\n", "\n")
    if not normalized.startswith("---"):
        raise AgentParseError("SubAgent 文件必须以 YAML frontmatter 开头")
    end = normalized.find("\n---", 3)
    if end == -1:
        raise AgentParseError("SubAgent 文件缺少 frontmatter 结束标记")

    try:
        meta = yaml.safe_load(normalized[3:end])
    except yaml.YAMLError as exc:
        raise AgentParseError(f"SubAgent frontmatter YAML 非法: {exc}") from exc
    if not isinstance(meta, dict):
        raise AgentParseError("SubAgent frontmatter 必须是映射")

    name = meta.get("name")
    description = meta.get("description")
    if not isinstance(name, str) or VALID_AGENT_NAME_RE.match(name) is None:
        raise AgentParseError(f"非法 SubAgent name: {name!r}")
    if not isinstance(description, str) or not description.strip():
        raise AgentParseError("SubAgent description 不能为空")

    tools_raw = _first_value(meta, "tools", "allowed_tools")
    tools = _string_list(tools_raw, "tools")
    disallowed = _string_list(
        _first_value(meta, "disallowed_tools", "disallowed-tools"),
        "disallowed_tools",
    ) or ()

    raw_max_turns = _first_value(meta, "max_turns", "maxTurns")
    max_turns = 15
    if raw_max_turns is not None:
        if (
            isinstance(raw_max_turns, bool)
            or not isinstance(raw_max_turns, int)
            or not 1 <= raw_max_turns <= 50
        ):
            raise AgentParseError("max_turns 必须是 1..50 的整数")
        max_turns = raw_max_turns

    isolation = meta.get("isolation", "")
    if isolation is None:
        isolation = ""
    if not isinstance(isolation, str) or isolation not in ("", "worktree"):
        raise AgentParseError("isolation 只能是 '' 或 'worktree'")

    background = meta.get("background", False)
    if not isinstance(background, bool):
        raise AgentParseError("background 必须是布尔值")

    raw_model = meta.get("model")
    model = None
    if raw_model is not None:
        if not isinstance(raw_model, str):
            raise AgentParseError("model 必须是字符串")
        model = raw_model.strip() or None

    permission_mode = normalize_permission_mode(
        _first_value(meta, "permission_mode", "permissionMode")
    )

    system_prompt = normalized[end + 4 :].strip()
    if not system_prompt:
        raise AgentParseError("SubAgent system_prompt 不能为空")

    return AgentDefinition(
        name=name,
        description=description.strip(),
        system_prompt=system_prompt,
        source=source,
        source_path=source_path,
        tools=tools,
        disallowed_tools=disallowed,
        model=model,
        permission_mode=permission_mode,
        max_turns=max_turns,
        isolation=isolation,  # type: ignore[arg-type]
        background=background,
    )


def parse_agent_file(
    path: Path,
    source: AgentSource,
) -> AgentDefinition:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AgentParseError(f"无法读取 SubAgent 文件: {exc}") from exc
    return parse_agent_markdown(
        text,
        source=source,
        source_path=path,
    )

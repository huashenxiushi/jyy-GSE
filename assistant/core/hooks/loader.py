"""Hook YAML 加载、集中校验与三层合并。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from assistant.core.hooks.conditions import (
    ConditionParseError,
    parse_condition,
)
from assistant.core.hooks.events import LifecycleEvent
from assistant.core.hooks.models import Action, Hook

VALID_EVENTS = frozenset(event.value for event in LifecycleEvent)
VALID_ACTION_TYPES = frozenset({"command", "prompt", "http", "agent"})
REQUIRED_FIELDS: dict[str, str] = {
    "command": "command",
    "prompt": "message",
    "http": "url",
    "agent": "prompt",
}


class HookConfigError(ValueError):
    """Hook YAML 配置语义非法。"""


def _label(entry: dict[str, Any], index: int) -> str:
    hook_id = entry.get("id")
    return f"hook '{hook_id}'" if hook_id else f"hook #{index + 1}"


def _validate_timeout(value: Any, label: str) -> int:
    # bool 是 int 的子类，必须显式排除，否则 timeout: true 会被当成 1。
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise HookConfigError(f"{label}: timeout 必须为正整数")
    return value


def _validate_action(
    raw_action: Any,
    label: str,
) -> Action:
    if not isinstance(raw_action, dict):
        raise HookConfigError(f"{label}: 缺少或非法的 'action' 字段")

    action_type = raw_action.get("type")
    if action_type not in VALID_ACTION_TYPES:
        raise HookConfigError(
            f"{label}: 非法 action type {action_type!r}，"
            f"可选值: {', '.join(sorted(VALID_ACTION_TYPES))}"
        )

    required_field = REQUIRED_FIELDS[action_type]
    required_value = raw_action.get(required_field)
    if not isinstance(required_value, str) or not required_value.strip():
        raise HookConfigError(
            f"{label}: action type '{action_type}' 要求非空 "
            f"'{required_field}' 字段"
        )

    def _optional_str(field_name: str, default: str = "") -> str:
        value = raw_action.get(field_name, default)
        if value is None:
            return default
        if not isinstance(value, str):
            raise HookConfigError(
                f"{label}: action.{field_name} 必须是字符串"
            )
        return value

    raw_headers = raw_action.get("headers", {})
    if raw_headers is None:
        raw_headers = {}
    if not isinstance(raw_headers, dict):
        raise HookConfigError(f"{label}: action.headers 必须是映射")
    headers: dict[str, str] = {}
    for key, value in raw_headers.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise HookConfigError(
                f"{label}: action.headers 的键和值都必须是字符串"
            )
        headers[key] = value

    return Action(
        type=action_type,
        command=_optional_str("command"),
        message=_optional_str("message"),
        url=_optional_str("url"),
        method=_optional_str("method", "POST"),
        body=_optional_str("body"),
        headers=headers,
        prompt=_optional_str("prompt"),
        timeout=_validate_timeout(
            raw_action.get("timeout", 30),
            label,
        ),
    )


def load_hooks(raw_hooks: list[dict[str, Any]] | None) -> list[Hook]:
    """把 YAML 原始条目转换为强校验后的 Hook 列表。"""
    if not raw_hooks:
        return []

    hooks: list[Hook] = []
    seen_ids: set[str] = set()

    for index, entry in enumerate(raw_hooks):
        if not isinstance(entry, dict):
            raise HookConfigError(f"hook #{index + 1}: 必须是映射")

        label = _label(entry, index)
        event = entry.get("event")
        if not isinstance(event, str) or not event:
            raise HookConfigError(f"{label}: 缺少 'event' 字段")
        if event not in VALID_EVENTS:
            raise HookConfigError(
                f"{label}: 非法 event {event!r}，"
                f"可选值: {', '.join(sorted(VALID_EVENTS))}"
            )

        action = _validate_action(entry.get("action"), label)

        reject = bool(entry.get("reject", False))
        if reject and event != LifecycleEvent.PRE_TOOL_USE.value:
            raise HookConfigError(
                f"{label}: reject=True 仅允许用于 pre_tool_use"
            )

        async_exec = bool(entry.get("async", False))
        if async_exec and event == LifecycleEvent.PRE_TOOL_USE.value:
            raise HookConfigError(
                f"{label}: async=True 不能用于 pre_tool_use"
            )

        condition = None
        raw_if = entry.get("if")
        if raw_if is not None and str(raw_if).strip():
            try:
                condition = parse_condition(str(raw_if))
            except ConditionParseError as exc:
                raise HookConfigError(
                    f"{label}: 条件解析失败: {exc}"
                ) from exc

        hook_id_value = entry.get("id")
        if hook_id_value is None:
            hook_id = f"{event}_{index}"
        elif not isinstance(hook_id_value, str) or not hook_id_value.strip():
            raise HookConfigError(f"{label}: 'id' 必须是非空字符串")
        else:
            hook_id = hook_id_value.strip()

        if hook_id in seen_ids:
            raise HookConfigError(f"{label}: 重复的 Hook id '{hook_id}'")
        seen_ids.add(hook_id)

        hooks.append(
            Hook(
                id=hook_id,
                event=event,
                action=action,
                condition=condition,
                reject=reject,
                once=bool(entry.get("once", False)),
                async_exec=async_exec,
            )
        )

    return hooks


def _read_yaml_file(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise HookConfigError(f"无法读取 Hook 配置 {path}: {exc}") from exc

    if data is None:
        return []
    if isinstance(data, dict):
        data = data.get("hooks", [])
    if not isinstance(data, list):
        raise HookConfigError(
            f"Hook 配置 {path} 顶层必须是列表或 {{'hooks': [...]}}"
        )
    return data


def load_hooks_from_files(
    user_path: str | Path | None,
    project_path: str | Path | None = None,
    local_path: str | Path | None = None,
) -> list[Hook]:
    """按 user → project → local 顺序加载，同 id 高优先覆盖低优先。"""
    merged: dict[str, Hook] = {}

    for raw_path in (user_path, project_path, local_path):
        if raw_path is None:
            continue
        path = Path(raw_path).expanduser()
        for hook in load_hooks(_read_yaml_file(path)):
            merged[hook.id] = hook

    return list(merged.values())

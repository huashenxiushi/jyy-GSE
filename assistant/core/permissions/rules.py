"""Layer 3：三层 YAML 规则引擎与工具目标提取。"""

from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from assistant.core.permissions.modes import DecisionEffect

_RULE_RE = re.compile(r"^\s*([^\s(]+)\s*\((.*)\)\s*$")
_EFFECTS: tuple[DecisionEffect, ...] = ("allow", "deny", "ask")


@dataclass(frozen=True)
class Rule:
    tool_name: str
    pattern: str
    effect: DecisionEffect

    def matches(self, tool_name: str, content: str) -> bool:
        return fnmatch.fnmatchcase(tool_name, self.tool_name) and fnmatch.fnmatchcase(
            content, self.pattern
        )

    def render(self) -> str:
        return f"{self.tool_name}({self.pattern})"


def parse_rule(raw: str, effect: DecisionEffect) -> Rule:
    if effect not in _EFFECTS:
        raise ValueError(f"无效的规则效果: {effect}")
    match = _RULE_RE.match(raw or "")
    if match is None:
        raise ValueError(f"无效的规则语法（应为 tool_name(glob_pattern)）: {raw!r}")
    tool_name = match.group(1).strip()
    pattern = match.group(2)
    if not tool_name:
        raise ValueError(f"规则缺少工具名: {raw!r}")
    return Rule(tool_name=tool_name, pattern=pattern, effect=effect)


def extract_target(tool_name: str, arguments: dict[str, Any]) -> str:
    """提取用于规则与沙箱匹配的目标（glob/grep 提取搜索路径而非 pattern）。"""
    if tool_name == "run_shell":
        return str(arguments.get("command", ""))
    if tool_name in {"read_file", "write_file", "edit_file"}:
        return str(arguments.get("file_path", ""))
    if tool_name in {"glob", "grep"}:
        return str(arguments.get("path", "."))
    for key in ("file_path", "path", "command"):
        if key in arguments:
            return str(arguments.get(key, ""))
    return json.dumps(arguments, ensure_ascii=False, sort_keys=True)


class RuleEngine:
    """严格优先级：本地级 → 项目级 → 用户级；同层后写覆盖先写。"""

    def __init__(
        self,
        user_rules_path: Path | None = None,
        project_rules_path: Path | None = None,
        local_rules_path: Path | None = None,
    ) -> None:
        self.user_rules_path = Path(user_rules_path) if user_rules_path else None
        self.project_rules_path = (
            Path(project_rules_path) if project_rules_path else None
        )
        self.local_rules_path = Path(local_rules_path) if local_rules_path else None

    @property
    def layers(self) -> list[tuple[str, Path | None]]:
        return [
            ("local", self.local_rules_path),
            ("project", self.project_rules_path),
            ("user", self.user_rules_path),
        ]

    def _collect_entries(
        self,
        value: Any,
        default_effect: DecisionEffect,
        entries: list[tuple[str, DecisionEffect]],
    ) -> None:
        if not isinstance(value, list):
            return
        for item in value:
            if isinstance(item, str):
                entries.append((item, default_effect))
                continue
            if not isinstance(item, dict):
                continue
            effect = item.get("effect", default_effect)
            if effect not in _EFFECTS:
                continue
            raw = item.get("rule")
            if not isinstance(raw, str):
                tool = item.get("tool")
                pattern = item.get("pattern")
                if isinstance(tool, str) and isinstance(pattern, str):
                    raw = f"{tool}({pattern})"
            if isinstance(raw, str):
                entries.append((raw, effect))

    def _load_file(self, path: Path | None) -> list[Rule]:
        if path is None or not path.exists() or not path.is_file():
            return []

        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return []

        entries: list[tuple[str, DecisionEffect]] = []
        if isinstance(data, list):
            self._collect_entries(data, "allow", entries)
        elif isinstance(data, dict):
            for key, value in data.items():
                if key in _EFFECTS:
                    self._collect_entries(value, key, entries)
                elif key == "rules":
                    if isinstance(value, list):
                        self._collect_entries(value, "allow", entries)
                    elif isinstance(value, dict):
                        for effect, items in value.items():
                            if effect in _EFFECTS:
                                self._collect_entries(items, effect, entries)

        parsed: list[Rule] = []
        for raw, effect in entries:
            try:
                parsed.append(parse_rule(raw, effect))
            except ValueError:
                continue
        return parsed

    def match(self, tool_name: str, target: str) -> Rule | None:
        for _source, path in self.layers:
            rules = self._load_file(path)
            for rule in reversed(rules):
                if rule.matches(tool_name, target):
                    return rule
        return None

    def evaluate(self, tool_name: str, target: str) -> DecisionEffect | None:
        rule = self.match(tool_name, target)
        return rule.effect if rule is not None else None

    def append_local_rule(self, rule: Rule) -> None:
        if self.local_rules_path is None:
            raise ValueError("未配置本地规则文件路径，无法持久化规则")

        existing = self._load_file(self.local_rules_path)
        if any(
            item.tool_name == rule.tool_name
            and item.pattern == rule.pattern
            and item.effect == rule.effect
            for item in existing
        ):
            return

        groups: dict[str, list[str]] = {effect: [] for effect in _EFFECTS}
        for item in existing:
            groups[item.effect].append(item.render())
        groups[rule.effect].append(rule.render())

        data = {effect: items for effect, items in groups.items() if items}
        self.local_rules_path.parent.mkdir(parents=True, exist_ok=True)
        self.local_rules_path.write_text(
            yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def list_rules(self) -> list[dict[str, str]]:
        result: list[dict[str, str]] = []
        for source, path in self.layers:
            for rule in self._load_file(path):
                result.append(
                    {
                        "source": source,
                        "rule": rule.render(),
                        "tool": rule.tool_name,
                        "pattern": rule.pattern,
                        "effect": rule.effect,
                    }
                )
        return result

"""五层综合权限判定器（Layer 1-4 组合）。"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assistant.core.permissions.dangerous import (
    DangerousCommandDetector,
    is_safe_command,
)
from assistant.core.permissions.modes import (
    DecisionEffect,
    PermissionMode,
    mode_decide,
)
from assistant.core.permissions.rules import (
    Rule,
    RuleEngine,
    extract_target,
)
from assistant.core.permissions.sandbox import PathSandbox
from assistant.core.tools.base import Tool

FILE_TOOL_NAMES = frozenset(
    {"read_file", "write_file", "edit_file", "glob", "grep"}
)
_COMMAND_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||;|\|)\s*")
_COMMAND_SEPARATORS = ("&&", "||", ";", "|")


@dataclass(frozen=True)
class PermissionDecision:
    effect: DecisionEffect
    reason: str
    layer: str
    allow_persist: bool = True


def _split_command(command: str) -> list[str]:
    return [part.strip() for part in _COMMAND_SPLIT_RE.split(command) if part.strip()]


def _is_composite_command(command: str) -> bool:
    return any(separator in command for separator in _COMMAND_SEPARATORS)


class PermissionChecker:
    """按 dangerous → requires_approval → sandbox → safe → rules → mode 判定。"""

    def __init__(
        self,
        sandbox: PathSandbox,
        rule_engine: RuleEngine | None = None,
        mode: PermissionMode = PermissionMode.DEFAULT,
        detector: DangerousCommandDetector | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.rule_engine = rule_engine or RuleEngine()
        self.mode = PermissionMode(mode)
        self.detector = detector or DangerousCommandDetector()
        self._session_allowed: list[tuple[str, str]] = []

    def _evaluate_rules(self, tool_name: str, target: str) -> DecisionEffect | None:
        if tool_name == "run_shell" and _is_composite_command(target):
            effects: list[DecisionEffect | None] = [
                self.rule_engine.evaluate(tool_name, segment)
                for segment in _split_command(target)
            ]
            if not effects:
                return None
            if "deny" in effects:
                return "deny"
            if "ask" in effects:
                return "ask"
            if all(effect == "allow" for effect in effects):
                return "allow"
            return None
        return self.rule_engine.evaluate(tool_name, target)

    def _session_allows(self, tool_name: str, target: str) -> bool:
        patterns = [
            pattern
            for name_pattern, pattern in self._session_allowed
            if fnmatch.fnmatchcase(tool_name, name_pattern)
        ]
        if not patterns:
            return False

        if tool_name == "run_shell" and _is_composite_command(target):
            segments = _split_command(target)
            if not segments:
                return False
            return all(
                any(fnmatch.fnmatchcase(segment, pattern) for pattern in patterns)
                for segment in segments
            )

        return any(fnmatch.fnmatchcase(target, pattern) for pattern in patterns)

    def check(self, tool: Tool, arguments: dict[str, Any]) -> PermissionDecision:
        target = extract_target(tool.name, arguments)

        # Layer 1a：高危命令黑名单（不可被任何模式或规则放开）。
        if tool.category == "command":
            hit, reason = self.detector.detect(target)
            if hit:
                return PermissionDecision(
                    effect="deny",
                    reason=reason,
                    layer="dangerous",
                    allow_persist=False,
                )

        # Layer 1b：不可逆外部工具硬门禁（bypass 模式下仍必须人工确认）。
        if getattr(tool, "requires_approval", False):
            return PermissionDecision(
                effect="ask",
                reason="该操作不可逆或影响外部系统，必须人工确认",
                layer="requires_approval",
                allow_persist=False,
            )

        # Layer 2：路径沙箱。
        if tool.name in FILE_TOOL_NAMES and target:
            action = "write" if tool.category == "write" else "read"
            sandbox_result = self.sandbox.check(target, action=action)
            if not sandbox_result.allowed:
                if sandbox_result.hard_deny:
                    return PermissionDecision(
                        effect="deny",
                        reason=sandbox_result.reason,
                        layer="sandbox",
                        allow_persist=False,
                    )
                if self.mode != PermissionMode.BYPASS:
                    return PermissionDecision(
                        effect="ask",
                        reason=sandbox_result.reason,
                        layer="sandbox",
                        allow_persist=False,
                    )

        rule_effect = self._evaluate_rules(tool.name, target)

        # Layer 1c：严格只读安全命令自动放行（规划模式不自动放行）。
        if (
            tool.category == "command"
            and self.mode != PermissionMode.PLAN
            and is_safe_command(target)
            and rule_effect != "deny"
        ):
            return PermissionDecision(
                effect="allow",
                reason="只读安全命令",
                layer="safe_command",
            )

        # Layer 3a/3b：显式 deny 优先于会话放行，会话放行优先于普通规则。
        if rule_effect == "deny":
            return PermissionDecision(
                effect="deny",
                reason="命中拒绝规则",
                layer="rule",
                allow_persist=False,
            )
        if self._session_allows(tool.name, target):
            return PermissionDecision(
                effect="allow",
                reason="本会话已放行",
                layer="session",
            )
        if rule_effect is not None:
            return PermissionDecision(
                effect=rule_effect,
                reason="命中权限规则",
                layer="rule",
            )

        # Layer 4：四档模式兜底。
        effect = mode_decide(self.mode, tool.category)
        return PermissionDecision(
            effect=effect,
            reason=f"当前权限模式 {self.mode.value} 的默认策略",
            layer="mode",
        )

    def add_session_allow(self, tool_name: str, pattern: str) -> None:
        item = (tool_name, pattern)
        if item not in self._session_allowed:
            self._session_allowed.append(item)

    def add_permanent_allow(self, tool_name: str, pattern: str) -> None:
        self.rule_engine.append_local_rule(
            Rule(tool_name=tool_name, pattern=pattern, effect="allow")
        )

    def clear_session_allows(self) -> None:
        self._session_allowed.clear()

    @property
    def session_allows(self) -> list[dict[str, str]]:
        return [
            {"tool_name": tool_name, "pattern": pattern}
            for tool_name, pattern in self._session_allowed
        ]

    def build_approval_pattern(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str:
        target = extract_target(tool_name, arguments)
        if tool_name == "run_shell":
            parts = target.strip().split()
            if len(parts) == 1:
                return parts[0]
            if len(parts) >= 2:
                return f"{parts[0]} *"
            return "*"
        return target or "*"

    def describe_action(self, tool_name: str, arguments: dict[str, Any]) -> str:
        target = extract_target(tool_name, arguments)
        if tool_name == "run_shell":
            return f"执行命令：{target}"
        if tool_name in {"glob", "grep"}:
            return f"搜索路径：{target}"
        if tool_name in {"read_file", "write_file", "edit_file"}:
            return f"{'读取' if tool_name == 'read_file' else '写入'}文件：{target}"
        return f"{tool_name}: {target}"

    def recheck_updated_arguments(
        self,
        tool: Tool,
        arguments: dict[str, Any],
    ) -> str | None:
        """用户修改参数后，重新执行 Layer 1 黑名单与 Layer 2 硬校验。"""
        target = extract_target(tool.name, arguments)
        if tool.category == "command":
            hit, reason = self.detector.detect(target)
            if hit:
                return reason

        if tool.name in FILE_TOOL_NAMES and target:
            action = "write" if tool.category == "write" else "read"
            sandbox_result = self.sandbox.check(target, action=action)
            if not sandbox_result.allowed and sandbox_result.hard_deny:
                return sandbox_result.reason
        return None


def create_default_checker(
    project_root: str | Path,
    mode: PermissionMode = PermissionMode.DEFAULT,
    user_rules_path: Path | None = None,
) -> PermissionChecker:
    root = Path(project_root).expanduser().resolve()
    user_path = (
        Path(user_rules_path).expanduser()
        if user_rules_path is not None
        else Path.home() / ".assistant" / "permissions.yaml"
    )
    rule_engine = RuleEngine(
        user_rules_path=user_path,
        project_rules_path=root / ".assistant" / "permissions.yaml",
        local_rules_path=root / ".assistant" / "permissions.local.yaml",
    )
    return PermissionChecker(
        sandbox=PathSandbox(root),
        rule_engine=rule_engine,
        mode=mode,
    )

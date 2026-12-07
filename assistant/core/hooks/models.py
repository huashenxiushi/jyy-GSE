"""Hook 数据模型与运行时上下文。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from assistant.core.hooks.conditions import ConditionGroup
from assistant.core.permissions.rules import extract_target


@dataclass
class Action:
    """Hook 的一个动作定义。"""

    type: str
    command: str = ""
    message: str = ""
    url: str = ""
    method: str = "POST"
    body: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    prompt: str = ""
    timeout: int = 30


@dataclass(frozen=True)
class ActionResult:
    """动作执行结果。"""

    output: str = ""
    success: bool = True


@dataclass
class Hook:
    """一条已加载的 Hook。"""

    id: str
    event: str
    action: Action
    condition: ConditionGroup | None = None
    reject: bool = False
    once: bool = False
    async_exec: bool = False
    executed: bool = False

    def should_run(self) -> bool:
        return not (self.once and self.executed)

    def mark_executed(self) -> None:
        self.executed = True


@dataclass(frozen=True)
class HookNotification:
    """Hook 执行结果通知（供上层转成 Agent 事件或日志）。"""

    hook_id: str
    event: str
    output: str
    success: bool
    rejected: bool = False


class ToolRejectedError(Exception):
    """pre_tool_use Hook 拒绝执行工具。"""

    def __init__(self, tool: str, reason: str, hook_id: str) -> None:
        self.tool = tool
        self.reason = reason
        self.hook_id = hook_id
        super().__init__(
            f"Tool '{tool}' rejected by hook '{hook_id}': {reason}"
        )


@dataclass
class HookContext:
    """单次生命周期事件的上下文。"""

    event_name: str = ""
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    file_path: str = ""
    message: str = ""
    error: str = ""
    work_dir: Path | None = None

    @property
    def target(self) -> str:
        if not self.tool_name:
            return ""
        return extract_target(self.tool_name, self.tool_args)

    def get_field(self, name: str) -> str:
        if name == "event":
            return self.event_name
        if name == "tool":
            return self.tool_name
        if name == "target":
            return self.target
        if name == "file_path":
            if self.file_path:
                return self.file_path
            raw = self.tool_args.get("file_path", "")
            return str(raw) if raw else ""
        if name == "message":
            return self.message
        if name == "error":
            return self.error
        if name.startswith("args."):
            value = self.tool_args.get(name[5:], "")
            return str(value) if value is not None else ""
        return ""

    def expand(self, template: str) -> str:
        """展开动作模板中的 `$EVENT` / `$TOOL_ARGS.<key>` 等变量。"""
        result = template
        if self.tool_args:
            # 按 key 长度降序，避免 $TOOL_ARGS.a 抢先替换 $TOOL_ARGS.ab。
            for key in sorted(self.tool_args, key=len, reverse=True):
                value = self.tool_args[key]
                text = "" if value is None else str(value)
                for placeholder in (
                    f"$TOOL_ARGS.{key}",
                    f"$EVENT_ARGS.{key}",
                ):
                    result = result.replace(placeholder, text)
        for key, value in (
            ("$EVENT", self.event_name),
            ("$TOOL_NAME", self.tool_name),
            ("$TARGET", self.target),
            ("$FILE_PATH", self.get_field("file_path")),
            ("$MESSAGE", self.message),
            ("$ERROR", self.error),
        ):
            result = result.replace(key, value)
        return result

    def to_env(self) -> dict[str, str]:
        """生成供子进程安全读取的 ASSISTANT_HOOK_* 环境变量。"""
        return {
            "ASSISTANT_HOOK_EVENT": self.event_name,
            "ASSISTANT_HOOK_TOOL": self.tool_name,
            "ASSISTANT_HOOK_TARGET": self.target,
            "ASSISTANT_HOOK_FILE_PATH": self.get_field("file_path"),
        }

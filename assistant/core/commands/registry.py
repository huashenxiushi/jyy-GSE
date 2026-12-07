"""斜杠命令注册中心、控制协议与结果模型。"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from assistant.core.agent import AgentMode
    from assistant.core.hooks.engine import HookEngine
    from assistant.core.skills.executor import SkillExecutor
    from assistant.core.skills.loader import SkillDef, SkillLoader


class CommandType(str, Enum):
    LOCAL = "local"
    LOCAL_UI = "local_ui"
    PROMPT = "prompt"


CommandSource = Literal["builtin", "user", "skill"]


class CommandError(Exception):
    """命令参数非法或执行前置条件不满足。"""


@dataclass(frozen=True)
class CommandSuggestion:
    name: str
    description: str
    usage: str
    arg_prompt: str
    type: CommandType
    source: CommandSource
    aliases: tuple[str, ...] = ()


@dataclass
class CommandResult:
    handled: bool = True
    command_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    command_name: str = ""
    system_messages: list[str] = field(default_factory=list)
    state_changed: bool = False
    prompt_started: bool = False
    dispatched_prompt: str = ""
    fork_result: str | None = None
    is_error: bool = False


class CommandController(Protocol):
    """UI 无关的异步控制协议（由 FastAPI / CLI 层实现）。"""

    async def emit_system_message(self, text: str) -> None: ...

    async def send_user_message(self, text: str) -> None: ...

    async def set_mode(self, mode: "AgentMode") -> None: ...

    async def clear_session(self) -> None: ...

    async def compact_context(self, focus: str = "") -> str: ...

    async def list_sessions_text(self) -> str: ...

    async def create_new_session(self) -> str: ...

    async def load_session_by_id(self, session_id: str) -> str: ...

    async def delete_session_by_id(self, session_id: str = "") -> str: ...

    async def get_status_text(self) -> str: ...

    async def list_tasks_text(self) -> str: ...

    async def cancel_task_by_id(self, task_id: str) -> str: ...

    async def list_worktrees_text(self) -> str: ...

    async def manage_worktree(self, action: str, args: str) -> str: ...

    async def get_memory_text(self) -> str: ...

    async def get_permissions_text(self) -> str: ...

    async def reload_skills(self) -> str: ...

    async def reload_hooks(self) -> str: ...

    async def get_mcp_text(self) -> str: ...

    async def reload_mcp(self) -> str: ...

    async def run_fork_skill(self, skill: "SkillDef", args: str) -> str: ...

    def mark_state_changed(self) -> None: ...


CommandHandler = Callable[["CommandContext"], Awaitable[None]]


@dataclass
class CommandContext:
    args: str
    registry: "CommandRegistry"
    controller: CommandController
    skill_loader: "SkillLoader | None" = None
    skill_executor: "SkillExecutor | None" = None
    hook_engine: "HookEngine | None" = None


@dataclass
class Command:
    name: str
    description: str
    type: CommandType
    handler: CommandHandler | None = None
    aliases: tuple[str, ...] = ()
    usage: str = ""
    arg_prompt: str = ""
    hidden: bool = False
    source: CommandSource = "builtin"


def _normalize(value: str) -> str:
    return value.strip().lower()


class CommandRegistry:
    """管理命令主名与别名，注册期冲突直接失败。"""

    def __init__(self) -> None:
        self._commands: dict[str, Command] = {}
        self._aliases: dict[str, str] = {}

    def register(self, command: Command) -> None:
        name = _normalize(command.name)
        if not name:
            raise ValueError("命令名不能为空")

        aliases: list[str] = []
        for raw_alias in command.aliases:
            alias = _normalize(raw_alias)
            if not alias:
                continue
            if alias not in aliases:
                aliases.append(alias)

        if name in self._commands or name in self._aliases:
            raise ValueError(f"命令名冲突: /{name}")
        for alias in aliases:
            if (
                alias == name
                or alias in self._commands
                or alias in self._aliases
            ):
                raise ValueError(f"命令别名冲突: /{alias}")

        normalized = replace(
            command,
            name=name,
            aliases=tuple(aliases),
        )
        self._commands[name] = normalized
        for alias in aliases:
            self._aliases[alias] = name

    def unregister(self, name: str) -> bool:
        normalized = _normalize(name)
        primary = self._aliases.get(normalized, normalized)
        command = self._commands.pop(primary, None)
        if command is None:
            return False
        for alias in command.aliases:
            self._aliases.pop(alias, None)
        return True

    def replace_by_source(
        self,
        source: CommandSource,
        commands: Sequence[Command],
    ) -> list[str]:
        """原子替换某来源的全部命令；冲突条目跳过并返回。"""
        for existing in [
            command
            for command in list(self._commands.values())
            if command.source == source
        ]:
            self.unregister(existing.name)

        skipped: list[str] = []
        for command in commands:
            try:
                self.register(command)
            except ValueError:
                skipped.append(command.name)
        return skipped

    def find(self, name: str) -> Command | None:
        normalized = _normalize(name)
        if normalized in self._commands:
            return self._commands[normalized]
        primary = self._aliases.get(normalized)
        if primary is None:
            return None
        return self._commands.get(primary)

    def list_commands(
        self,
        *,
        include_hidden: bool = False,
    ) -> list[Command]:
        commands = [
            command
            for command in self._commands.values()
            if include_hidden or not command.hidden
        ]
        return sorted(commands, key=lambda command: command.name)

"""核心引擎层斜杠命令系统公共出口。"""

from assistant.core.commands.builtins import (
    BUILTIN_COMMANDS,
    dispatch_command,
    register_builtin_commands,
    register_skill_commands,
)
from assistant.core.commands.loader import load_user_commands
from assistant.core.commands.parser import complete_commands, parse_command
from assistant.core.commands.registry import (
    Command,
    CommandContext,
    CommandController,
    CommandError,
    CommandHandler,
    CommandRegistry,
    CommandResult,
    CommandSource,
    CommandSuggestion,
    CommandType,
)

__all__ = [
    "BUILTIN_COMMANDS",
    "Command",
    "CommandContext",
    "CommandController",
    "CommandError",
    "CommandHandler",
    "CommandRegistry",
    "CommandResult",
    "CommandSource",
    "CommandSuggestion",
    "CommandType",
    "complete_commands",
    "dispatch_command",
    "load_user_commands",
    "parse_command",
    "register_builtin_commands",
    "register_skill_commands",
]

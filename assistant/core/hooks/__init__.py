"""Hook 生命周期自动化引擎公共出口。"""

from assistant.core.hooks.conditions import (
    Condition,
    ConditionGroup,
    ConditionParseError,
    parse_condition,
)
from assistant.core.hooks.engine import HookEngine
from assistant.core.hooks.events import LifecycleEvent
from assistant.core.hooks.executors import (
    HookAgentRunner,
    execute_action,
    execute_agent,
    execute_command,
    execute_http,
    execute_prompt,
)
from assistant.core.hooks.loader import (
    HookConfigError,
    load_hooks,
    load_hooks_from_files,
)
from assistant.core.hooks.models import (
    Action,
    ActionResult,
    Hook,
    HookContext,
    HookNotification,
    ToolRejectedError,
)

__all__ = [
    "Action",
    "ActionResult",
    "Condition",
    "ConditionGroup",
    "ConditionParseError",
    "Hook",
    "HookConfigError",
    "HookContext",
    "HookEngine",
    "HookNotification",
    "HookAgentRunner",
    "LifecycleEvent",
    "ToolRejectedError",
    "execute_action",
    "execute_agent",
    "execute_command",
    "execute_http",
    "execute_prompt",
    "load_hooks",
    "load_hooks_from_files",
    "parse_condition",
]

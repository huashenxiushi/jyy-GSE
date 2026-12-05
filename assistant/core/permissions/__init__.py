"""五层防御权限系统：模式、黑名单、路径沙箱、OS 沙箱、规则与综合判定。"""

from assistant.core.permissions.checker import (
    PermissionChecker,
    PermissionDecision,
    create_default_checker,
)
from assistant.core.permissions.dangerous import (
    DangerousCommandDetector,
    is_safe_command,
)
from assistant.core.permissions.modes import (
    DecisionEffect,
    PermissionMode,
    mode_decide,
)
from assistant.core.permissions.os_sandbox import (
    BwrapSandbox,
    NoopSandbox,
    OSSandbox,
    SandboxConfig,
    create_os_sandbox,
)
from assistant.core.permissions.rules import (
    Rule,
    RuleEngine,
    extract_target,
    parse_rule,
)
from assistant.core.permissions.sandbox import PathSandbox, SandboxCheckResult

__all__ = [
    "BwrapSandbox",
    "DangerousCommandDetector",
    "DecisionEffect",
    "NoopSandbox",
    "OSSandbox",
    "PathSandbox",
    "PermissionChecker",
    "PermissionDecision",
    "PermissionMode",
    "Rule",
    "RuleEngine",
    "SandboxCheckResult",
    "SandboxConfig",
    "create_default_checker",
    "create_os_sandbox",
    "extract_target",
    "is_safe_command",
    "mode_decide",
    "parse_rule",
]

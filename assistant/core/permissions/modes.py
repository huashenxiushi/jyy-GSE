"""四档权限模式与类别兜底矩阵（Layer 4）。"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from assistant.core.tools.base import ToolCategory

DecisionEffect = Literal["allow", "deny", "ask"]


class PermissionMode(str, Enum):
    PLAN = "plan"
    DEFAULT = "default"
    ACCEPT_EDITS = "accept_edits"
    BYPASS = "bypass"


_MODE_MATRIX: dict[PermissionMode, dict[ToolCategory, DecisionEffect]] = {
    PermissionMode.PLAN: {
        "read": "allow",
        "write": "deny",
        "command": "deny",
    },
    PermissionMode.DEFAULT: {
        "read": "allow",
        "write": "ask",
        "command": "ask",
    },
    PermissionMode.ACCEPT_EDITS: {
        "read": "allow",
        "write": "allow",
        "command": "ask",
    },
    PermissionMode.BYPASS: {
        "read": "allow",
        "write": "allow",
        "command": "allow",
    },
}


def mode_decide(mode: PermissionMode, category: ToolCategory) -> DecisionEffect:
    """按权限模式对工具类别给出兜底决策。"""
    return _MODE_MATRIX[PermissionMode(mode)][category]

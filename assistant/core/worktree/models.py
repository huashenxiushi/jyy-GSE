"""Git Worktree 隔离引擎数据模型。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


class WorktreeError(Exception):
    """Git Worktree 创建、查询或清理失败。"""


@dataclass(frozen=True)
class WorktreeInfo:
    slug: str
    path: Path
    branch: str
    base_branch: str
    repo_root: Path
    created_at: float
    ephemeral: bool = False


@dataclass(frozen=True)
class WorktreeChangeStatus:
    uncommitted_count: int = 0
    untracked_count: int = 0
    commits_ahead: int = 0

    @property
    def has_changes(self) -> bool:
        return (
            self.uncommitted_count > 0
            or self.untracked_count > 0
            or self.commits_ahead > 0
        )


@dataclass(frozen=True)
class WorktreeExitResult:
    slug: str
    path: Path
    branch: str
    action: Literal["keep", "remove"]
    removed: bool
    changes: WorktreeChangeStatus
    message: str

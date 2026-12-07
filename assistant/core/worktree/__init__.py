"""Git Worktree 隔离引擎公共出口。"""

from assistant.core.worktree.changes import (
    check_worktree_changes,
    run_git,
)
from assistant.core.worktree.cleanup import cleanup_stale_worktrees
from assistant.core.worktree.manager import WorktreeManager
from assistant.core.worktree.models import (
    WorktreeChangeStatus,
    WorktreeError,
    WorktreeExitResult,
    WorktreeInfo,
)
from assistant.core.worktree.setup import (
    SECRET_EXCLUDE_PATTERNS,
    is_secret_path,
    setup_worktree_files,
)
from assistant.core.worktree.slug import (
    EPHEMERAL_SLUG_RE,
    MAX_SLUG_LENGTH,
    generate_ephemeral_slug,
    is_ephemeral_slug,
    validate_slug,
)

__all__ = [
    "EPHEMERAL_SLUG_RE",
    "MAX_SLUG_LENGTH",
    "SECRET_EXCLUDE_PATTERNS",
    "WorktreeChangeStatus",
    "WorktreeError",
    "WorktreeExitResult",
    "WorktreeInfo",
    "WorktreeManager",
    "check_worktree_changes",
    "cleanup_stale_worktrees",
    "generate_ephemeral_slug",
    "is_ephemeral_slug",
    "is_secret_path",
    "run_git",
    "setup_worktree_files",
    "validate_slug",
]

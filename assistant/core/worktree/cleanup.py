"""陈旧临时 Worktree 的安全清理。"""

from __future__ import annotations

import time

from assistant.core.worktree.changes import (
    check_worktree_changes,
    run_git,
)
from assistant.core.worktree.manager import WorktreeManager
from assistant.core.worktree.slug import is_ephemeral_slug


async def cleanup_stale_worktrees(
    manager: WorktreeManager,
    *,
    max_age_hours: float = 24.0,
    active_slugs: set[str] | None = None,
) -> list[str]:
    active = set(active_slugs or ())
    now = time.time()
    cleaned: list[str] = []

    for info in await manager.list_worktrees():
        if not is_ephemeral_slug(info.slug):
            continue
        if info.slug in active:
            continue
        try:
            age = now - info.path.stat().st_mtime
        except OSError:
            continue
        if age < max_age_hours * 3600:
            continue
        changes = await check_worktree_changes(
            info.path,
            info.base_branch,
        )
        if changes.has_changes:
            continue
        result = await manager.exit(
            info.slug,
            action="remove",
            discard_changes=False,
        )
        if result.removed:
            cleaned.append(info.slug)

    repo_root = await manager.get_repo_root()
    if repo_root is not None:
        await run_git(["worktree", "prune"], repo_root)
    return cleaned

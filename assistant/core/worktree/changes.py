"""异步 Git 命令与 Worktree 变更检测。"""

from __future__ import annotations

import asyncio
import subprocess
from collections.abc import Sequence
from pathlib import Path

from assistant.core.worktree.models import WorktreeChangeStatus


async def run_git(
    args: Sequence[str],
    cwd: Path,
    *,
    timeout: float = 30.0,
) -> tuple[int, str, str]:
    def _run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )

    try:
        result = await asyncio.to_thread(_run)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return -1, "", str(exc)
    return result.returncode, result.stdout, result.stderr


async def check_worktree_changes(
    worktree_path: Path,
    base_branch: str,
) -> WorktreeChangeStatus:
    uncommitted = 0
    untracked = 0
    code, stdout, _stderr = await run_git(
        ["status", "--porcelain"],
        worktree_path,
    )
    if code == 0:
        for line in stdout.splitlines():
            if not line.strip():
                continue
            if line.startswith("?? "):
                untracked += 1
            else:
                uncommitted += 1

    commits_ahead = 0
    if base_branch:
        code, stdout, _stderr = await run_git(
            ["rev-list", "--count", f"{base_branch}..HEAD"],
            worktree_path,
        )
        if code == 0:
            try:
                commits_ahead = int(stdout.strip() or "0")
            except ValueError:
                commits_ahead = 0

    return WorktreeChangeStatus(
        uncommitted_count=uncommitted,
        untracked_count=untracked,
        commits_ahead=commits_ahead,
    )

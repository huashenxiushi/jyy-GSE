"""Worktree 初始化文件拷贝与安全排除。"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import os
import shutil
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

SECRET_EXCLUDE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "config.yaml",
    "config.local.yaml",
    "*.pem",
    "*.key",
    "credentials.json",
    ".git",
)


def is_secret_path(rel_path: str) -> bool:
    normalized = rel_path.replace("\\", "/").strip("/")
    candidates = [normalized, *normalized.split("/")]
    for candidate in candidates:
        for pattern in SECRET_EXCLUDE_PATTERNS:
            if fnmatch.fnmatchcase(candidate, pattern):
                return True
    return False


async def setup_worktree_files(
    repo_root: Path,
    worktree_path: Path,
    *,
    symlink_dirs: Sequence[str] = (),
) -> list[str]:
    copied: list[str] = []
    include_file = repo_root / ".worktreeinclude"
    patterns: list[str] = []
    if include_file.is_file():
        for line in include_file.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                patterns.append(stripped)

    repo_root = repo_root.resolve()
    worktree_path = worktree_path.resolve()

    for pattern in patterns:
        for source in repo_root.glob(pattern):
            if not source.is_file():
                continue
            try:
                resolved = source.resolve()
                relative = resolved.relative_to(repo_root)
            except (OSError, ValueError):
                logger.warning(
                    "跳过逃逸出仓库的 worktreeinclude 路径: %s",
                    source,
                )
                continue
            rel_posix = relative.as_posix()
            if is_secret_path(rel_posix):
                logger.warning(
                    "拒绝复制密钥/敏感文件到 Worktree: %s",
                    rel_posix,
                )
                continue
            target = worktree_path / relative
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(shutil.copy2, resolved, target)
            copied.append(rel_posix)

    for directory in symlink_dirs:
        source = (repo_root / directory).resolve()
        target = worktree_path / directory
        if not source.is_dir() or target.exists():
            continue
        try:
            await asyncio.to_thread(
                os.symlink,
                source,
                target,
                True,
            )
            copied.append(directory.replace("\\", "/"))
        except OSError as exc:
            logger.warning(
                "无法为 Worktree 建立目录符号链接 %s: %s",
                directory,
                exc,
            )

    return copied

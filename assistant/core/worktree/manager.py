"""Worktree 生命周期管理器。"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Literal

from assistant.core.worktree.changes import (
    check_worktree_changes,
    run_git,
)
from assistant.core.worktree.models import (
    WorktreeError,
    WorktreeExitResult,
    WorktreeInfo,
)
from assistant.core.worktree.setup import setup_worktree_files
from assistant.core.worktree.slug import (
    generate_ephemeral_slug,
    is_ephemeral_slug,
    validate_slug,
)


class WorktreeManager:
    def __init__(
        self,
        repo_dir: str | Path,
        *,
        worktrees_dir: Path | None = None,
    ) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.worktrees_dir = (
            Path(worktrees_dir).resolve()
            if worktrees_dir is not None
            else (self.repo_dir / ".assistant" / "worktrees").resolve()
        )
        self._active: dict[str, WorktreeInfo] = {}

    async def get_repo_root(self) -> Path | None:
        code, stdout, _stderr = await run_git(
            ["rev-parse", "--show-toplevel"],
            self.repo_dir,
        )
        if code != 0 or not stdout.strip():
            return None
        return Path(stdout.strip()).resolve()

    async def is_git_repo(self) -> bool:
        return await self.get_repo_root() is not None

    async def get_current_branch(self) -> str:
        code, stdout, _stderr = await run_git(
            ["rev-parse", "--abbrev-ref", "HEAD"],
            self.repo_dir,
        )
        branch = stdout.strip()
        if code == 0 and branch and branch != "HEAD":
            return branch
        code, stdout, _stderr = await run_git(
            ["rev-parse", "HEAD"],
            self.repo_dir,
        )
        return stdout.strip() if code == 0 else ""

    async def create(
        self,
        slug: str | None = None,
        *,
        base_ref: str | None = None,
        ephemeral: bool | None = None,
    ) -> WorktreeInfo:
        repo_root = await self.get_repo_root()
        if repo_root is None:
            raise WorktreeError("当前目录不是 Git 仓库，无法创建 worktree")

        code, _stdout, _stderr = await run_git(
            ["rev-parse", "--verify", "HEAD"],
            repo_root,
        )
        if code != 0:
            raise WorktreeError("Git 仓库尚无提交，无法创建 worktree")

        if slug is None:
            slug = generate_ephemeral_slug()
            if ephemeral is None:
                ephemeral = True
        else:
            try:
                slug = validate_slug(slug)
            except ValueError as exc:
                raise WorktreeError(str(exc)) from exc
            if ephemeral is None:
                ephemeral = is_ephemeral_slug(slug)

        self.worktrees_dir.mkdir(parents=True, exist_ok=True)
        wt_path = (self.worktrees_dir / slug).resolve()
        try:
            wt_path.relative_to(self.worktrees_dir)
        except ValueError as exc:
            raise WorktreeError("Worktree 路径逃逸出受管目录") from exc
        if wt_path.exists():
            raise WorktreeError(f"Worktree 目录已存在: {slug}")

        base = base_ref or await self.get_current_branch()
        if not base:
            raise WorktreeError("无法确定 Worktree 基线分支")
        branch = f"worktree-{slug}"

        code, _stdout, _stderr = await run_git(
            ["rev-parse", "--verify", f"refs/heads/{branch}"],
            repo_root,
        )
        if code == 0:
            raise WorktreeError(f"目标分支已存在: {branch}")

        code, _stdout, stderr = await run_git(
            ["worktree", "add", "-b", branch, str(wt_path), base],
            repo_root,
        )
        if code != 0:
            raise WorktreeError(
                f"创建 Worktree 失败: {stderr.strip() or 'git worktree add 失败'}"
            )

        await setup_worktree_files(repo_root, wt_path)
        info = WorktreeInfo(
            slug=slug,
            path=wt_path,
            branch=branch,
            base_branch=base,
            repo_root=repo_root,
            created_at=time.time(),
            ephemeral=bool(ephemeral),
        )
        self._active[slug] = info
        return info

    def _find(self, slug: str) -> WorktreeInfo | None:
        try:
            slug = validate_slug(slug)
        except ValueError:
            return None
        if slug in self._active:
            return self._active[slug]
        root = self.worktrees_dir.resolve()
        path = (root / slug).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            return None
        if not path.is_dir():
            return None
        return WorktreeInfo(
            slug=slug,
            path=path,
            branch=f"worktree-{slug}",
            base_branch="",
            repo_root=self.repo_dir,
            created_at=path.stat().st_mtime,
            ephemeral=is_ephemeral_slug(slug),
        )

    async def exit(
        self,
        slug: str,
        *,
        action: Literal["keep", "remove"] = "remove",
        discard_changes: bool = False,
    ) -> WorktreeExitResult:
        info = self._find(slug)
        if info is None:
            raise WorktreeError(f"Worktree 不存在: {slug}")

        base_branch = info.base_branch
        if not base_branch:
            base_branch = await self.get_current_branch()
        changes = await check_worktree_changes(info.path, base_branch)

        if action == "keep":
            self._active.pop(slug, None)
            return WorktreeExitResult(
                slug=slug,
                path=info.path,
                branch=info.branch,
                action="keep",
                removed=False,
                changes=changes,
                message="Worktree 已保留",
            )

        if changes.has_changes and not discard_changes:
            return WorktreeExitResult(
                slug=slug,
                path=info.path,
                branch=info.branch,
                action="remove",
                removed=False,
                changes=changes,
                message=(
                    "Worktree 存在未提交修改或新提交，已保留；"
                    "如需强删请传 discard_changes=True"
                ),
            )

        remove_args = ["worktree", "remove"]
        if discard_changes:
            remove_args.append("--force")
        remove_args.append(str(info.path))

        last_error = ""
        for attempt in range(3):
            code, _stdout, stderr = await run_git(
                remove_args,
                info.repo_root,
            )
            if code == 0:
                last_error = ""
                break
            last_error = stderr.strip()
            if attempt < 2:
                await asyncio.sleep(0.1)
        if last_error:
            raise WorktreeError(f"移除 Worktree 失败: {last_error}")

        await run_git(
            ["branch", "-D", info.branch],
            info.repo_root,
        )
        self._active.pop(slug, None)
        return WorktreeExitResult(
            slug=slug,
            path=info.path,
            branch=info.branch,
            action="remove",
            removed=True,
            changes=changes,
            message="Worktree 已移除",
        )

    async def remove(
        self,
        slug: str,
        *,
        force: bool = False,
    ) -> WorktreeExitResult:
        return await self.exit(
            slug,
            action="remove",
            discard_changes=force,
        )

    async def list_worktrees(self) -> list[WorktreeInfo]:
        infos: list[WorktreeInfo] = []
        found: set[str] = set()
        base_branch: str | None = None

        def walk(directory: Path):
            for child in sorted(directory.iterdir()):
                if not child.is_dir():
                    continue
                if (child / ".git").exists():
                    yield child
                    continue
                yield from walk(child)

        if self.worktrees_dir.is_dir():
            for wt_path in walk(self.worktrees_dir):
                try:
                    relative = wt_path.relative_to(
                        self.worktrees_dir
                    ).as_posix()
                except ValueError:
                    continue
                try:
                    validate_slug(relative)
                except ValueError:
                    continue

                info = self._active.get(relative)
                if info is None:
                    if base_branch is None:
                        base_branch = await self.get_current_branch()
                    info = WorktreeInfo(
                        slug=relative,
                        path=wt_path.resolve(),
                        branch=f"worktree-{relative}",
                        base_branch=base_branch or "",
                        repo_root=self.repo_dir,
                        created_at=wt_path.stat().st_mtime,
                        ephemeral=is_ephemeral_slug(relative),
                    )
                infos.append(info)
                found.add(relative)

        for slug in list(self._active):
            if slug not in found:
                self._active.pop(slug, None)
        return infos

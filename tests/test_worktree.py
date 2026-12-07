"""Git Worktree 隔离引擎测试（真实临时 Git 仓库）。"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from assistant.core.worktree import (
    WorktreeError,
    WorktreeManager,
    cleanup_stale_worktrees,
    generate_ephemeral_slug,
    is_ephemeral_slug,
    is_secret_path,
    validate_slug,
)

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None,
    reason="需要安装 git",
)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert result.returncode == 0, (
        f"git {' '.join(args)} failed: {result.stderr}"
    )
    return result.stdout


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / ".gitignore").write_text(".assistant/\n", encoding="utf-8")
    (repo / "shared.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "init")
    return repo


def test_validate_slug_and_ephemeral_generation():
    assert validate_slug(" feature-x ") == "feature-x"
    assert validate_slug("a/b.c-d_e") == "a/b.c-d_e"

    for bad in (
        "",
        "..",
        "a/../b",
        "a\\b",
        "/absolute",
        "trailing/",
        "double//slash",
        ".",
        "a b",
        "a" * 65,
    ):
        with pytest.raises(ValueError):
            validate_slug(bad)

    ephemeral = generate_ephemeral_slug()
    assert is_ephemeral_slug(ephemeral)
    assert not is_ephemeral_slug("feature-x")


async def test_create_worktree_and_main_repo_stays_clean(tmp_path):
    repo = _init_repo(tmp_path)
    manager = WorktreeManager(repo)

    info = await manager.create("feature-a")

    expected_path = (repo / ".assistant" / "worktrees" / "feature-a").resolve()
    assert info.path == expected_path
    assert info.branch == "worktree-feature-a"
    assert info.path.is_dir()
    assert (info.path / "shared.txt").read_text(encoding="utf-8") == "base\n"
    assert _git(repo, "status", "--porcelain").strip() == ""
    assert "worktree-feature-a" in _git(repo, "branch", "--list")


async def test_create_rejects_non_git_and_empty_repo(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(WorktreeError, match="不是 Git 仓库"):
        await WorktreeManager(plain).create("x")

    empty = tmp_path / "empty"
    empty.mkdir()
    _git(empty, "init")
    with pytest.raises(WorktreeError, match="尚无提交"):
        await WorktreeManager(empty).create("x")


async def test_worktreeinclude_copies_files_but_never_secrets(tmp_path):
    repo = _init_repo(tmp_path)
    (repo / "notes.txt").write_text("notes\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
    (repo / "config.yaml").write_text("secret: true\n", encoding="utf-8")
    (repo / "secret.key").write_text("key\n", encoding="utf-8")
    (repo / ".worktreeinclude").write_text(
        "notes.txt\n.env\n.env.local\nconfig.yaml\nsecret.key\n",
        encoding="utf-8",
    )

    manager = WorktreeManager(repo)
    info = await manager.create("with-include")

    assert (info.path / "notes.txt").is_file()
    assert not (info.path / ".env").exists()
    assert not (info.path / ".env.local").exists()
    assert not (info.path / "config.yaml").exists()
    assert not (info.path / "secret.key").exists()
    assert is_secret_path("config.yaml")
    assert is_secret_path("nested/.env.local")
    assert is_secret_path("certs/server.pem")


async def test_exit_protects_changes_and_force_removes(tmp_path):
    repo = _init_repo(tmp_path)
    manager = WorktreeManager(repo)
    info = await manager.create("feature-b")
    (info.path / "shared.txt").write_text("changed\n", encoding="utf-8")

    protected = await manager.exit(
        "feature-b",
        action="remove",
        discard_changes=False,
    )
    assert protected.removed is False
    assert "已保留" in protected.message
    assert info.path.is_dir()

    removed = await manager.exit(
        "feature-b",
        action="remove",
        discard_changes=True,
    )
    assert removed.removed is True
    assert not info.path.exists()
    assert "worktree-feature-b" not in _git(repo, "branch", "--list")

    clean = await manager.create("feature-c")
    clean_result = await manager.remove("feature-c")
    assert clean_result.removed is True
    assert not clean.path.exists()


async def test_keep_action_preserves_worktree(tmp_path):
    repo = _init_repo(tmp_path)
    manager = WorktreeManager(repo)
    info = await manager.create("keep-me")

    result = await manager.exit("keep-me", action="keep")

    assert result.removed is False
    assert info.path.is_dir()
    assert "worktree-keep-me" in _git(repo, "branch", "--list")


async def test_cleanup_stale_worktrees_three_layer_protection(tmp_path):
    repo = _init_repo(tmp_path)
    manager = WorktreeManager(repo)

    stale_empty = await manager.create(ephemeral=True)
    stale_changed = await manager.create(ephemeral=True)
    stale_active = await manager.create(ephemeral=True)
    non_ephemeral = await manager.create("manual-keep")

    (stale_changed.path / "shared.txt").write_text(
        "dirty\n",
        encoding="utf-8",
    )
    old = time.time() - 7200
    for info in (
        stale_empty,
        stale_changed,
        stale_active,
        non_ephemeral,
    ):
        os.utime(info.path, (old, old))

    cleaned = await cleanup_stale_worktrees(
        manager,
        max_age_hours=1,
        active_slugs={stale_active.slug},
    )

    assert cleaned == [stale_empty.slug]
    assert not stale_empty.path.exists()
    assert stale_changed.path.exists()
    assert stale_active.path.exists()
    assert non_ephemeral.path.exists()


async def test_concurrent_worktrees_do_not_share_files(tmp_path):
    repo = _init_repo(tmp_path)
    manager = WorktreeManager(repo)

    first = await manager.create("first")
    second = await manager.create("second")
    (first.path / "shared.txt").write_text("first\n", encoding="utf-8")
    (second.path / "shared.txt").write_text("second\n", encoding="utf-8")

    assert (first.path / "shared.txt").read_text(encoding="utf-8") == "first\n"
    assert (second.path / "shared.txt").read_text(encoding="utf-8") == "second\n"
    assert (repo / "shared.txt").read_text(encoding="utf-8") == "base\n"


async def test_multi_segment_slug_create_list_and_remove(tmp_path):
    repo = _init_repo(tmp_path)
    manager = WorktreeManager(repo)

    info = await manager.create("feat/sub")
    assert info.path == (
        repo / ".assistant" / "worktrees" / "feat" / "sub"
    ).resolve()
    assert info.branch == "worktree-feat/sub"

    listed = await manager.list_worktrees()
    assert [item.slug for item in listed] == ["feat/sub"]
    assert all(item.slug != "feat" for item in listed)

    removed = await manager.remove("feat/sub")
    assert removed.removed is True
    assert not info.path.exists()
    assert "worktree-feat/sub" not in _git(repo, "branch", "--list")


async def test_remove_rejects_path_traversal(tmp_path):
    repo = _init_repo(tmp_path)
    manager = WorktreeManager(repo)

    with pytest.raises(WorktreeError):
        await manager.remove("../../escape", force=True)
    with pytest.raises(WorktreeError):
        await manager.exit("../escape", action="remove")

"""Worktree slug 校验与临时命名。"""

from __future__ import annotations

import re
import uuid

MAX_SLUG_LENGTH = 64
EPHEMERAL_SLUG_RE = re.compile(r"^agent-a[0-9a-f]{7}$")
VALID_SLUG_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_slug(slug: str) -> str:
    value = (slug or "").strip()
    if not value:
        raise ValueError("Worktree slug 不能为空")
    if len(value) > MAX_SLUG_LENGTH:
        raise ValueError(
            f"Worktree slug 长度不能超过 {MAX_SLUG_LENGTH}"
        )
    if "\\" in value:
        raise ValueError("Worktree slug 不允许包含反斜杠")
    if value.startswith("/") or value.endswith("/"):
        raise ValueError("Worktree slug 不能以 / 开头或结尾")
    if "//" in value:
        raise ValueError("Worktree slug 不能包含空路径段")
    if ".." in value:
        raise ValueError("Worktree slug 不允许包含 '..'")

    for segment in value.split("/"):
        if segment in ("", ".", ".."):
            raise ValueError("Worktree slug 包含非法路径段")
        if VALID_SLUG_SEGMENT_RE.match(segment) is None:
            raise ValueError(f"Worktree slug 段非法: {segment!r}")
    return value


def generate_ephemeral_slug() -> str:
    return f"agent-a{uuid.uuid4().hex[:7]}"


def is_ephemeral_slug(slug: str) -> bool:
    return EPHEMERAL_SLUG_RE.match(slug) is not None

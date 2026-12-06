"""三层项目指令文件加载与安全 @include 展开。"""

from __future__ import annotations

import re
from pathlib import Path

MAX_INCLUDE_DEPTH = 5

_INCLUDE_RE = re.compile(r"^\s*@(?:include\s+)?((?:\.{1,2}|~)?/[^\s]+)\s*$")
_BLOCKED = "<!-- @include blocked: outside allowed root or protected -->"
_CYCLE = "<!-- @include skipped: cycle detected -->"
_NOT_FOUND = "<!-- @include skipped: file not found -->"


def _is_within(path: Path, roots: list[Path]) -> bool:
    for root in roots:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _is_sensitive(path: Path) -> bool:
    name = path.name
    return name == "config.yaml" or name == ".env" or name.startswith(".env.")


def process_includes(
    content: str,
    base_dir: Path,
    allowed_roots: list[Path],
    *,
    depth: int = 0,
    visited: set[Path] | None = None,
) -> str:
    """展开独立行 @include，跳过代码块并拦截越权/敏感引用。"""
    if depth > MAX_INCLUDE_DEPTH:
        return content

    roots = [Path(root).resolve() for root in allowed_roots]
    seen = visited if visited is not None else set()
    output: list[str] = []
    in_fence = False

    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            output.append(line)
            continue
        if in_fence:
            output.append(line)
            continue

        match = _INCLUDE_RE.match(line)
        if match is None:
            output.append(line)
            continue

        resolved = (base_dir / Path(match.group(1)).expanduser()).resolve()
        if not _is_within(resolved, roots) or _is_sensitive(resolved):
            output.append(_BLOCKED)
            continue
        if resolved in seen:
            output.append(_CYCLE)
            continue
        if not resolved.is_file():
            output.append(_NOT_FOUND)
            continue

        try:
            included = resolved.read_text(encoding="utf-8")
        except OSError:
            output.append(_NOT_FOUND)
            continue

        output.append(
            process_includes(
                included,
                resolved.parent,
                roots,
                depth=depth + 1,
                visited=seen | {resolved},
            )
        )

    return "\n".join(output)


def _load_instruction_file(
    path: Path,
    allowed_root: Path,
) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        return ""
    if not resolved.is_file():
        return ""
    try:
        content = resolved.read_text(encoding="utf-8")
    except OSError:
        return ""
    return process_includes(
        content,
        resolved.parent,
        [allowed_root],
        visited={resolved},
    ).strip()


def load_instructions(
    project_root: str | Path,
    user_dir: str | Path | None = None,
) -> str:
    """按项目覆盖 > 项目配置 > 用户全局的顺序拼接指令。"""
    project = Path(project_root).resolve()
    user_root = (
        Path(user_dir).expanduser().resolve()
        if user_dir is not None
        else (Path.home() / ".assistant").resolve()
    )

    candidates: list[tuple[Path, Path]] = [
        (project / "ASSISTANT.local.md", project),
        (project / "AGENTS.md", project),
        (project / ".assistant" / "INSTRUCTIONS.md", project),
        (user_root / "AGENTS.md", user_root),
    ]

    seen: set[Path] = set()
    parts: list[str] = []
    for path, allowed_root in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        content = _load_instruction_file(path, allowed_root)
        if content:
            parts.append(content)

    return "\n\n".join(parts)

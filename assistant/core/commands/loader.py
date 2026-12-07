"""用户自定义 Markdown 斜杠命令加载。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from assistant.core.commands.registry import (
    Command,
    CommandContext,
    CommandType,
)
from assistant.core.skills.parser import substitute_arguments

logger = logging.getLogger(__name__)


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---"):
        return {}, text.strip()
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text.strip()
    try:
        meta = yaml.safe_load(text[3:end])
    except yaml.YAMLError:
        return {}, text.strip()
    if not isinstance(meta, dict):
        return {}, text.strip()
    return meta, text[end + 4 :].strip()


def _fallback_description(body: str) -> str:
    for line in body.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return ""


def _command_name(relative: Path) -> str:
    parts = [
        part.lower().replace(" ", "-")
        for part in relative.with_suffix("").parts
    ]
    return ":".join(parts)


def _make_handler(body: str):
    async def handler(ctx: CommandContext) -> None:
        rendered = substitute_arguments(body, ctx.args)
        await ctx.controller.send_user_message(rendered)

    return handler


def _load_from_directory(directory: Path) -> list[Command]:
    if not directory.is_dir():
        return []

    commands: list[Command] = []
    for path in sorted(directory.rglob("*.md")):
        if not path.is_file():
            continue
        relative = path.relative_to(directory)
        if any(part.startswith(".") for part in relative.parts):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("跳过无法读取的命令文件 %s: %s", path, exc)
            continue

        meta, body = _parse_frontmatter(text)
        name = _command_name(relative)
        if not name:
            continue

        description = meta.get("description")
        if not isinstance(description, str) or not description.strip():
            description = _fallback_description(body)
        if not description:
            description = name

        raw_aliases = meta.get("aliases", [])
        aliases: list[str] = []
        if isinstance(raw_aliases, list):
            for item in raw_aliases:
                if isinstance(item, str) and item.strip():
                    aliases.append(item.strip())

        raw_hint = meta.get("argument-hint")
        arg_prompt = raw_hint.strip() if isinstance(raw_hint, str) else ""

        commands.append(
            Command(
                name=name,
                description=description.strip(),
                type=CommandType.PROMPT,
                handler=_make_handler(body),
                aliases=tuple(aliases),
                usage=f"/{name} [args]",
                arg_prompt=arg_prompt,
                source="user",
            )
        )
    return commands


def load_user_commands(
    project_root: str | Path,
    user_dir: str | Path | None = None,
) -> list[Command]:
    """加载用户级与项目级命令；项目级同名覆盖用户级。"""
    root = Path(project_root).resolve()
    user_base = (
        Path(user_dir).expanduser().resolve()
        if user_dir is not None
        else (Path.home() / ".assistant").resolve()
    )
    project_base = root / ".assistant"

    merged: dict[str, Command] = {}
    for command in _load_from_directory(user_base / "commands"):
        merged[command.name] = command
    for command in _load_from_directory(project_base / "commands"):
        merged[command.name] = command
    return list(merged.values())

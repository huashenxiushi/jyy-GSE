"""斜杠命令解析与补全建议。"""

from __future__ import annotations

from assistant.core.commands.registry import (
    CommandRegistry,
    CommandSuggestion,
)


def parse_command(text: str) -> tuple[str, str, bool]:
    """返回 `(name, args, is_command)`，名称统一小写。"""
    stripped = (text or "").strip()
    if not stripped or not stripped.startswith("/"):
        return "", "", False

    body = stripped[1:]
    if not body.strip():
        return "", "", True

    parts = body.split(maxsplit=1)
    name = parts[0].strip().lower()
    args = parts[1].strip() if len(parts) > 1 else ""
    if not name:
        return "", "", True
    return name, args, True


def complete_commands(
    registry: CommandRegistry,
    prefix: str,
    limit: int = 8,
) -> list[CommandSuggestion]:
    """按名称/别名前缀匹配非隐藏命令。"""
    normalized = (prefix or "").strip()
    if normalized.startswith("/"):
        normalized = normalized[1:]
    normalized = normalized.lower()

    scored: list[tuple[int, int, CommandSuggestion]] = []
    for index, command in enumerate(
        registry.list_commands(include_hidden=False)
    ):
        name_match = command.name.startswith(normalized)
        alias_match = any(
            alias.startswith(normalized) for alias in command.aliases
        )
        if not name_match and not alias_match:
            continue
        score = 0 if name_match else 1
        scored.append(
            (
                score,
                index,
                CommandSuggestion(
                    name=command.name,
                    description=command.description,
                    usage=command.usage or f"/{command.name}",
                    arg_prompt=command.arg_prompt,
                    type=command.type,
                    source=command.source,
                    aliases=command.aliases,
                ),
            )
        )

    scored.sort(key=lambda item: (item[0], item[2].name))
    return [item[2] for item in scored[: max(1, limit)]]

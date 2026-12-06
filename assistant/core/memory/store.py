"""四类持久化自动记忆、MEMORY.md 索引与可选后台提取器。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from assistant.core.client import LLMClient
from assistant.core.conversation import Message
from assistant.core.events import TextDelta

MemoryType = Literal["user", "feedback", "project", "reference"]
MemoryScope = Literal["user", "project"]

MEMORY_TYPES: tuple[MemoryType, ...] = (
    "user",
    "feedback",
    "project",
    "reference",
)
USER_LEVEL_TYPES = frozenset({"user", "feedback"})
PROJECT_LEVEL_TYPES = frozenset({"project", "reference"})
ENTRYPOINT_NAME = "MEMORY.md"
MAX_ENTRYPOINT_LINES = 200
MAX_ENTRYPOINT_BYTES = 25_000

_TRUNCATION_WARNING = (
    "\n\n[记忆索引已截断：最多展示 200 行 / 25KB，完整内容请查看 MEMORY.md]"
)
_SLUG_RE = re.compile(r'[\s<>:"/\\|?*\x00-\x1f.]+')


@dataclass(frozen=True)
class MemoryEntry:
    name: str
    type: MemoryType
    description: str
    content: str
    path: Path
    scope: MemoryScope


def _slugify(name: str) -> str:
    slug = _SLUG_RE.sub("_", name.strip().lower())
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug or "memory"


def truncate_entrypoint_content(raw: str) -> str:
    """先按 200 行、再按 25KB 安全截断，避免破坏 UTF-8 中文。"""
    truncated = False

    lines = raw.splitlines()
    if len(lines) > MAX_ENTRYPOINT_LINES:
        raw = "\n".join(lines[:MAX_ENTRYPOINT_LINES])
        truncated = True

    encoded = raw.encode("utf-8")
    if len(encoded) > MAX_ENTRYPOINT_BYTES:
        cut = encoded[:MAX_ENTRYPOINT_BYTES]
        newline_index = cut.rfind(b"\n")
        if newline_index > 0:
            cut = cut[:newline_index]
            raw = cut.decode("utf-8")
        else:
            raw = cut.decode("utf-8", errors="ignore")
        truncated = True

    return raw + (_TRUNCATION_WARNING if truncated else "")


def _parse_memory_file(path: Path, scope: MemoryScope) -> MemoryEntry | None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    text = text.replace("\r\n", "\n")
    if not text.startswith("---"):
        return None

    end = text.find("\n---", 3)
    if end == -1:
        return None
    try:
        meta = yaml.safe_load(text[3:end])
    except yaml.YAMLError:
        return None
    if not isinstance(meta, dict):
        return None

    name = meta.get("name")
    description = meta.get("description")
    memory_type = meta.get("type")
    if (
        not isinstance(name, str)
        or not name.strip()
        or not isinstance(description, str)
        or memory_type not in MEMORY_TYPES
    ):
        return None

    return MemoryEntry(
        name=name.strip(),
        type=memory_type,
        description=description.strip(),
        content=text[end + 4 :].lstrip("\n"),
        path=path,
        scope=scope,
    )


class MemoryStore:
    """用户级 / 项目级 Markdown 记忆仓库。"""

    def __init__(
        self,
        project_root: str | Path,
        user_memory_dir: str | Path | None = None,
        project_memory_dir: str | Path | None = None,
    ) -> None:
        root = Path(project_root).resolve()
        self.project_root = root
        self.user_memory_dir = (
            Path(user_memory_dir).expanduser().resolve()
            if user_memory_dir is not None
            else (Path.home() / ".assistant" / "memory").resolve()
        )
        self.project_memory_dir = (
            Path(project_memory_dir).expanduser().resolve()
            if project_memory_dir is not None
            else (root / ".assistant" / "memory").resolve()
        )

    def _directory_for(self, memory_type: MemoryType) -> tuple[Path, MemoryScope]:
        if memory_type in USER_LEVEL_TYPES:
            return self.user_memory_dir, "user"
        return self.project_memory_dir, "project"

    def save(
        self,
        *,
        name: str,
        memory_type: MemoryType,
        description: str,
        content: str,
    ) -> MemoryEntry:
        if memory_type not in MEMORY_TYPES:
            raise ValueError(f"无效的记忆类型: {memory_type}")
        display_name = name.strip()
        if not display_name:
            raise ValueError("记忆名称不能为空")

        directory, scope = self._directory_for(memory_type)
        directory.mkdir(parents=True, exist_ok=True)
        slug = _slugify(display_name)
        path = directory / f"{slug}.md"

        meta = {
            "name": display_name,
            "description": description.strip(),
            "type": memory_type,
        }
        frontmatter = yaml.safe_dump(
            meta,
            allow_unicode=True,
            sort_keys=False,
        ).strip()
        path.write_text(
            f"---\n{frontmatter}\n---\n\n{content.rstrip()}\n",
            encoding="utf-8",
        )
        self._rebuild_index(directory)

        return MemoryEntry(
            name=display_name,
            type=memory_type,
            description=description.strip(),
            content=content.rstrip(),
            path=path,
            scope=scope,
        )

    def _scan(self, directory: Path, scope: MemoryScope) -> list[MemoryEntry]:
        if not directory.is_dir():
            return []
        entries: list[MemoryEntry] = []
        for path in sorted(directory.glob("*.md")):
            if path.name == ENTRYPOINT_NAME:
                continue
            entry = _parse_memory_file(path, scope)
            if entry is not None:
                entries.append(entry)
        return entries

    def list_entries(self) -> list[MemoryEntry]:
        return [
            *self._scan(self.user_memory_dir, "user"),
            *self._scan(self.project_memory_dir, "project"),
        ]

    def _rebuild_index(self, directory: Path) -> None:
        scope: MemoryScope = (
            "user" if directory == self.user_memory_dir else "project"
        )
        entries = self._scan(directory, scope)

        index_path = directory / ENTRYPOINT_NAME
        if not entries:
            if index_path.exists():
                index_path.unlink()
            return

        lines = [
            f"- [{entry.name}]({entry.path.name}) ({entry.type}): "
            f"{entry.description}"
            for entry in sorted(entries, key=lambda item: item.name)
        ]
        directory.mkdir(parents=True, exist_ok=True)
        index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def delete(
        self,
        name: str,
        scope: MemoryScope | None = None,
    ) -> bool:
        slug = _slugify(name)
        targets: list[Path] = []
        if scope in (None, "user"):
            targets.append(self.user_memory_dir / f"{slug}.md")
        if scope in (None, "project"):
            targets.append(self.project_memory_dir / f"{slug}.md")

        deleted = False
        for target in targets:
            if target.is_file():
                target.unlink()
                self._rebuild_index(target.parent)
                deleted = True
        return deleted

    def build_memory_prompt(self) -> str:
        sections: list[str] = []
        user_index = self._read_index(self.user_memory_dir)
        project_index = self._read_index(self.project_memory_dir)
        if user_index:
            sections.append(f"### 用户级记忆\n{user_index}")
        if project_index:
            sections.append(f"### 项目级记忆\n{project_index}")
        if not sections:
            return (
                "尚无持久化记忆。当用户纠正偏好或提供长期有效信息时，"
                "可调用 save_memory 记录。"
            )
        return truncate_entrypoint_content("\n\n".join(sections))

    def _read_index(self, directory: Path) -> str:
        path = directory / ENTRYPOINT_NAME
        if not path.is_file():
            return ""
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""


_EXTRACTION_SYSTEM_PROMPT = (
    "你是一个记忆提取器。请从对话中提取值得长期保存的信息，"
    "输出 JSON 数组，每项包含 name、type、description、content。"
    "type 只能是 user / feedback / project / reference。"
    "没有可提取内容时输出 []。不要输出任何解释。"
)


class MemoryExtractor:
    """可选的后台记忆提取器；解析失败绝不影响主流程。"""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    async def extract_from_messages(
        self,
        client: LLMClient,
        messages: list[Message],
        protocol: Literal["openai", "anthropic"],
    ) -> list[MemoryEntry]:
        _ = protocol
        transcript = "\n".join(
            f"{message.role}: {message.content}"
            for message in messages[-10:]
            if message.content
        )
        if not transcript.strip():
            return []

        text_parts: list[str] = []
        try:
            stream = client.stream_chat(
                [
                    {
                        "role": "user",
                        "content": (
                            f"以下是最近的对话：\n\n{transcript}\n\n"
                            "请按要求输出记忆 JSON 数组。"
                        ),
                    }
                ],
                system_prompt=_EXTRACTION_SYSTEM_PROMPT,
                tools=None,
            )
            async for event in stream:
                if isinstance(event, TextDelta):
                    text_parts.append(event.text)
        except Exception:  # noqa: BLE001 - 提取是尽力而为，不能影响主流程
            return []

        raw = "".join(text_parts).strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
        start = raw.find("[")
        end = raw.rfind("]")
        if start == -1 or end <= start:
            return []

        try:
            items = json.loads(raw[start : end + 1])
        except (json.JSONDecodeError, ValueError):
            return []
        if not isinstance(items, list):
            return []

        saved: list[MemoryEntry] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            memory_type = item.get("type")
            description = item.get("description")
            content = item.get("content")
            if (
                not isinstance(name, str)
                or not isinstance(description, str)
                or not isinstance(content, str)
                or memory_type not in MEMORY_TYPES
            ):
                continue
            try:
                saved.append(
                    self.store.save(
                        name=name,
                        memory_type=memory_type,
                        description=description,
                        content=content,
                    )
                )
            except (OSError, ValueError):
                continue
        return saved

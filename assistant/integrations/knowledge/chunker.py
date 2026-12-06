"""文档解析协议与 Markdown 语义切块器（保留精确 1-based 原文行号）。"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import yaml

from assistant.integrations.knowledge.models import DocumentMeta, KnowledgeChunk

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*$")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_MD_STRIP_RE = re.compile(r"[`*_>#\[\]()]+")


def _update_fence_state(
    line: str,
    state: tuple[str, int] | None,
) -> tuple[tuple[str, int] | None, bool]:
    """按 CommonMark 规则更新围栏代码块状态，返回 (新状态, 本行是否为围栏边界行)。"""
    match = _FENCE_RE.match(line)
    if match is None:
        return state, False

    marker, rest = match.group(1), match.group(2)
    if state is None:
        # 反引号围栏的 info string 不能包含反引号，避免把行内 ```code``` 当成多行围栏。
        if marker[0] == "`" and "`" in rest:
            return None, False
        return (marker[0], len(marker)), True

    fence_char, fence_len = state
    if marker[0] == fence_char and len(marker) >= fence_len and rest.strip() == "":
        return None, True
    return state, False


class DocumentParser(Protocol):
    """文档解析与切块协议；未来扩展 PDF/HTML 等格式只需实现该协议。"""

    extensions: tuple[str, ...]

    def parse(
        self,
        rel_path: str,
        raw_text: str,
        *,
        mtime: float,
    ) -> tuple[DocumentMeta, list[KnowledgeChunk]]: ...


def _normalize_tags(raw_tags: object) -> tuple[str, ...]:
    items: list[str] = []
    if isinstance(raw_tags, str):
        candidates = re.split(r"[,，\s]+", raw_tags)
    elif isinstance(raw_tags, list):
        candidates = [str(item) for item in raw_tags if item is not None]
    else:
        return ()

    seen: set[str] = set()
    for candidate in candidates:
        tag = candidate.strip()
        if not tag:
            continue
        key = tag.lower()
        if key in seen:
            continue
        seen.add(key)
        items.append(tag)
    return tuple(items)


def _parse_frontmatter(
    lines: list[str],
) -> tuple[dict[str, object], int]:
    """解析开头可选 YAML frontmatter，返回 (元数据字典, 正文起始 0-based 行索引)。"""
    if not lines or lines[0].strip() != "---":
        return {}, 0

    end_index: int | None = None
    for index in range(1, len(lines)):
        if lines[index].strip() in ("---", "..."):
            end_index = index
            break

    if end_index is None:
        return {}, 0

    raw_yaml = "\n".join(lines[1:end_index])
    try:
        parsed = yaml.safe_load(raw_yaml)
    except yaml.YAMLError:
        return {}, 0

    if not isinstance(parsed, dict):
        return {}, 0

    meta = {str(key): value for key, value in parsed.items()}
    return meta, end_index + 1


def _trim_blank_edges(
    entries: list[tuple[int, str]],
) -> list[tuple[int, str]]:
    start = 0
    end = len(entries)
    while start < end and not entries[start][1].strip():
        start += 1
    while end > start and not entries[end - 1][1].strip():
        end -= 1
    return entries[start:end]


def _extract_fallback_summary(
    lines: list[str],
    body_start_idx: int,
    max_chars: int = 120,
) -> str:
    fence_state: tuple[str, int] | None = None

    for line in lines[body_start_idx:]:
        fence_state, is_fence_line = _update_fence_state(line, fence_state)
        if is_fence_line or fence_state is not None:
            continue

        if _HEADING_RE.match(line):
            continue
        stripped = line.strip()
        if not stripped:
            continue
        cleaned = _MD_STRIP_RE.sub("", stripped).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned:
            continue
        if len(cleaned) > max_chars:
            return cleaned[: max_chars - 1].rstrip() + "…"
        return cleaned
    return ""


class MarkdownChunker:
    """按 Markdown 标题层级与段落边界语义切块，严格保留 1-based 行号。"""

    extensions: tuple[str, ...] = (".md", ".markdown")

    def __init__(
        self,
        *,
        max_chunk_chars: int = 1200,
        overlap_lines: int = 2,
    ) -> None:
        if max_chunk_chars < 100:
            raise ValueError("max_chunk_chars 必须至少为 100")
        if overlap_lines < 0:
            raise ValueError("overlap_lines 不能为负数")
        self.max_chunk_chars = max_chunk_chars
        self.overlap_lines = overlap_lines

    def parse(
        self,
        rel_path: str,
        raw_text: str,
        *,
        mtime: float,
    ) -> tuple[DocumentMeta, list[KnowledgeChunk]]:
        normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
        content_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        lines = normalized.splitlines()
        line_count = len(lines)

        frontmatter, body_start_idx = _parse_frontmatter(lines)

        sections: list[tuple[str, list[tuple[int, str]]]] = []
        heading_stack: list[tuple[int, str]] = []
        outline_headings: list[str] = []
        first_h1: str | None = None

        current_heading_path = ""
        current_entries: list[tuple[int, str]] = []

        fence_state: tuple[str, int] | None = None

        for idx in range(body_start_idx, line_count):
            line = lines[idx]
            line_no = idx + 1

            fence_state, is_fence_line = _update_fence_state(line, fence_state)
            if is_fence_line or fence_state is not None:
                current_entries.append((line_no, line))
                continue

            heading_match = _HEADING_RE.match(line)
            if heading_match:
                if current_entries:
                    sections.append((current_heading_path, current_entries))
                    current_entries = []

                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                if level == 1 and first_h1 is None:
                    first_h1 = heading_text
                if level <= 2:
                    outline_headings.append(heading_text)

                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_text))
                current_heading_path = " > ".join(
                    text for _, text in heading_stack
                )
                current_entries.append((line_no, line))
                continue

            current_entries.append((line_no, line))

        if current_entries:
            sections.append((current_heading_path, current_entries))

        raw_title = frontmatter.get("title")
        if isinstance(raw_title, str) and raw_title.strip():
            title = raw_title.strip()
        elif first_h1:
            title = first_h1
        else:
            title = Path(rel_path).stem

        tags = _normalize_tags(frontmatter.get("tags"))

        raw_summary = frontmatter.get("summary") or frontmatter.get("description")
        if isinstance(raw_summary, str) and raw_summary.strip():
            summary = re.sub(r"\s+", " ", raw_summary.strip())
        else:
            summary = _extract_fallback_summary(lines, body_start_idx)

        chunks: list[KnowledgeChunk] = []
        seen_chunk_ids: set[str] = set()
        for heading_path, entries in sections:
            for sub_entries in self._split_section(entries):
                trimmed = _trim_blank_edges(sub_entries)
                if not trimmed:
                    continue
                start_line = trimmed[0][0]
                end_line = trimmed[-1][0]
                chunk_id = f"{rel_path}:{start_line}-{end_line}"
                if chunk_id in seen_chunk_ids:
                    continue
                seen_chunk_ids.add(chunk_id)
                chunks.append(
                    KnowledgeChunk(
                        chunk_id=chunk_id,
                        rel_path=rel_path,
                        title=title,
                        heading_path=heading_path,
                        tags=tags,
                        start_line=start_line,
                        end_line=end_line,
                        content="\n".join(text for _, text in trimmed),
                    )
                )

        meta = DocumentMeta(
            rel_path=rel_path,
            title=title,
            tags=tags,
            summary=summary,
            headings=tuple(outline_headings),
            mtime=mtime,
            content_hash=content_hash,
            line_count=line_count,
            chunk_count=len(chunks),
        )
        return meta, chunks

    def _split_section(
        self,
        entries: list[tuple[int, str]],
    ) -> list[list[tuple[int, str]]]:
        trimmed = _trim_blank_edges(entries)
        if not trimmed:
            return []

        total_chars = sum(len(text) + 1 for _, text in trimmed)
        if total_chars <= self.max_chunk_chars:
            return [trimmed]

        result: list[list[tuple[int, str]]] = []
        cursor = 0
        total = len(trimmed)

        while cursor < total:
            char_count = 0
            end = cursor
            last_blank: int | None = None

            while end < total:
                line_len = len(trimmed[end][1]) + 1
                if end > cursor and char_count + line_len > self.max_chunk_chars:
                    break
                char_count += line_len
                if not trimmed[end][1].strip() and char_count >= self.max_chunk_chars // 2:
                    last_blank = end
                end += 1

            # 优先切在空行段落边界，避免截断段落中间。
            if end < total and last_blank is not None and last_blank > cursor:
                cut = last_blank
            else:
                cut = max(cursor + 1, end)

            window = trimmed[cursor:cut]
            if window:
                result.append(window)

            if cut >= total:
                break

            next_cursor = cut - self.overlap_lines
            if next_cursor <= cursor:
                next_cursor = cut
            cursor = next_cursor

        return result

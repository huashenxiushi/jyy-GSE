"""个人 Markdown 知识库统一数据契约。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DocumentMeta:
    """单篇知识库文档的元数据。"""

    rel_path: str
    title: str
    tags: tuple[str, ...]
    summary: str
    headings: tuple[str, ...]
    mtime: float
    content_hash: str
    line_count: int
    chunk_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "title": self.title,
            "tags": list(self.tags),
            "summary": self.summary,
            "headings": list(self.headings),
            "mtime": self.mtime,
            "content_hash": self.content_hash,
            "line_count": self.line_count,
            "chunk_count": self.chunk_count,
        }


@dataclass(frozen=True)
class KnowledgeChunk:
    """切分后的知识块，携带精确 1-based 原文起止行号。"""

    chunk_id: str
    rel_path: str
    title: str
    heading_path: str
    tags: tuple[str, ...]
    start_line: int
    end_line: int
    content: str


@dataclass(frozen=True)
class SearchHit:
    """单条检索命中结果与标准溯源标识。"""

    chunk: KnowledgeChunk
    score: float
    snippet: str
    citation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "citation": self.citation,
            "rel_path": self.chunk.rel_path,
            "title": self.chunk.title,
            "heading_path": self.chunk.heading_path,
            "tags": list(self.chunk.tags),
            "start_line": self.chunk.start_line,
            "end_line": self.chunk.end_line,
            "score": self.score,
            "snippet": self.snippet,
            "content": self.chunk.content,
        }


@dataclass(frozen=True)
class IndexStats:
    """一次增量或全量同步的统计结果。"""

    total_docs: int
    indexed_docs: int
    skipped_docs: int
    removed_docs: int
    total_chunks: int
    index_md_updated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_docs": self.total_docs,
            "indexed_docs": self.indexed_docs,
            "skipped_docs": self.skipped_docs,
            "removed_docs": self.removed_docs,
            "total_chunks": self.total_chunks,
            "index_md_updated": self.index_md_updated,
        }


@dataclass(frozen=True)
class DocumentView:
    """原文按行切片视图，供 API 与 Notebook 面板展示。"""

    meta: DocumentMeta
    start_line: int
    end_line: int
    total_lines: int
    lines: tuple[tuple[int, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "meta": self.meta.to_dict(),
            "start_line": self.start_line,
            "end_line": self.end_line,
            "total_lines": self.total_lines,
            "lines": [
                {"line": line_no, "text": text} for line_no, text in self.lines
            ],
        }

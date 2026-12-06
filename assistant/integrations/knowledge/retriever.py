"""检索后端协议与中文友好、可自愈的 SQLite FTS5 实现。"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Protocol

from assistant.integrations.knowledge.models import (
    DocumentMeta,
    KnowledgeChunk,
    SearchHit,
)

SCHEMA_VERSION = "1"
_TOKEN_RUN_RE = re.compile(
    r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*|[\u4e00-\u9fff]+"
)
_CJK_RUN_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_SUBTOKEN_SPLIT_RE = re.compile(r"[._-]+")
_SNIPPET_MAX_CHARS = 280


def tokenize_for_fts(text: str) -> str:
    """将中英文文本切分为适配 FTS5 的空格 token 串（索引写入用）。

    - 英文/数字术语保留完整词并补充下划线/连字符拆分子词（如 read_file -> read_file read file）；
    - 连续中文产出单字 + 相邻 2-gram（如 选课指南 -> 选 课 指 南 选课 课指 指南），
      兼容单字、2 字词与长句查询，零第三方依赖。
    """
    tokens: list[str] = []
    for match in _TOKEN_RUN_RE.finditer(text):
        run = match.group(0)
        if _CJK_RUN_RE.match(run):
            for ch in run:
                tokens.append(ch)
            if len(run) >= 2:
                for idx in range(len(run) - 1):
                    tokens.append(run[idx : idx + 2])
        else:
            lowered = run.lower()
            tokens.append(lowered)
            parts = [part for part in _SUBTOKEN_SPLIT_RE.split(lowered) if part]
            if len(parts) > 1:
                tokens.extend(parts)
    return " ".join(tokens)


def extract_query_tokens(query: str) -> list[str]:
    """将用户查询转为去重后的高精度检索 token 列表。

    对于长度 >= 2 的中文串只提取相邻 2-gram，避免“选择...课程”被误匹配为“选课”。
    """
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(token: str) -> None:
        if token and token not in seen:
            seen.add(token)
            tokens.append(token)

    for match in _TOKEN_RUN_RE.finditer(query):
        run = match.group(0)
        if _CJK_RUN_RE.match(run):
            if len(run) == 1:
                _add(run)
            else:
                for idx in range(len(run) - 1):
                    _add(run[idx : idx + 2])
        else:
            _add(run.lower())

    return tokens


def _quote_fts_token(token: str) -> str:
    escaped = token.replace('"', '""')
    return f'"{escaped}"'


def _build_snippet(content: str, query_tokens: list[str]) -> str:
    compact = re.sub(r"\s+", " ", content).strip()
    if len(compact) <= _SNIPPET_MAX_CHARS:
        return compact

    lowered = compact.lower()
    hit_pos = -1
    for token in query_tokens:
        pos = lowered.find(token.lower())
        if pos != -1 and (hit_pos == -1 or pos < hit_pos):
            hit_pos = pos

    if hit_pos == -1 or hit_pos < _SNIPPET_MAX_CHARS // 3:
        return compact[: _SNIPPET_MAX_CHARS - 1].rstrip() + "…"

    start = max(0, hit_pos - 60)
    end = min(len(compact), start + _SNIPPET_MAX_CHARS)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(compact) else ""
    return f"{prefix}{compact[start:end].strip()}{suffix}"


class KnowledgeRetriever(Protocol):
    """统一检索后端协议；未来接入向量或混合检索只需实现该协议。"""

    def list_documents(self) -> list[DocumentMeta]: ...

    def get_document_meta(self, rel_path: str) -> DocumentMeta | None: ...

    def upsert_document(
        self,
        meta: DocumentMeta,
        chunks: list[KnowledgeChunk],
    ) -> None: ...

    def update_document_mtime(self, rel_path: str, mtime: float) -> None: ...

    def remove_document(self, rel_path: str) -> bool: ...

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        tags: list[str] | None = None,
        path_prefix: str | None = None,
    ) -> list[SearchHit]: ...

    def count_chunks(self) -> int: ...

    def clear(self) -> None: ...

    def close(self) -> None: ...


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    rel_path TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    tags_json TEXT NOT NULL,
    summary TEXT NOT NULL,
    headings_json TEXT NOT NULL,
    mtime REAL NOT NULL,
    content_hash TEXT NOT NULL,
    line_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    rel_path TEXT NOT NULL,
    title TEXT NOT NULL,
    heading_path TEXT NOT NULL,
    tags_json TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    content TEXT NOT NULL,
    FOREIGN KEY (rel_path) REFERENCES documents(rel_path) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_rel_path ON chunks(rel_path);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    title_tokens,
    heading_tokens,
    tags_tokens,
    content_tokens,
    tokenize='unicode61'
);
"""


class SQLiteFTSRetriever:
    """基于 Python 标准库 sqlite3 + FTS5 的线程安全检索后端（损坏自动重建）。"""

    def __init__(self, db_path: str | Path) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path).resolve() if not self._is_memory else Path(":memory:")
        self._lock = threading.RLock()
        self._conn = self._open_and_init()

    def _open_connection(self) -> sqlite3.Connection:
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            ":memory:" if self._is_memory else str(self.db_path),
            check_same_thread=False,
        )
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            if not self._is_memory:
                conn.execute("PRAGMA journal_mode = WAL;")
        except Exception:
            conn.close()
            raise
        return conn

    def _unlink_db_files(self) -> None:
        if self._is_memory:
            return
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{self.db_path}{suffix}")
            if candidate.exists():
                candidate.unlink(missing_ok=True)

    def _open_and_init(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = None
        try:
            conn = self._open_connection()
            self._ensure_schema(conn)
            return conn
        except sqlite3.DatabaseError:
            if conn is not None:
                conn.close()
            if self._is_memory:
                raise
            self._unlink_db_files()
            conn = self._open_connection()
            self._ensure_schema(conn)
            return conn

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        try:
            row = conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'schema_version'"
            ).fetchone()
            version = row["value"] if row is not None else None
        except sqlite3.OperationalError:
            version = None

        if version is not None and version != SCHEMA_VERSION:
            with conn:
                conn.executescript(
                    """
                    DROP TABLE IF EXISTS chunks_fts;
                    DROP TABLE IF EXISTS chunks;
                    DROP TABLE IF EXISTS documents;
                    DROP TABLE IF EXISTS schema_meta;
                    """
                )

        with conn:
            conn.executescript(_SCHEMA_SQL)
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_version', ?)",
                (SCHEMA_VERSION,),
            )

    @staticmethod
    def _row_to_meta(row: sqlite3.Row) -> DocumentMeta:
        return DocumentMeta(
            rel_path=row["rel_path"],
            title=row["title"],
            tags=tuple(json.loads(row["tags_json"])),
            summary=row["summary"],
            headings=tuple(json.loads(row["headings_json"])),
            mtime=float(row["mtime"]),
            content_hash=row["content_hash"],
            line_count=int(row["line_count"]),
            chunk_count=int(row["chunk_count"]),
        )

    def list_documents(self) -> list[DocumentMeta]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY rel_path ASC"
            ).fetchall()
            return [self._row_to_meta(row) for row in rows]

    def get_document_meta(self, rel_path: str) -> DocumentMeta | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE rel_path = ?",
                (rel_path,),
            ).fetchone()
            return self._row_to_meta(row) if row is not None else None

    def upsert_document(
        self,
        meta: DocumentMeta,
        chunks: list[KnowledgeChunk],
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                DELETE FROM chunks_fts
                WHERE chunk_id IN (
                    SELECT chunk_id FROM chunks WHERE rel_path = ?
                )
                """,
                (meta.rel_path,),
            )
            self._conn.execute(
                "DELETE FROM chunks WHERE rel_path = ?",
                (meta.rel_path,),
            )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO documents (
                    rel_path, title, tags_json, summary, headings_json,
                    mtime, content_hash, line_count, chunk_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meta.rel_path,
                    meta.title,
                    json.dumps(list(meta.tags), ensure_ascii=False),
                    meta.summary,
                    json.dumps(list(meta.headings), ensure_ascii=False),
                    meta.mtime,
                    meta.content_hash,
                    meta.line_count,
                    len(chunks),
                ),
            )
            for chunk in chunks:
                self._conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, rel_path, title, heading_path, tags_json,
                        start_line, end_line, content
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.rel_path,
                        chunk.title,
                        chunk.heading_path,
                        json.dumps(list(chunk.tags), ensure_ascii=False),
                        chunk.start_line,
                        chunk.end_line,
                        chunk.content,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO chunks_fts (
                        chunk_id, title_tokens, heading_tokens, tags_tokens, content_tokens
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        tokenize_for_fts(chunk.title),
                        tokenize_for_fts(chunk.heading_path),
                        tokenize_for_fts(" ".join(chunk.tags)),
                        tokenize_for_fts(chunk.content),
                    ),
                )

    def update_document_mtime(self, rel_path: str, mtime: float) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE documents SET mtime = ? WHERE rel_path = ?",
                (mtime, rel_path),
            )

    def remove_document(self, rel_path: str) -> bool:
        with self._lock, self._conn:
            self._conn.execute(
                """
                DELETE FROM chunks_fts
                WHERE chunk_id IN (
                    SELECT chunk_id FROM chunks WHERE rel_path = ?
                )
                """,
                (rel_path,),
            )
            cursor = self._conn.execute(
                "DELETE FROM documents WHERE rel_path = ?",
                (rel_path,),
            )
            return cursor.rowcount > 0

    def _run_fts_query(
        self,
        match_expr: str,
        *,
        limit: int,
        path_prefix: str | None,
        required_tags: set[str] | None = None,
    ) -> list[sqlite3.Row]:
        params: list[object] = [match_expr]
        where_clauses = ["chunks_fts MATCH ?"]
        if path_prefix:
            normalized_prefix = path_prefix.replace("\\", "/").lstrip("/")
            escaped_prefix = (
                normalized_prefix.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            where_clauses.append("c.rel_path LIKE ? ESCAPE '\\'")
            params.append(f"{escaped_prefix}%")
        if required_tags:
            for tag in sorted(required_tags):
                where_clauses.append(
                    "EXISTS (SELECT 1 FROM json_each(c.tags_json) WHERE lower(value) = ?)"
                )
                params.append(tag)
        params.append(limit)

        sql = f"""
            SELECT
                c.chunk_id,
                c.rel_path,
                c.title,
                c.heading_path,
                c.tags_json,
                c.start_line,
                c.end_line,
                c.content,
                bm25(chunks_fts, 0.0, 4.0, 3.0, 2.5, 1.0) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
            WHERE {' AND '.join(where_clauses)}
            ORDER BY rank ASC
            LIMIT ?
        """
        return self._conn.execute(sql, params).fetchall()

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        tags: list[str] | None = None,
        path_prefix: str | None = None,
    ) -> list[SearchHit]:
        if top_k <= 0 or not query or not query.strip():
            return []

        tokens = extract_query_tokens(query)
        if not tokens:
            return []

        required_tags = {tag.strip().lower() for tag in (tags or []) if tag.strip()}

        quoted = [_quote_fts_token(token) for token in tokens]
        and_expr = " AND ".join(quoted)

        with self._lock:
            rows = self._run_fts_query(
                and_expr,
                limit=top_k,
                path_prefix=path_prefix,
                required_tags=required_tags,
            )
            seen_ids = {row["chunk_id"] for row in rows}

            if len(rows) < top_k and len(quoted) > 1:
                or_expr = " OR ".join(quoted)
                extra_rows = self._run_fts_query(
                    or_expr,
                    limit=top_k + len(rows),
                    path_prefix=path_prefix,
                    required_tags=required_tags,
                )
                for row in extra_rows:
                    if row["chunk_id"] not in seen_ids:
                        rows.append(row)
                        seen_ids.add(row["chunk_id"])
                        if len(rows) >= top_k:
                            break

        hits: list[SearchHit] = []
        for row in rows[:top_k]:
            chunk_tags = tuple(json.loads(row["tags_json"]))
            chunk = KnowledgeChunk(
                chunk_id=row["chunk_id"],
                rel_path=row["rel_path"],
                title=row["title"],
                heading_path=row["heading_path"],
                tags=chunk_tags,
                start_line=int(row["start_line"]),
                end_line=int(row["end_line"]),
                content=row["content"],
            )
            raw_rank = float(row["rank"])
            score = round(max(0.0, -raw_rank), 4)
            hits.append(
                SearchHit(
                    chunk=chunk,
                    score=score,
                    snippet=_build_snippet(chunk.content, tokens),
                    citation=f"knowledge/{chunk.rel_path}:{chunk.start_line}-{chunk.end_line}",
                )
            )

        return hits

    def count_chunks(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
            return int(row["cnt"]) if row is not None else 0

    def clear(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks_fts")
            self._conn.execute("DELETE FROM chunks")
            self._conn.execute("DELETE FROM documents")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

"""纯 JSONL 会话存档：追加写入、容错恢复与历史管理。"""

from __future__ import annotations

import json
import re
import secrets
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from assistant.core.context import COMPACT_BRIDGE_ACK
from assistant.core.conversation import (
    ConversationManager,
    Message,
    ToolResultBlock,
    ToolUseBlock,
)

DEFAULT_SESSIONS_DIR = Path(".assistant/sessions")
COMPACT_BOUNDARY_TYPE = "compact_boundary"
_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_META_FILENAME = "_meta.json"
_UNSET = object()


def generate_session_id() -> str:
    """生成按字典序即按时间排序的会话 ID。"""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(2)}"


def message_to_record(message: Message, ts: float | None = None) -> dict[str, Any]:
    """把一条 Message 编码为 JSONL 记录（不落盘 thinking signature）。"""
    record: dict[str, Any] = {
        "role": message.role,
        "content": message.content,
        "ts": time.time() if ts is None else ts,
    }
    if message.thinking:
        record["thinking"] = message.thinking
    if message.tool_uses:
        record["tool_uses"] = [
            {
                "tool_use_id": tool_use.tool_use_id,
                "tool_name": tool_use.tool_name,
                "arguments": tool_use.arguments,
            }
            for tool_use in message.tool_uses
        ]
    if message.tool_results:
        record["tool_results"] = [
            {
                "tool_use_id": result.tool_use_id,
                "tool_name": result.tool_name,
                "content": result.content,
                "is_error": result.is_error,
            }
            for result in message.tool_results
        ]
    return record


def record_to_message(line: str) -> tuple[Message, float] | None:
    """解析一行 JSONL；损坏行/非法行一律返回 None。"""
    try:
        data = json.loads(line)
        if not isinstance(data, dict):
            return None

        role = data.get("role")
        if role not in ("user", "assistant"):
            return None

        ts = data.get("ts")
        if not isinstance(ts, (int, float)):
            return None

        content = data.get("content", "")
        if not isinstance(content, str):
            return None

        thinking = data.get("thinking")
        if thinking is not None and not isinstance(thinking, str):
            return None

        raw_tool_uses = data.get("tool_uses", [])
        if not isinstance(raw_tool_uses, list):
            return None
        tool_uses: list[ToolUseBlock] = []
        for item in raw_tool_uses:
            if not isinstance(item, dict):
                return None
            arguments = item["arguments"]
            if not isinstance(arguments, dict):
                return None
            tool_uses.append(
                ToolUseBlock(
                    tool_use_id=str(item["tool_use_id"]),
                    tool_name=str(item["tool_name"]),
                    arguments=dict(arguments),
                )
            )

        raw_tool_results = data.get("tool_results", [])
        if not isinstance(raw_tool_results, list):
            return None
        tool_results: list[ToolResultBlock] = []
        for item in raw_tool_results:
            if not isinstance(item, dict):
                return None
            tool_results.append(
                ToolResultBlock(
                    tool_use_id=str(item["tool_use_id"]),
                    tool_name=str(item["tool_name"]),
                    content=str(item["content"]),
                    is_error=bool(item.get("is_error", False)),
                )
            )

        message = Message(
            role=role,
            content=content,
            thinking=thinking,
            tool_uses=tuple(tool_uses),
            tool_results=tuple(tool_results),
        )
        return message, float(ts)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


@dataclass(frozen=True)
class ProjectRecord:
    """项目分组（可选绑定独立本地代码目录）。"""

    project_id: str
    name: str
    path: str = ""
    created_at: float = 0.0


@dataclass(frozen=True)
class SessionSummary:
    session_id: str
    title: str
    message_count: int
    created_at: float
    updated_at: float
    pinned: bool = False
    project_id: str | None = None


def _parse_compact_boundary(
    line: str,
) -> tuple[str, str, tuple[Message, ...]] | None:
    """解析一行 compact_boundary 记录；非边界或损坏记录返回 None。"""
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get("type") != COMPACT_BOUNDARY_TYPE:
        return None

    content = data.get("content")
    if not isinstance(content, dict):
        return None
    summary = content.get("summary")
    summary_content = content.get("summary_content", "")
    if not isinstance(summary, str) or not isinstance(summary_content, str):
        return None

    raw_keep = content.get("keep", [])
    if not isinstance(raw_keep, list):
        return None
    keep: list[Message] = []
    for item in raw_keep:
        if not isinstance(item, dict):
            return None
        parsed = record_to_message(json.dumps(item, ensure_ascii=False))
        if parsed is None:
            return None
        keep.append(parsed[0])
    return summary, summary_content, tuple(keep)


@dataclass(frozen=True)
class Session:
    """单个会话，对应一个 JSONL 文件。"""

    session_id: str
    path: Path

    def _append_record(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            handle.flush()

    def append_message(self, message: Message) -> None:
        self._append_record(message_to_record(message))

    def append_compact_boundary(
        self,
        summary: str,
        keep: Sequence[Message],
        summary_content: str = "",
    ) -> None:
        """追加一条压缩边界记录；磁盘上先前的完整日志保持不动（供审计）。"""
        self._append_record(
            {
                "type": COMPACT_BOUNDARY_TYPE,
                "role": "system",
                "content": {
                    "summary": summary,
                    "summary_content": summary_content,
                    "keep": [message_to_record(message) for message in keep],
                },
                "ts": time.time(),
            }
        )

    def load_messages(self) -> list[Message]:
        """从最后一条 compact_boundary 展开；无边界时行为与原来完全一致。"""
        return [message for message, _ in self.load_messages_with_timestamps()]

    def load_timestamps(self) -> list[float | None]:
        """返回与 load_messages() 一一对应的消息 Unix 时间戳列表。"""
        return [ts for _, ts in self.load_messages_with_timestamps()]

    def load_messages_with_timestamps(self) -> list[tuple[Message, float | None]]:
        """从最后一条 compact_boundary 展开消息及其原始记录时间戳。"""
        if not self.path.is_file():
            return []

        entries: list[tuple[int, Message, float]] = []
        boundary_index = -1
        boundary: tuple[str, str, tuple[Message, ...]] | None = None

        for index, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines()
        ):
            if not line.strip():
                continue
            parsed_boundary = _parse_compact_boundary(line)
            if parsed_boundary is not None:
                boundary_index = index
                boundary = parsed_boundary
                continue
            parsed = record_to_message(line)
            if parsed is not None:
                entries.append((index, parsed[0], parsed[1]))

        if boundary is None:
            return [(message, ts) for _, message, ts in entries]

        summary, summary_content, keep = boundary
        if not summary_content:
            summary_content = (
                "本次会话延续自之前的对话，因上下文空间不足进行了压缩。"
                "以下是早期对话的摘要：\n\n" + summary
            )
        rebuilt: list[tuple[Message, float | None]] = [
            (Message(role="user", content=summary_content), None)
        ]
        if keep and keep[0].role == "user":
            rebuilt.append((Message(role="assistant", content=COMPACT_BRIDGE_ACK), None))
        rebuilt.extend((message, None) for message in keep)
        rebuilt.extend(
            (message, ts)
            for index, message, ts in entries
            if index > boundary_index
        )
        return rebuilt

    def pop_last_record(self) -> bool:
        """仅移除 JSONL 最后一行非空记录，保留更早的审计日志与 compact_boundary。"""
        if not self.path.is_file():
            return False
        lines = self.path.read_text(encoding="utf-8").splitlines()
        for index in range(len(lines) - 1, -1, -1):
            if not lines[index].strip():
                continue
            del lines[index]
            content = "\n".join(lines)
            if content:
                content += "\n"
            self.path.write_text(content, encoding="utf-8")
            return True
        return False

    def pop_last_turn(self) -> str | None:
        """整轮移除最后一条普通用户消息及其后的所有记录，保护 compact_boundary 不越界。"""
        if not self.path.is_file():
            return None
        lines = self.path.read_text(encoding="utf-8").splitlines()
        last_boundary_index = -1
        for index, line in enumerate(lines):
            if line.strip() and _parse_compact_boundary(line) is not None:
                last_boundary_index = index

        for index in range(len(lines) - 1, last_boundary_index, -1):
            line = lines[index]
            if not line.strip():
                continue
            parsed = record_to_message(line)
            if parsed is None:
                continue
            message, _ = parsed
            if message.role == "user" and not message.tool_results:
                remaining = lines[:index]
                content = "\n".join(remaining)
                if content:
                    content += "\n"
                self.path.write_text(content, encoding="utf-8")
                return message.content
        return None

    def clear(self) -> None:
        if self.path.exists():
            self.path.write_text("", encoding="utf-8")


class SessionManager:
    """管理 `.assistant/sessions/*.jsonl` 与轻量化 `_meta.json` 置顶/项目元数据。"""

    def __init__(self, sessions_dir: str | Path = DEFAULT_SESSIONS_DIR) -> None:
        self.sessions_dir = Path(sessions_dir)

    @property
    def _meta_path(self) -> Path:
        return self.sessions_dir / _META_FILENAME

    def _read_meta(self) -> dict[str, Any]:
        if not self._meta_path.is_file():
            return {"projects": [], "sessions": {}}
        try:
            raw = json.loads(self._meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"projects": [], "sessions": {}}
        if not isinstance(raw, dict):
            return {"projects": [], "sessions": {}}
        projects = raw.get("projects")
        sessions = raw.get("sessions")
        return {
            "projects": projects if isinstance(projects, list) else [],
            "sessions": sessions if isinstance(sessions, dict) else {},
        }

    def _write_meta(self, data: dict[str, Any]) -> None:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._meta_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self._meta_path)

    def list_projects(self) -> list[ProjectRecord]:
        meta = self._read_meta()
        records: list[ProjectRecord] = []
        for item in meta["projects"]:
            if not isinstance(item, dict):
                continue
            pid = str(item.get("project_id") or "").strip()
            name = str(item.get("name") or "").strip()
            if not pid or not name:
                continue
            records.append(
                ProjectRecord(
                    project_id=pid,
                    name=name,
                    path=str(item.get("path") or ""),
                    created_at=float(item.get("created_at") or 0.0),
                )
            )
        return records

    def get_project(self, project_id: str) -> ProjectRecord | None:
        for record in self.list_projects():
            if record.project_id == project_id:
                return record
        return None

    def create_project(self, name: str = "", path: str = "") -> ProjectRecord:
        clean_path = (path or "").strip()
        resolved_path = ""
        if clean_path:
            candidate = Path(clean_path).expanduser().resolve()
            if not candidate.is_dir():
                raise ValueError(f"本地目录不存在或不是文件夹: {clean_path}")
            resolved_path = str(candidate)

        clean_name = (name or "").strip()
        if not clean_name and resolved_path:
            clean_name = Path(resolved_path).name
        if not clean_name:
            raise ValueError("项目名称不能为空")

        meta = self._read_meta()
        project_id = f"proj-{secrets.token_hex(4)}"
        record = ProjectRecord(
            project_id=project_id,
            name=clean_name[:60],
            path=resolved_path,
            created_at=time.time(),
        )
        meta["projects"].append(
            {
                "project_id": record.project_id,
                "name": record.name,
                "path": record.path,
                "created_at": record.created_at,
            }
        )
        self._write_meta(meta)
        return record

    def delete_project(self, project_id: str) -> bool:
        meta = self._read_meta()
        before = len(meta["projects"])
        meta["projects"] = [
            item
            for item in meta["projects"]
            if not (
                isinstance(item, dict)
                and item.get("project_id") == project_id
            )
        ]
        if len(meta["projects"]) == before:
            return False

        # 删除项目只解绑其下会话，使其回到「最近」，绝不删聊天记录。
        for entry in meta["sessions"].values():
            if (
                isinstance(entry, dict)
                and entry.get("project_id") == project_id
            ):
                entry["project_id"] = None
        self._write_meta(meta)
        return True

    def get_session_meta(self, session_id: str) -> dict[str, Any]:
        meta = self._read_meta()
        raw = meta["sessions"].get(session_id)
        if not isinstance(raw, dict):
            return {"pinned": False, "project_id": None}
        project_id = raw.get("project_id")
        if project_id is not None and self.get_project(str(project_id)) is None:
            project_id = None
        return {
            "pinned": bool(raw.get("pinned", False)),
            "project_id": str(project_id) if project_id else None,
        }

    def update_session_meta(
        self,
        session_id: str,
        *,
        pinned: bool | None = None,
        project_id: Any = _UNSET,
    ) -> dict[str, Any]:
        if self.get_session(session_id) is None:
            raise FileNotFoundError(f"Session not found: {session_id}")

        meta = self._read_meta()
        entry = meta["sessions"].get(session_id)
        if not isinstance(entry, dict):
            entry = {"pinned": False, "project_id": None}

        if pinned is not None:
            entry["pinned"] = bool(pinned)

        if project_id is not _UNSET:
            if project_id is None or str(project_id).strip() == "":
                entry["project_id"] = None
            else:
                pid = str(project_id).strip()
                valid_ids = {
                    str(item.get("project_id"))
                    for item in meta["projects"]
                    if isinstance(item, dict)
                }
                if pid not in valid_ids:
                    raise ValueError(f"项目不存在: {pid}")
                entry["project_id"] = pid

        meta["sessions"][session_id] = entry
        self._write_meta(meta)
        return {
            "pinned": bool(entry.get("pinned", False)),
            "project_id": entry.get("project_id"),
        }

    def create_session(self, *, project_id: str | None = None) -> Session:
        if project_id is not None:
            pid = project_id.strip()
            if pid and self.get_project(pid) is None:
                raise ValueError(f"项目不存在: {pid}")
            project_id = pid or None

        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(10):
            session_id = generate_session_id()
            path = self.sessions_dir / f"{session_id}.jsonl"
            try:
                path.touch(exist_ok=False)
            except FileExistsError:
                continue
            session = Session(session_id=session_id, path=path)
            if project_id is not None:
                self.update_session_meta(session_id, project_id=project_id)
            return session
        raise RuntimeError("无法生成唯一的会话 ID")

    def get_session(self, session_id: str) -> Session | None:
        if not _SESSION_ID_PATTERN.fullmatch(session_id or ""):
            return None
        path = self.sessions_dir / f"{session_id}.jsonl"
        if not path.is_file():
            return None
        return Session(session_id=session_id, path=path)

    def load_into_conversation(
        self,
        session_id: str,
        conversation: ConversationManager,
    ) -> Session:
        session = self.get_session(session_id)
        if session is None:
            raise FileNotFoundError(f"Session not found: {session_id}")

        messages = session.load_messages()
        conversation.clear()
        for message in messages:
            if message.tool_results:
                conversation.add_tool_results_message(list(message.tool_results))
            elif message.role == "user":
                if not message.content.strip():
                    continue
                conversation.add_user_message(message.content)
            else:
                conversation.add_assistant_message(
                    message.content,
                    message.thinking,
                    tool_uses=list(message.tool_uses),
                )
        return session

    def list_sessions(self) -> list[SessionSummary]:
        if not self.sessions_dir.is_dir():
            return []

        meta = self._read_meta()
        valid_projects = {
            str(item.get("project_id"))
            for item in meta["projects"]
            if isinstance(item, dict) and item.get("project_id")
        }
        session_metas = meta["sessions"]

        summaries: list[SessionSummary] = []
        for path in self.sessions_dir.glob("*.jsonl"):
            session_id = path.stem
            if not _SESSION_ID_PATTERN.fullmatch(session_id):
                continue

            messages: list[Message] = []
            timestamps: list[float] = []
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    parsed = record_to_message(line)
                    if parsed is None:
                        continue
                    message, ts = parsed
                    messages.append(message)
                    timestamps.append(ts)
                stat = path.stat()
            except OSError:
                continue

            title = "新会话"
            for message in messages:
                if message.role == "user" and message.content.strip():
                    title = message.content.strip()[:40]
                    break

            raw_meta = session_metas.get(session_id)
            pinned = bool(raw_meta.get("pinned", False)) if isinstance(raw_meta, dict) else False
            pid = (
                str(raw_meta.get("project_id"))
                if isinstance(raw_meta, dict) and raw_meta.get("project_id")
                else None
            )
            if pid not in valid_projects:
                pid = None

            summaries.append(
                SessionSummary(
                    session_id=session_id,
                    title=title,
                    message_count=len(messages),
                    created_at=timestamps[0] if timestamps else stat.st_mtime,
                    updated_at=timestamps[-1] if timestamps else stat.st_mtime,
                    pinned=pinned,
                    project_id=pid,
                )
            )

        summaries.sort(key=lambda summary: summary.updated_at, reverse=True)
        return summaries

    def delete_session(self, session_id: str) -> bool:
        session = self.get_session(session_id)
        if session is None:
            return False
        session.path.unlink()
        if self._meta_path.is_file():
            meta = self._read_meta()
            if session_id in meta["sessions"]:
                meta["sessions"].pop(session_id, None)
                self._write_meta(meta)
        return True

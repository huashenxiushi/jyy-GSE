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
class SessionSummary:
    session_id: str
    title: str
    message_count: int
    created_at: float
    updated_at: float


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
        if not self.path.is_file():
            return []

        entries: list[tuple[int, Message]] = []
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
                entries.append((index, parsed[0]))

        if boundary is None:
            return [message for _, message in entries]

        summary, summary_content, keep = boundary
        if not summary_content:
            summary_content = (
                "本次会话延续自之前的对话，因上下文空间不足进行了压缩。"
                "以下是早期对话的摘要：\n\n" + summary
            )
        rebuilt = [Message(role="user", content=summary_content)]
        if keep and keep[0].role == "user":
            rebuilt.append(Message(role="assistant", content=COMPACT_BRIDGE_ACK))
        rebuilt.extend(keep)
        rebuilt.extend(
            message
            for index, message in entries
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

    def clear(self) -> None:
        if self.path.exists():
            self.path.write_text("", encoding="utf-8")


class SessionManager:
    """管理 `.assistant/sessions/*.jsonl`，无独立 meta 文件。"""

    def __init__(self, sessions_dir: str | Path = DEFAULT_SESSIONS_DIR) -> None:
        self.sessions_dir = Path(sessions_dir)

    def create_session(self) -> Session:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(10):
            session_id = generate_session_id()
            path = self.sessions_dir / f"{session_id}.jsonl"
            try:
                path.touch(exist_ok=False)
            except FileExistsError:
                continue
            return Session(session_id=session_id, path=path)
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

            summaries.append(
                SessionSummary(
                    session_id=session_id,
                    title=title,
                    message_count=len(messages),
                    created_at=timestamps[0] if timestamps else stat.st_mtime,
                    updated_at=timestamps[-1] if timestamps else stat.st_mtime,
                )
            )

        summaries.sort(key=lambda summary: summary.updated_at, reverse=True)
        return summaries

    def delete_session(self, session_id: str) -> bool:
        session = self.get_session(session_id)
        if session is None:
            return False
        session.path.unlink()
        return True

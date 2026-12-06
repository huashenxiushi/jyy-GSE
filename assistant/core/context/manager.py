"""两层上下文压缩引擎：Layer 1 大结果落盘 + Layer 2 结构化摘要。

Layer 1 在工具结果进入对话历史之前完成单条/聚合溢写，历史一经写入即为终态，
保护 Prompt Cache 前缀稳定。Layer 2 基于真实 API 用量锚点判断阈值，调用禁用
工具的 LLM 生成结构化摘要，保留近期尾部原文与恢复快照。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from assistant.core.conversation import (
    CHARS_PER_TOKEN,
    ConversationManager,
    Message,
    ToolResultBlock,
    estimate_tokens,
)
from assistant.core.events import TextDelta

# ---------------------------------------------------------------------------
# 核心常量
# ---------------------------------------------------------------------------

SINGLE_RESULT_SPILL_CHARS = 50_000
AGGREGATE_CHAR_LIMIT = 200_000
PREVIEW_CHARS = 2_000
SUMMARY_OUTPUT_RESERVE = 20_000
AUTO_COMPACT_SAFETY_MARGIN = 13_000
MANUAL_COMPACT_SAFETY_MARGIN = 3_000
KEEP_RECENT_TOKENS = 10_000
MIN_KEEP_MESSAGES = 5
KEEP_MAX_TOKENS = 40_000
MIN_SUMMARIZE_PREFIX_TOKENS = 2_000
RECOVERY_FILE_LIMIT = 5
RECOVERY_TOKENS_PER_FILE = 5_000
RECOVERY_SKILLS_BUDGET = 25_000
RECOVERY_TOKENS_PER_SKILL = 5_000
PERSISTED_TAG = "<persisted-output>"
COMPACT_BRIDGE_ACK = "收到，我已了解以上早期对话摘要，将继续基于后续记录协助你。"

_SAFE_ID_PATTERN = re.compile(r"[^A-Za-z0-9_-]")
_SUMMARY_EXCERPT_CHARS = 4_000
_MAX_SUMMARY_ATTEMPTS = 3


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompactBoundary:
    """Layer 2 压缩的结构化结果，由上层持久化为 JSONL compact_boundary。"""

    summary: str
    keep: tuple[Message, ...]
    summary_content: str


@dataclass(frozen=True)
class CompactEvent:
    """一次成功压缩的前后 token 与边界数据。"""

    before_tokens: int
    after_tokens: int
    boundary: CompactBoundary


@dataclass(frozen=True)
class FileReadRecord:
    path: str
    content: str
    timestamp: float


@dataclass(frozen=True)
class SkillInvocationRecord:
    name: str
    body: str
    timestamp: float


# ---------------------------------------------------------------------------
# Layer 1：大结果落盘与聚合预算
# ---------------------------------------------------------------------------


def _safe_id(raw: str, fallback: str) -> str:
    cleaned = _SAFE_ID_PATTERN.sub("", raw or "")
    return cleaned or fallback


def spill_dir(sessions_dir: Path, session_id: str = "") -> Path:
    """会话级溢写目录 `sessions_dir/<safe_session_id>/tool-results`。"""
    safe_sid = _safe_id(session_id, "default")
    return Path(sessions_dir) / safe_sid / "tool-results"


def cleanup_tool_results(session_dir: Path) -> None:
    """清空已归档的溢写目录（压缩重建后旧预览不再需要）。"""
    session_dir = Path(session_dir)
    if session_dir.exists():
        if session_dir.is_dir():
            shutil.rmtree(session_dir)
        else:
            session_dir.unlink()
    session_dir.mkdir(parents=True, exist_ok=True)


def persist_tool_result(tool_use_id: str, content: str, session_dir: Path) -> Path:
    """把完整工具结果原子写入 `<safe_id>.txt`（已存在则复用）。"""
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    file_path = session_dir / f"{_safe_id(tool_use_id, 'tool')}.txt"
    try:
        fd = os.open(str(file_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        return file_path
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
    except OSError:
        # 写盘中途失败时不要留下半截文件占用文件名。
        try:
            file_path.unlink()
        except OSError:
            pass
        raise
    return file_path


def make_persisted_preview(content: str, file_path: Path) -> str:
    """生成 `<persisted-output>` 预览（前 2KB + 大小 + 完整路径）。"""
    size_kb = max(1, len(content) // 1024)
    preview = content[:PREVIEW_CHARS]
    more = "\n..." if len(content) > PREVIEW_CHARS else ""
    return (
        f"{PERSISTED_TAG}\n"
        f"输出太大（{size_kb}KB），完整内容已保存到：\n"
        f"{file_path}\n"
        f"\n"
        f"预览（前 {PREVIEW_CHARS} 字符）：\n"
        f"{preview}{more}\n"
        f"</persisted-output>"
    )


def is_spill_readback(
    tool_name: str,
    arguments: Mapping[str, Any],
    session_dir: Path,
    work_dir: Path | None = None,
) -> bool:
    """判断一次 read_file 是否在读回溢写目录内的文件（此类结果豁免溢写）。"""
    if tool_name != "read_file":
        return False
    raw = arguments.get("file_path")
    if not isinstance(raw, str) or not raw:
        return False
    path = Path(raw)
    if not path.is_absolute() and work_dir is not None:
        path = Path(work_dir) / path
    try:
        target = path.resolve()
        target.relative_to(Path(session_dir).resolve())
    except (OSError, ValueError):
        return False
    return True


def spill_single_tool_result(
    tool_use_id: str,
    content: str,
    session_dir: Path,
    *,
    exempt: bool = False,
    threshold: int = SINGLE_RESULT_SPILL_CHARS,
) -> tuple[str, bool]:
    """单条结果超阈值时落盘并返回预览；写盘失败安全降级为截断。"""
    if exempt or len(content) <= threshold:
        return content, False
    try:
        file_path = persist_tool_result(tool_use_id, content, session_dir)
    except OSError:
        total = len(content)
        truncated = content[:threshold] + f"\n... [truncated, total {total} chars]"
        return truncated, True
    return make_persisted_preview(content, file_path), True


def apply_tool_result_budget(
    tool_results: Sequence[ToolResultBlock],
    session_dir: Path,
    exempt_ids: set[str] | None = None,
    *,
    aggregate_limit: int = AGGREGATE_CHAR_LIMIT,
) -> list[ToolResultBlock]:
    """整批结果超聚合上限时，从最大条开始溢写至限额内（返回新列表）。"""
    exempt = exempt_ids or set()
    total = sum(len(result.content) for result in tool_results)
    if total <= aggregate_limit:
        return list(tool_results)

    ranked = sorted(
        enumerate(tool_results),
        key=lambda item: len(item[1].content),
        reverse=True,
    )
    replacements: dict[int, ToolResultBlock] = {}
    for index, result in ranked:
        if total <= aggregate_limit:
            break
        if result.tool_use_id in exempt:
            continue
        if len(result.content) <= PREVIEW_CHARS:
            continue
        if result.content.startswith(PERSISTED_TAG):
            # 已经落盘过一次的预览不再二次包装，避免嵌套 <persisted-output>。
            continue
        try:
            file_path = persist_tool_result(
                result.tool_use_id,
                result.content,
                session_dir,
            )
        except OSError:
            continue
        preview = make_persisted_preview(result.content, file_path)
        total -= len(result.content) - len(preview)
        replacements[index] = replace(result, content=preview)

    return [
        replacements.get(index, result)
        for index, result in enumerate(tool_results)
    ]


# ---------------------------------------------------------------------------
# Layer 2：阈值、熔断、尾部保留
# ---------------------------------------------------------------------------


def compute_compact_threshold(context_window: int, manual: bool = False) -> int:
    """软触发（13K 余量）或硬触发/手动（3K 余量）的压缩阈值。"""
    effective = max(0, context_window - SUMMARY_OUTPUT_RESERVE)
    margin = MANUAL_COMPACT_SAFETY_MARGIN if manual else AUTO_COMPACT_SAFETY_MARGIN
    return effective - margin


@dataclass
class CompactCircuitBreaker:
    """连续摘要失败 3 次熔断；成功一次即清零。"""

    max_failures: int = 3
    consecutive_failures: int = field(default=0, init=False)

    def record_failure(self) -> None:
        self.consecutive_failures += 1

    def record_success(self) -> None:
        self.consecutive_failures = 0

    def is_open(self) -> bool:
        return self.consecutive_failures >= self.max_failures


def _message_tokens(message: Message) -> int:
    return estimate_tokens([message])


def _align_keep_start_to_tool_pair(
    messages: Sequence[Message],
    keep_start: int,
) -> int:
    """把 keep_start 前移，绝不保留悬空的 tool_result。"""
    while 0 < keep_start < len(messages):
        message = messages[keep_start]
        if message.role == "user" and message.tool_results:
            previous = messages[keep_start - 1]
            if previous.role == "assistant" and previous.tool_uses:
                keep_start -= 1
                continue
        break
    return keep_start


def _compute_keep_start_index(messages: Sequence[Message]) -> int:
    """计算尾部原文保留起点：约 10K token 或至少 5 条，上限 40K。"""
    total = len(messages)
    if total == 0:
        return 0

    kept_tokens = 0
    kept_count = 0
    keep_start = total

    for index in range(total - 1, -1, -1):
        tokens = _message_tokens(messages[index])
        if kept_count > 0 and kept_tokens + tokens > KEEP_MAX_TOKENS:
            break
        kept_tokens += tokens
        kept_count += 1
        keep_start = index
        if kept_tokens >= KEEP_RECENT_TOKENS or kept_count >= MIN_KEEP_MESSAGES:
            break

    return _align_keep_start_to_tool_pair(messages, keep_start)


def _group_messages_by_turn(
    messages: Sequence[Message],
) -> list[list[Message]]:
    """按「assistant 正文消息」切分轮次组，供提示过长时整组丢弃。"""
    groups: list[list[Message]] = []
    current: list[Message] = []
    for message in messages:
        current.append(message)
        if message.role == "assistant" and not message.tool_uses:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return groups


# ---------------------------------------------------------------------------
# 恢复状态与恢复附件
# ---------------------------------------------------------------------------


class RecoveryState:
    """压缩后仍需保留的 per-agent 快照：最近读过的文件与已激活 Skill。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._files: dict[str, FileReadRecord] = {}
        self._skills: dict[str, SkillInvocationRecord] = {}

    def record_file_read(self, path: str, content: str) -> None:
        if not path:
            return
        with self._lock:
            self._files[path] = FileReadRecord(
                path=path,
                content=content,
                timestamp=time.time(),
            )

    def record_skill_invocation(self, name: str, body: str) -> None:
        if not name:
            return
        with self._lock:
            self._skills[name] = SkillInvocationRecord(
                name=name,
                body=body,
                timestamp=time.time(),
            )

    def clear(self) -> None:
        with self._lock:
            self._files.clear()
            self._skills.clear()

    def snapshot_files(self, limit: int) -> list[FileReadRecord]:
        with self._lock:
            records = list(self._files.values())
        records.sort(key=lambda record: record.timestamp, reverse=True)
        if limit > 0:
            records = records[:limit]
        return records

    def snapshot_skills(self) -> list[SkillInvocationRecord]:
        with self._lock:
            records = list(self._skills.values())
        records.sort(key=lambda record: record.timestamp, reverse=True)
        return records


def _approx_tokens(text: str) -> int:
    if not text:
        return 0
    return int(len(text) / CHARS_PER_TOKEN)


def _truncate_by_tokens(text: str, token_budget: int) -> str:
    if token_budget <= 0 or not text:
        return text
    if _approx_tokens(text) <= token_budget:
        return text
    max_chars = int(token_budget * CHARS_PER_TOKEN)
    if max_chars <= 0 or max_chars >= len(text):
        return text
    return text[:max_chars] + "\n… (内容已截断)"


def _adaptive_fence(content: str) -> str:
    """按内容中最长波浪线串自适应加长围栏，避免内容提前闭合 `~~~~`。"""
    longest = 0
    for match in re.finditer(r"~+", content):
        longest = max(longest, len(match.group(0)))
    return "~" * max(4, longest + 1)


def _schema_name(schema: Mapping[str, Any]) -> str:
    function = schema.get("function")
    if isinstance(function, Mapping):
        name = function.get("name")
        return name if isinstance(name, str) else ""
    name = schema.get("name")
    return name if isinstance(name, str) else ""


def _schema_description(schema: Mapping[str, Any]) -> str:
    function = schema.get("function")
    if isinstance(function, Mapping):
        description = function.get("description", "")
    else:
        description = schema.get("description", "")
    if not isinstance(description, str):
        return ""
    for line in description.splitlines():
        if line.strip():
            return line.strip()
    return ""


def build_recovery_attachment(
    state: RecoveryState | None,
    tool_schemas: Sequence[Mapping[str, Any]] | None,
) -> str:
    """渲染压缩后的恢复附件：文件快照 / 已激活 Skill / 可用工具 / 边界提示。"""
    sections: list[str] = []

    if state is not None:
        files = state.snapshot_files(RECOVERY_FILE_LIMIT)
        if files:
            buffer = [
                "## 最近读过的文件\n",
                "以下快照是 read_file 上次返回的内容。如需当前内容请重新读取。\n",
            ]
            for record in files:
                content = _truncate_by_tokens(
                    record.content,
                    RECOVERY_TOKENS_PER_FILE,
                )
                stamp = time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ",
                    time.gmtime(record.timestamp),
                )
                fence = _adaptive_fence(content)
                buffer.append(f"### {record.path}  (read {stamp})\n")
                buffer.append(f"{fence}\n{content}\n{fence}\n")
            sections.append("".join(buffer))

        skills = state.snapshot_skills()
        if skills:
            buffer = [
                "## 已激活的技能\n",
                "下列技能在本会话中被调用过，其触发条件仍然适用。\n",
            ]
            used = 0
            emitted = False
            for skill in skills:
                body = _truncate_by_tokens(
                    skill.body,
                    RECOVERY_TOKENS_PER_SKILL,
                )
                tokens = _approx_tokens(body) + _approx_tokens(skill.name) + 8
                if used + tokens > RECOVERY_SKILLS_BUDGET:
                    break
                used += tokens
                buffer.append(f"### {skill.name}\n\n{body}\n")
                emitted = True
            if emitted:
                sections.append("".join(buffer))

    if tool_schemas:
        buffer = [
            "## 可用工具\n",
            "你仍然可以调用以下工具，需要时直接发起调用即可：\n",
        ]
        for schema in tool_schemas:
            name = _schema_name(schema)
            if not name:
                continue
            description = _schema_description(schema)
            if description:
                buffer.append(f"- {name} — {description}\n")
            else:
                buffer.append(f"- {name}\n")
        sections.append("".join(buffer))

    if not sections:
        return ""

    sections.append(
        "## 提示\n\n以上恢复上下文是重建的；需要原文代码、报错或用户原话时，"
        "请使用 `read_file` 重新读取，切勿凭摘要猜测细节。\n"
    )
    return "\n".join(sections)


# ---------------------------------------------------------------------------
# 摘要提示词与重建
# ---------------------------------------------------------------------------

SUMMARY_PROMPT = """\
CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.

- Do NOT use read_file, run_shell, grep, glob, edit_file, write_file, or ANY other tool.
- You already have all the context you need in the conversation above.
- Tool calls will be REJECTED and will waste your only turn — you will fail the task.
- Your entire response must be plain text: an <analysis> block followed by a <summary> block.

Your task is to create a detailed summary of the conversation so far, paying close attention to the user's explicit requests and your previous actions.
This summary should be thorough in capturing technical details, code patterns, and architectural decisions that would be essential for continuing work without losing context.

Before providing your final summary, wrap your analysis in <analysis> tags to organize your thoughts and ensure you've covered all necessary points:
1. Chronologically analyze each message and section of the conversation.
2. Identify the user's explicit requests and intents, your approach, key decisions and code patterns.
3. Record specific details like file names, full code snippets, function signatures and file edits.
4. Record errors you ran into and how you fixed them.
5. Pay special attention to specific user feedback, especially instructions to do things differently.

After your analysis, output your final summary wrapped in <summary> tags with these 9 sections:

1. Primary Request and Intent: Capture all of the user's explicit requests and intents in detail.
2. Key Technical Concepts: List all important technical concepts, technologies, and frameworks discussed.
3. Files and Code Sections: Enumerate specific files and code sections examined, modified, or created. Include full code snippets where applicable and why they matter.
4. Errors and Fixes: List all errors you ran into and how you fixed them, including user feedback.
5. Problem Solving: Document problems solved and any ongoing troubleshooting efforts.
6. All User Messages: List ALL user messages that are not tool results. These are critical for understanding the user's feedback and changing intent.
7. Pending Tasks: Outline any pending tasks you have been explicitly asked to work on.
8. Current Work: Describe precisely what was being worked on immediately before this summary request.
9. Next Step: The next step directly in line with the user's most recent explicit requests. If the task was concluded, state that no next step is pending.

Output structure:

<analysis>
[Your thought process, ensuring all points are covered thoroughly and accurately]
</analysis>

<summary>
1. Primary Request and Intent:
   [Detailed description]

2. Key Technical Concepts:
   - [Concept 1]
   - [Concept 2]

3. Files and Code Sections:
   - [File Name 1]
      - [Why this file is important]
      - [Changes made, if any]
      - [Important Code Snippet]

4. Errors and Fixes:
   - [Error 1]: [How it was fixed] [User feedback if any]

5. Problem Solving:
   [Description]

6. All User Messages:
   - [Message 1]

7. Pending Tasks:
   - [Task 1]

8. Current Work:
   [Precise description]

9. Next Step:
   [Next step or "No next step pending."]
</summary>

REMINDER: Do NOT call any tools. Respond with plain text only — an <analysis> block followed by a <summary> block."""


def build_summary_prompt(focus: str = "") -> str:
    """摘要系统提示；手动压缩可追加用户指定重点。"""
    if not focus.strip():
        return SUMMARY_PROMPT
    return (
        f"{SUMMARY_PROMPT}\n\n"
        f"用户特别要求优先保留的重点（请务必在摘要中体现）：{focus.strip()}"
    )


def format_messages_for_summary(messages: Sequence[Message]) -> str:
    """把待摘要前缀序列化为单条 user 消息里的时间序纯文本对话记录。"""
    parts: list[str] = []
    for index, message in enumerate(messages, start=1):
        role = "用户" if message.role == "user" else "助手"
        parts.append(f"### 第 {index} 条消息（{role}）")
        if message.content:
            parts.append(message.content)
        for tool_use in message.tool_uses:
            arguments = json.dumps(tool_use.arguments, ensure_ascii=False)
            parts.append(f"[工具调用] {tool_use.tool_name} 参数: {arguments}")
        for tool_result in message.tool_results:
            content = tool_result.content
            if len(content) > _SUMMARY_EXCERPT_CHARS:
                content = (
                    content[:_SUMMARY_EXCERPT_CHARS]
                    + f"\n…（结果过长，已省略 {len(content) - _SUMMARY_EXCERPT_CHARS} 字符）"
                )
            status = "（错误）" if tool_result.is_error else ""
            parts.append(
                f"[工具结果:{tool_result.tool_name}]{status}\n{content}"
            )
    return "\n\n".join(parts)


def extract_summary(llm_output: str) -> str:
    """剥离 `<analysis>` 草稿，仅保留 `<summary>` 正文。"""
    start = llm_output.find("<summary>")
    end = llm_output.find("</summary>")
    if start != -1 and end != -1 and end > start:
        return llm_output[start + len("<summary>") : end].strip()
    stripped = re.sub(
        r"<analysis>.*?</analysis>",
        "",
        llm_output,
        flags=re.DOTALL,
    )
    return stripped.strip()


def build_summary_content(
    summary: str,
    attachment: str = "",
    *,
    has_keep_tail: bool = False,
    transcript_path: str = "",
) -> str:
    """构造重建历史首条 user 消息的完整正文。"""
    content = (
        "本次会话延续自之前的对话，因上下文空间不足进行了压缩。"
        "以下是早期对话的摘要：\n\n" + summary
    )
    if has_keep_tail:
        content += "\n\n近期消息已原样保留在摘要之后。"
    if transcript_path:
        content += (
            "\n\n如果你需要压缩前的具体细节（完整代码、原始报错等），"
            "请使用 `read_file` 读取完整会话记录："
            f"{transcript_path}"
        )
    if attachment:
        content += "\n\n---\n\n" + attachment
    return content


def build_compact_messages(
    summary_content: str,
    keep_tail: Sequence[Message] = (),
) -> list[Message]:
    """重建压缩后的历史；尾部以 user 开头时插入 assistant 衔接消息防止连续 user。"""
    messages = [Message(role="user", content=summary_content)]
    if keep_tail and keep_tail[0].role == "user":
        messages.append(Message(role="assistant", content=COMPACT_BRIDGE_ACK))
    messages.extend(keep_tail)
    return messages


# ---------------------------------------------------------------------------
# Auto-compact 编排
# ---------------------------------------------------------------------------

_PROMPT_TOO_LONG_MARKERS = (
    "prompt is too long",
    "prompt too long",
    "context length",
    "context_length_exceeded",
    "maximum context",
    "too many tokens",
    "too long",
)


def _is_prompt_too_long(error: Exception) -> bool:
    message = str(error).lower()
    return any(marker in message for marker in _PROMPT_TOO_LONG_MARKERS)


async def _request_summary(
    client: Any,
    transcript: str,
    prompt: str,
) -> str:
    """以单条 user 消息、禁用工具的方式请求摘要。"""
    messages = [
        {
            "role": "user",
            "content": (
                f"{transcript}\n\n"
                "请现在输出 <analysis> 与 <summary>。再次提醒：不要调用任何工具。"
            ),
        }
    ]
    chunks: list[str] = []
    async for event in client.stream_chat(
        messages,
        system_prompt=prompt,
        tools=None,
    ):
        if isinstance(event, TextDelta):
            chunks.append(event.text)
    return "".join(chunks)


async def auto_compact(
    conversation: ConversationManager,
    client: Any,
    context_window: int,
    session_dir: Path,
    protocol: Literal["openai", "anthropic"] = "openai",
    manual: bool = False,
    breaker: CompactCircuitBreaker | None = None,
    recovery: RecoveryState | None = None,
    tool_schemas: Sequence[Mapping[str, Any]] | None = None,
    transcript_path: str = "",
    focus: str = "",
) -> CompactEvent | str | None:
    """执行两层上下文压缩中的 Layer 2。

    返回 `CompactEvent` 表示压缩成功；返回字符串表示熔断/失败/无需压缩的可读
    提示；返回 `None` 表示当前尚未触达阈值或前缀不值得摘要。
    """
    current = conversation.current_tokens()

    if not manual:
        soft_threshold = compute_compact_threshold(context_window, manual=False)
        if current < soft_threshold:
            return None
        hard_threshold = compute_compact_threshold(context_window, manual=True)
        if current < hard_threshold:
            if breaker is not None and breaker.is_open():
                return "自动压缩已熔断（连续失败 3 次），请手动压缩或稍后重试"
        # current >= hard_threshold：上下文已接近窗口上限，绕过熔断强制压缩。

    before_tokens = current
    history = conversation.get_messages()
    keep_start = _compute_keep_start_index(history)
    to_summarize = history[:keep_start]
    keep_tail = history[keep_start:]

    if keep_start <= 0 or not to_summarize:
        if manual:
            return "当前对话较短，暂无可压缩的早期历史"
        return None
    if not manual and estimate_tokens(to_summarize) < MIN_SUMMARIZE_PREFIX_TOKENS:
        # 自动压缩时前缀太小不值得摘要往返；手动压缩只要前缀非空即可执行。
        return None

    prompt = build_summary_prompt(focus)
    working = list(to_summarize)
    llm_output: str | None = None
    last_error = ""

    for _ in range(_MAX_SUMMARY_ATTEMPTS):
        transcript = format_messages_for_summary(working)
        try:
            llm_output = await _request_summary(client, transcript, prompt)
            break
        except Exception as exc:  # noqa: BLE001 - 压缩失败需转为事件，不打断主循环
            if isinstance(exc, asyncio.CancelledError):
                raise
            if _is_prompt_too_long(exc):
                last_error = str(exc)
                groups = _group_messages_by_turn(working)
                drop_count = max(1, len(groups) // 5)
                remaining = groups[drop_count:]
                if not remaining:
                    llm_output = None
                    break
                working = [message for group in remaining for message in group]
                continue
            if breaker is not None:
                breaker.record_failure()
            return f"摘要生成失败: {exc}"

    if llm_output is None:
        if breaker is not None:
            breaker.record_failure()
        detail = f"（{last_error}）" if last_error else ""
        return f"摘要生成失败：多次重试后仍超出上下文限制{detail}"

    summary = extract_summary(llm_output)
    if not summary:
        if breaker is not None:
            breaker.record_failure()
        return "摘要生成失败：模型未返回有效的 <summary> 内容"

    attachment = build_recovery_attachment(recovery, tool_schemas)
    summary_content = build_summary_content(
        summary,
        attachment,
        has_keep_tail=bool(keep_tail),
        transcript_path=transcript_path,
    )
    new_messages = build_compact_messages(summary_content, keep_tail)
    after_tokens = estimate_tokens(new_messages)

    conversation.replace_history(new_messages)
    cleanup_tool_results(session_dir)
    if breaker is not None:
        breaker.record_success()

    return CompactEvent(
        before_tokens=before_tokens,
        after_tokens=after_tokens,
        boundary=CompactBoundary(
            summary=summary,
            keep=tuple(keep_tail),
            summary_content=summary_content,
        ),
    )

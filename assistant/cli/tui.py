"""仿 MewCode 的交互式终端界面（基于 Textual + assistant/core 引擎）。"""

from __future__ import annotations

import asyncio
import os
import random
import re
import sys
import time as _time
from pathlib import Path
from typing import Any

from rich.markup import escape
from rich.text import Text as RichText
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message as TMessage
from textual.theme import Theme
from textual.widgets import Markdown, Static, TextArea

from assistant.cli.runtime import (
    CLICommandController,
    CLIRuntime,
    expand_at_refs,
    scan_files_for_at,
)
from assistant.core.agent import AgentMode
from assistant.core.commands import (
    CommandResult,
    complete_commands,
    dispatch_command,
    parse_command,
)
from assistant.core.events import (
    AgentCompactNotification,
    AgentError,
    AgentHookNotification,
    AgentLoopComplete,
    AgentPermissionRequest,
    AgentSubAgentEvent,
    AgentTextDelta,
    AgentThinkingDelta,
    AgentToolResult,
    AgentToolUse,
    AgentTurnComplete,
    ApprovalAction,
    ApprovalDecision,
)
from assistant.core.permissions import PermissionMode

if sys.platform == "win32":
    from textual.drivers.windows_driver import WindowsDriver as _BaseDriver
else:
    from textual.drivers.linux_driver import LinuxDriver as _BaseDriver


class NoAltScreenDriver(_BaseDriver):
    """跳过备用屏（alternate screen），让输出保留在主终端 scrollback 中方便回看。"""

    def start_application_mode(self) -> None:
        try:
            rows = os.get_terminal_size().lines
        except OSError:
            rows = 24
        sys.stdout.write("\n" * rows)
        sys.stdout.flush()
        super().start_application_mode()

    def write(self, data: str) -> None:
        if "\x1b[?1049h" in data:
            data = data.replace("\x1b[?1049h", "")
        if "\x1b[?1049l" in data:
            data = data.replace("\x1b[?1049l", "")
        if data:
            super().write(data)


MAX_TRUNCATED_LINES = 20
COLLAPSIBLE_TOOLS = {
    "read_file",
    "glob",
    "grep",
    "tool_search",
    "search_knowledge",
    "reindex_knowledge",
}

_MODE_CYCLE: list[AgentMode] = ["default", "accept_edits", "plan", "bypass"]
_MODE_DISPLAY: dict[str, str] = {
    "default": "default",
    "accept_edits": "accept-edits",
    "plan": "plan",
    "bypass": "YOLO",
}
_MODE_COLORS: dict[str, str] = {
    "default": "dim",
    "accept_edits": "green",
    "plan": "yellow",
    "bypass": "red",
}

SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
THINKING_VERBS = [
    "Analyzing",
    "Architecting",
    "Composing",
    "Computing",
    "Crafting",
    "Deliberating",
    "Exploring",
    "Formulating",
    "Investigating",
    "Orchestrating",
    "Pondering",
    "Reasoning",
    "Synthesizing",
    "Thinking",
    "Working",
]


def _to_past_tense(verb: str) -> str:
    if verb.endswith("ing"):
        stem = verb[:-3]
        if stem.endswith("e"):
            return stem + "d"
        return stem + "ed"
    return verb + "ed"


def _tool_title(tool_name: str, arguments: dict[str, Any]) -> str:
    if tool_name == "read_file":
        path = os.path.basename(str(arguments.get("file_path", "")))
        return f"Read {path}" if path else "Read"
    if tool_name == "write_file":
        path = os.path.basename(str(arguments.get("file_path", "")))
        content = str(arguments.get("content", ""))
        lines = content.count("\n") + 1 if content else 0
        return f"Write {path} ({lines} lines)" if path else "Write"
    if tool_name == "edit_file":
        path = os.path.basename(str(arguments.get("file_path", "")))
        return f"Edit {path}" if path else "Edit"
    if tool_name == "run_shell":
        cmd = str(arguments.get("command", ""))
        short = cmd[:52] + "…" if len(cmd) > 52 else cmd
        return f"Shell: {short}" if short else "Shell"
    if tool_name == "glob":
        return f"Glob: {arguments.get('pattern', '')}"
    if tool_name == "grep":
        return f"Grep: {arguments.get('pattern', '')}"
    if tool_name == "search_knowledge":
        return f"Knowledge: {arguments.get('query', '')}"
    return tool_name


def _format_detail(tool_name: str, arguments: dict[str, Any], output: str) -> str:
    parts: list[str] = []
    lines = output.splitlines()

    if tool_name == "run_shell":
        parts.append(f"  IN   {escape(str(arguments.get('command', '')))}")
        parts.append("")
        for line in lines[:MAX_TRUNCATED_LINES]:
            parts.append(f"  OUT  {escape(line)}")
    elif tool_name == "edit_file":
        for line in lines[:MAX_TRUNCATED_LINES]:
            escaped = escape(line)
            if line.startswith("+"):
                parts.append(f"  [green]{escaped}[/]")
            elif line.startswith("-"):
                parts.append(f"  [red]{escaped}[/]")
            else:
                parts.append(f"  [dim]{escaped}[/]")
    elif tool_name in ("read_file", "write_file"):
        parts.append(f"  {escape(str(arguments.get('file_path', '')))}")
        parts.append("")
        for line in lines[:MAX_TRUNCATED_LINES]:
            parts.append(f"  {escape(line)}")
    else:
        for line in lines[:MAX_TRUNCATED_LINES]:
            parts.append(f"  {escape(line)}")

    if len(lines) > MAX_TRUNCATED_LINES:
        parts.append(f"  [dim]… ({len(lines) - MAX_TRUNCATED_LINES} more lines)[/]")

    return "\n".join(parts)


class CompletionPopup(Static):
    """仿 MewCode 的斜杠命令与 @file 候选项弹出菜单。"""

    DEFAULT_CSS = """
    CompletionPopup {
        height: auto;
        max-height: 8;
        display: none;
        padding: 0 1;
    }
    """

    class Selected(TMessage):
        def __init__(self, value: str) -> None:
            super().__init__()
            self.value = value

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("", **kwargs)
        self._displays: list[str] = []
        self._values: list[str] = []
        self._cursor: int = 0

    def show_pairs(self, pairs: list[tuple[str, str]]) -> None:
        self._displays = [d for d, _ in pairs]
        self._values = [v for _, v in pairs]
        self._cursor = 0
        self._refresh_content()
        self.display = True

    def show(self, items: list[str]) -> None:
        self.show_pairs([(item, item) for item in items])

    def hide(self) -> None:
        self.display = False
        self._displays = []
        self._values = []
        self._cursor = 0

    @property
    def is_visible(self) -> bool:
        return bool(self.display)

    def move_up(self) -> None:
        if self._displays and self._cursor > 0:
            self._cursor -= 1
            self._refresh_content()

    def move_down(self) -> None:
        if self._displays and self._cursor < len(self._displays) - 1:
            self._cursor += 1
            self._refresh_content()

    def get_selected(self) -> str | None:
        if not self._values:
            return None
        return self._values[self._cursor]

    def _refresh_content(self) -> None:
        lines: list[str] = []
        for idx, display in enumerate(self._displays):
            safe = escape(display)
            if idx == self._cursor:
                lines.append(f"[bold reverse] {safe} [/]")
            else:
                lines.append(f"  [dim]{safe}[/]")
        self.update("\n".join(lines))

    def on_click(self) -> None:
        selected = self.get_selected()
        if selected:
            self.post_message(self.Selected(selected))
            self.hide()


class ChatInput(TextArea):
    """多行聊天输入框（Enter 提交、Shift+Enter/Ctrl+J 换行、上下历史、/ 与 @ 补全）。"""

    BINDINGS = [
        Binding("enter", "submit", "Submit", priority=True),
        Binding("shift+enter", "newline", "Newline", priority=True),
        Binding("ctrl+j", "newline", "Newline", priority=True),
        Binding("tab", "complete", "Complete", priority=True),
        Binding("escape", "dismiss_popup", "Dismiss", priority=True),
        Binding("up", "nav_up", "Navigate up", priority=True),
        Binding("down", "nav_down", "Navigate down", priority=True),
    ]

    class Submitted(TMessage):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class TabComplete(TMessage):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class AtFileRequest(TMessage):
        def __init__(self, prefix: str) -> None:
            super().__init__()
            self.prefix = prefix

    class SlashMenuUpdate(TMessage):
        def __init__(self, prefix: str | None) -> None:
            super().__init__()
            self.prefix = prefix

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.cursor_blink = False
        self._history: list[str] = []
        self._history_index: int = -1
        self._history_draft: str = ""
        self._history_file: Path | None = None

    def load_history(self, work_dir: str | Path) -> None:
        self._history_file = Path(work_dir) / ".assistant" / "cli_history"
        if self._history_file.is_file():
            try:
                lines = self._history_file.read_text(encoding="utf-8").splitlines()
                self._history = [line for line in lines if line.strip()]
            except OSError:
                pass

    def _persist_entry(self, text: str) -> None:
        if self._history_file is None:
            return
        try:
            self._history_file.parent.mkdir(parents=True, exist_ok=True)
            single_line = text.replace("\n", " ")
            with self._history_file.open("a", encoding="utf-8") as handle:
                handle.write(single_line + "\n")
        except OSError:
            pass

    def _popup(self) -> CompletionPopup | None:
        try:
            return self.app.query_one(CompletionPopup)
        except Exception:
            return None

    def action_submit(self) -> None:
        popup = self._popup()
        if popup is not None and popup.is_visible:
            selected = popup.get_selected()
            popup.hide()
            if selected:
                if selected.startswith("@"):
                    at_idx = self.text.rfind("@")
                    if at_idx >= 0:
                        prefix_part = self.text[:at_idx]
                        self.clear()
                        self.insert(prefix_part + selected + " ")
                        return
                self._history.append(selected)
                self._persist_entry(selected)
                self._history_index = -1
                self._history_draft = ""
                self.post_message(self.Submitted(selected))
                self.clear()
                return

        text = self.text.strip()
        if text:
            self._history.append(text)
            self._persist_entry(text)
            self._history_index = -1
            self._history_draft = ""
            self.post_message(self.Submitted(text))
            self.clear()

    def action_newline(self) -> None:
        self.insert("\n")

    def action_complete(self) -> None:
        popup = self._popup()
        if popup is not None and popup.is_visible:
            selected = popup.get_selected()
            if selected:
                popup.hide()
                if selected.startswith("@"):
                    at_idx = self.text.rfind("@")
                    if at_idx >= 0:
                        prefix_part = self.text[:at_idx]
                        self.clear()
                        self.insert(prefix_part + selected + " ")
                        return
                self.clear()
                self.insert(selected + " ")
            return
        text = self.text.strip()
        if text.startswith("/"):
            self.post_message(self.TabComplete(text))
        else:
            self.insert("  ")

    def action_dismiss_popup(self) -> None:
        popup = self._popup()
        if popup is not None and popup.is_visible:
            popup.hide()

    def action_nav_up(self) -> None:
        popup = self._popup()
        if popup is not None and popup.is_visible:
            popup.move_up()
            return
        if not self._history:
            return
        if self._history_index == -1:
            self._history_draft = self.text
            self._history_index = len(self._history) - 1
        elif self._history_index > 0:
            self._history_index -= 1
        else:
            return
        self.clear()
        self.insert(self._history[self._history_index])

    def action_nav_down(self) -> None:
        popup = self._popup()
        if popup is not None and popup.is_visible:
            popup.move_down()
            return
        if self._history_index == -1:
            return
        if self._history_index < len(self._history) - 1:
            self._history_index += 1
            self.clear()
            self.insert(self._history[self._history_index])
        else:
            self._history_index = -1
            self.clear()
            self.insert(self._history_draft)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        text = self.text
        if text.startswith("/") and self._history_index < 0:
            prefix = text[1:]
            if " " not in prefix and "\n" not in prefix:
                self.post_message(self.SlashMenuUpdate(prefix))
            else:
                self.post_message(self.SlashMenuUpdate(None))
            return

        at_idx = text.rfind("@")
        if at_idx >= 0:
            after = text[at_idx + 1 :]
            if after and " " not in after and "\n" not in after:
                self.post_message(self.AtFileRequest(after))
                return

        self.post_message(self.SlashMenuUpdate(None))


class ToolCallBlock(Static, can_focus=True):
    """可折叠工具调用展示块（edit_file diff 默认展开，点击或 Ctrl+O 切换）。"""

    def __init__(self, tool_name: str, arguments: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tool_name = tool_name
        self._arguments = arguments
        self._title = _tool_title(tool_name, arguments)
        self._full_output = ""
        self._is_error = False
        self._elapsed = 0.0
        self._collapsed = True
        self._loading = True
        self._render_loading()

    def _render_loading(self) -> None:
        self.update(f"  ● {escape(self._title)} …")
        self.add_class("tool-block-loading")

    def set_result(self, output: str, is_error: bool, elapsed: float) -> None:
        self._full_output = output
        self._is_error = is_error
        self._elapsed = elapsed
        self._loading = False
        self.remove_class("tool-block-loading")
        if is_error:
            self.add_class("tool-block-error")
        if self.tool_name == "edit_file" and not is_error:
            self._collapsed = False
            self._render_expanded()
        else:
            self._collapsed = True
            self._render_collapsed()

    def _render_collapsed(self) -> None:
        icon = "✗" if self._is_error else "✓"
        self.update(f"  {icon} {escape(self._title)} ({self._elapsed:.1f}s)")

    def _render_expanded(self) -> None:
        icon = "✗" if self._is_error else "✓"
        header = f"  {icon} {escape(self._title)} ({self._elapsed:.1f}s)"
        detail = _format_detail(self.tool_name, self._arguments, self._full_output)
        self.update(f"{header}\n{detail}")

    def on_click(self) -> None:
        if self._loading:
            return
        self._collapsed = not self._collapsed
        if self._collapsed:
            self._render_collapsed()
        else:
            self._render_expanded()


class ToolGroupSummary(Static, can_focus=True):
    """同轮 ≥2 个只读工具调用自动折叠为一行摘要，点击或 Ctrl+O 展开。"""

    def __init__(self, count: int, total_elapsed: float, **kwargs: Any) -> None:
        label = f"● Done ({count} tool uses · {total_elapsed:.1f}s)  (ctrl+o to expand)"
        super().__init__(label, **kwargs)
        self._count = count
        self._total = total_elapsed
        self._expanded = False

    def _refresh_display(self) -> None:
        if self._expanded:
            self.update(f"▼ Done ({self._count} tool uses · {self._total:.1f}s)")
        else:
            self.update(
                f"● Done ({self._count} tool uses · {self._total:.1f}s)  (ctrl+o to expand)"
            )

    def toggle(self) -> None:
        self._expanded = not self._expanded
        self._refresh_display()

    def on_click(self) -> None:
        self.toggle()


class SubAgentBlock(Static, can_focus=True):
    """SubAgent 调用状态块。"""

    def __init__(self, agent_type: str, description: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._agent_type = agent_type or "agent"
        self._description = (description or "")[:60]
        self._done = False
        self._is_error = False
        self._elapsed = 0.0
        self._collapsed = True
        self._result_preview = ""
        self._render_running()

    def _render_running(self) -> None:
        desc = f" ({escape(self._description)})" if self._description else ""
        self.update(f"● SubAgent:{escape(self._agent_type)}{desc}\n     Running…")

    def set_result(self, output: str, is_error: bool, elapsed: float) -> None:
        self._done = True
        self._is_error = is_error
        self._elapsed = elapsed
        self._result_preview = (output or "")[:360]
        self._render_done()

    def _render_done(self) -> None:
        desc = f" ({escape(self._description)})" if self._description else ""
        icon = "✗" if self._is_error else "✓"
        if self._collapsed:
            self.update(
                f"● SubAgent:{escape(self._agent_type)}{desc}\n"
                f"    ⎿  {icon} Done ({self._elapsed:.1f}s)  (ctrl+o to expand)"
            )
        else:
            self.update(
                f"● SubAgent:{escape(self._agent_type)}{desc}\n"
                f"    ⎿  {icon} Done ({self._elapsed:.1f}s)\n"
                f"  {escape(self._result_preview)}"
            )

    def on_click(self) -> None:
        if not self._done:
            return
        self._collapsed = not self._collapsed
        self._render_done()


_PERM_OPTIONS: list[tuple[str, ApprovalAction]] = [
    ("允许本次执行 (allow once)", "allow_once"),
    ("本会话同类操作自动允许 (allow session)", "allow_session"),
    ("永久允许此规则 (allow always)", "allow_always"),
    ("拒绝并告知模型 (deny)", "deny"),
]


class InlinePermissionWidget(Vertical, can_focus=True):
    """仿 MewCode 内联审批确认组件（支持方向键、1-4 数字快捷键、Enter、Esc）。"""

    BINDINGS = [
        Binding("up", "cursor_up", "Up", priority=True),
        Binding("down", "cursor_down", "Down", priority=True),
        Binding("enter", "select", "Select", priority=True),
        Binding("escape", "deny", "Deny", priority=True),
        Binding("1", "pick_1", "1", priority=True),
        Binding("2", "pick_2", "2", priority=True),
        Binding("3", "pick_3", "3", priority=True),
        Binding("4", "pick_4", "4", priority=True),
    ]

    class Responded(TMessage):
        def __init__(self, decision: ApprovalDecision) -> None:
            super().__init__()
            self.decision = decision

    def __init__(self, request: AgentPermissionRequest, **kwargs: Any) -> None:
        super().__init__(id="perm-inline", **kwargs)
        self._request = request
        self._options = [
            opt
            for opt in _PERM_OPTIONS
            if request.allow_persist or opt[1] != "allow_always"
        ]
        self._cursor = 0

    def compose(self) -> ComposeResult:
        yield Static(self._build_content(), id="perm-content")

    def on_mount(self) -> None:
        self.focus()

    def _build_content(self) -> str:
        lines = [
            f"\n  [bold yellow]需要审批：{escape(self._request.tool_name)}[/bold yellow]",
            f"    {escape(self._request.description)}",
        ]
        if self._request.reason:
            lines.append(f"  [dim]原因：{escape(self._request.reason)}[/dim]")
        lines.append("  请选择操作（↑/↓ + Enter，或按数字键 1-4，Esc 拒绝）：")
        for idx, (label, _action) in enumerate(self._options):
            if idx == self._cursor:
                lines.append(f" [bold cyan]❯[/bold cyan] {idx + 1}. [bold]{escape(label)}[/bold]")
            else:
                lines.append(f"   {idx + 1}. [dim]{escape(label)}[/dim]")
        return "\n".join(lines)

    def _refresh(self) -> None:
        self.query_one("#perm-content", Static).update(self._build_content())

    def _emit(self, index: int) -> None:
        if 0 <= index < len(self._options):
            action = self._options[index][1]
            self.post_message(self.Responded(ApprovalDecision(action=action)))

    def action_cursor_up(self) -> None:
        if self._cursor > 0:
            self._cursor -= 1
            self._refresh()

    def action_cursor_down(self) -> None:
        if self._cursor < len(self._options) - 1:
            self._cursor += 1
            self._refresh()

    def action_select(self) -> None:
        self._emit(self._cursor)

    def action_deny(self) -> None:
        self.post_message(
            self.Responded(ApprovalDecision(action="deny", feedback="用户在终端拒绝了该操作"))
        )

    def action_pick_1(self) -> None:
        self._emit(0)

    def action_pick_2(self) -> None:
        self._emit(1)

    def action_pick_3(self) -> None:
        self._emit(2)

    def action_pick_4(self) -> None:
        self._emit(3)


_ASSISTANT_THEME = Theme(
    name="assistant-dark",
    primary="#875FFF",
    background="#1a1a1a",
    surface="#1a1a1a",
    panel="#1a1a1a",
    dark=True,
)


class AssistantTUI(App):
    """会成长的个人助手交互式终端（仿 MewCode TUI）。"""

    TITLE = "Assistant CLI"
    INLINE_PADDING = 0

    CSS = """
    Screen { }

    #title-bar {
        dock: top;
        width: 100%;
        height: 3;
        padding: 0 1;
    }

    #chat-area {
        height: 1fr;
        min-height: 12;
        padding: 0 1;
    }

    .message {
        padding: 0 2;
        margin: 0;
        width: 100%;
        height: auto;
    }

    .user-row {
        height: auto;
        width: 100%;
        margin-top: 1;
    }

    .user-message {
        color: $text;
    }

    .ai-row {
        height: auto;
        width: 100%;
    }

    .ai-message {
        color: $text;
    }

    .error-message {
        color: $error;
        padding: 0 2;
    }

    .system-message {
        color: $text-muted;
        padding: 0 2;
    }

    .tool-block {
        padding: 0 2;
        width: auto;
        height: auto;
        color: $text;
    }

    .tool-block-loading {
        color: $text-muted;
    }

    .tool-block-error {
        color: $error;
    }

    .thinking-done {
        color: $text-muted;
        text-style: italic;
    }

    .subagent-block {
        color: $text;
        padding: 0 2;
    }

    #spinner-live {
        height: 1;
        padding: 0 2;
    }

    #input-area {
        dock: bottom;
        height: auto;
        max-height: 20;
        padding: 0 1;
        border-top: solid #303030;
    }

    #chat-input {
        height: auto;
        min-height: 1;
        max-height: 10;
        border: none;
    }

    #status-bar {
        height: auto;
        min-height: 1;
        width: 100%;
        padding: 0 1;
        border-top: solid #303030;
    }

    #mode-label {
        width: auto;
        height: 1;
        color: $text-muted;
        padding: 0 1;
    }

    #ctx-label {
        width: auto;
        height: 1;
        color: $text-muted;
        padding: 0 1;
    }

    #model-label {
        width: 1fr;
        height: 1;
        text-align: right;
        color: $text-muted;
    }

    #perm-inline {
        height: auto;
        padding: 0 0;
        margin: 0 0;
    }
    """

    BINDINGS = [
        Binding("ctrl+c", "handle_ctrl_c", "Quit", priority=True),
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("shift+tab", "cycle_mode", "Cycle mode", priority=True),
        Binding("ctrl+o", "toggle_tool_blocks", "Toggle tools", priority=True),
    ]

    def __init__(
        self,
        runtime: CLIRuntime,
        *,
        connect_mcp: bool = True,
        driver_class: type | None = None,
    ) -> None:
        super().__init__(driver_class=driver_class)
        self.runtime = runtime
        self._connect_mcp = connect_mcp
        self._streaming = False
        self._cancel_event: asyncio.Event | None = None
        self._agent_task: asyncio.Task[None] | None = None
        self._startup_task: asyncio.Task[None] | None = None
        self._notification_task: asyncio.Task[None] | None = None
        self._pending_perm_request: AgentPermissionRequest | None = None
        self._thinking_start: float = 0.0
        self._thinking_verb: str = "Thinking"
        self._spinner_idx: int = 0
        self._spinner_timer = None
        self._spinner_label: Static | None = None
        self._mcp_connecting = False
        self._exit_requested = False

    @staticmethod
    def _make_banner(model: str, work_dir: Path) -> RichText:
        t = RichText()
        t.append(" /\\_/\\    ", style="bold color(99)")
        t.append("Assistant CLI v0.1.0  ", style="bold color(250)")
        t.append("(/help 命令 · Shift+Tab 切权限 · Ctrl+O 展工具)\n", style="color(242)")
        t.append("( o.o )   ", style="bold color(99)")
        t.append(f"{model}\n", style="color(245)")
        t.append(" > ^ <    ", style="bold color(99)")
        t.append(str(work_dir), style="color(242)")
        return t

    def compose(self) -> ComposeResult:
        yield Static(
            self._make_banner(
                f"{self.runtime.current_provider.name} · {self.runtime.current_provider.model}",
                self.runtime.project_root,
            ),
            id="title-bar",
        )
        yield VerticalScroll(id="chat-area")
        with Vertical(id="input-area"):
            yield ChatInput(id="chat-input")
            with Horizontal(id="status-bar"):
                yield Static("", id="mode-label")
                yield Static("", id="ctx-label")
                yield Static("", id="model-label")
            yield CompletionPopup()

    async def on_mount(self) -> None:
        self.register_theme(_ASSISTANT_THEME)
        self.theme = "assistant-dark"

        chat_input = self.query_one("#chat-input", ChatInput)
        chat_input.placeholder = "输入任务开始工作…（/ 查看命令，@ 引用文件，Shift+Enter 换行）"
        chat_input.load_history(self.runtime.project_root)
        chat_input.focus()

        self._update_status_bar()
        if self.runtime.conversation.message_count > 0:
            await self._render_restored_messages()

        self.runtime.set_subagent_callback(self._on_subagent_event)
        self._startup_task = asyncio.create_task(self._run_startup())
        self._notification_task = asyncio.create_task(self._poll_notifications())

    async def _run_startup(self) -> None:
        if self._connect_mcp and self.runtime.mcp_manager.configs:
            self._mcp_connecting = True
            self._update_status_bar()
        try:
            warnings = await self.runtime.startup(connect_mcp=self._connect_mcp)
            for warning in warnings:
                self._show_system_message(warning)
        except Exception as exc:  # noqa: BLE001
            self._show_error(f"初始化异常: {exc}")
        finally:
            self._mcp_connecting = False
            self._update_status_bar()

    async def _on_subagent_event(self, event: AgentSubAgentEvent) -> None:
        if event.event_type in ("completed", "failed", "cancelled"):
            icon = "✓" if event.event_type == "completed" else "✗"
            self._show_system_message(
                f"{icon} SubAgent [{event.agent_type}] {event.event_type}: {event.description}"
            )
            self._update_status_bar()

    async def _poll_notifications(self) -> None:
        while True:
            await asyncio.sleep(2.0)
            if not self._streaming and self.runtime.task_manager.has_pending_notifications():
                self._update_status_bar()

    # -----------------------------------------------------------------
    # 输入、补全与命令分发
    # -----------------------------------------------------------------

    async def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        text = event.text.strip()
        if not text:
            return
        if self._streaming and not text.startswith("/"):
            await self._cancel_active_turn()
        await self._handle_input(text)

    def on_chat_input_tab_complete(self, event: ChatInput.TabComplete) -> None:
        suggestions = complete_commands(self.runtime.command_registry, event.text)
        if not suggestions:
            return
        popup = self.query_one(CompletionPopup)
        if len(suggestions) == 1:
            inp = self.query_one("#chat-input", ChatInput)
            inp.clear()
            inp.insert(f"/{suggestions[0].name} ")
        else:
            pairs = [
                (f"/{s.name:<16} {s.description}", f"/{s.name}")
                for s in suggestions[:8]
            ]
            popup.show_pairs(pairs)

    def on_chat_input_slash_menu_update(self, event: ChatInput.SlashMenuUpdate) -> None:
        popup = self.query_one(CompletionPopup)
        if event.prefix is None:
            popup.hide()
            return
        suggestions = complete_commands(self.runtime.command_registry, event.prefix)
        if not suggestions:
            popup.hide()
            return
        pairs = [
            (f"/{s.name:<16} {s.description}", f"/{s.name}")
            for s in suggestions[:8]
        ]
        popup.show_pairs(pairs)

    def on_chat_input_at_file_request(self, event: ChatInput.AtFileRequest) -> None:
        matches = scan_files_for_at(event.prefix, self.runtime.project_root)
        popup = self.query_one(CompletionPopup)
        if matches:
            popup.show([f"@{m}" for m in matches])
        else:
            popup.hide()

    def on_completion_popup_selected(self, event: CompletionPopup.Selected) -> None:
        inp = self.query_one("#chat-input", ChatInput)
        selected = event.value
        if selected.startswith("@"):
            at_idx = inp.text.rfind("@")
            if at_idx >= 0:
                prefix = inp.text[:at_idx]
                inp.clear()
                inp.insert(prefix + selected + " ")
                inp.focus()
                return
        inp.clear()
        inp.insert(selected + " ")
        inp.focus()

    async def _handle_input(self, text: str) -> None:
        _, _, is_cmd = parse_command(text)
        if not is_cmd:
            self._agent_task = asyncio.create_task(self._send_message(text))
            return

        dispatched_prompts: list[str] = []

        async def _capture_prompt(prompt_text: str) -> None:
            dispatched_prompts.append(prompt_text)

        def _clear_ui() -> None:
            chat = self.query_one("#chat-area", VerticalScroll)
            chat.remove_children()

        def _restore_undo_text(restored: str) -> None:
            inp = self.query_one("#chat-input", ChatInput)
            inp.clear()
            inp.insert(restored)
            inp.focus()

        def _request_exit() -> None:
            asyncio.create_task(self._graceful_exit())

        controller = CLICommandController(
            self.runtime,
            on_send_user=_capture_prompt,
            on_clear_ui=_clear_ui,
            on_restore_ui=self._render_restored_messages,
            on_undo_text=_restore_undo_text,
            on_exit=_request_exit,
        )
        result = await dispatch_command(
            text,
            self.runtime.command_registry,
            controller,
            skill_loader=self.runtime.skill_loader,
            skill_executor=self.runtime.skill_executor,
            hook_engine=self.runtime.hook_engine,
        )
        for msg in result.system_messages:
            if result.is_error:
                self._show_error(msg)
            else:
                self._show_system_message(msg)
        if result.fork_result:
            chat = self.query_one("#chat-area", VerticalScroll)
            row = Vertical(classes="ai-row")
            await chat.mount(row)
            await row.mount(Markdown(result.fork_result, classes="message ai-message"))
            self.call_after_refresh(chat.scroll_end, animate=False)

        self._update_banner()
        self._update_status_bar()

        for prompt_text in dispatched_prompts:
            self._agent_task = asyncio.create_task(self._send_message(prompt_text))

    # -----------------------------------------------------------------
    # Agent 流式对话与工具卡片渲染
    # -----------------------------------------------------------------

    async def _send_message(self, text: str) -> None:
        if self._startup_task and not self._startup_task.done():
            await self._startup_task

        self._streaming = True
        self._cancel_event = asyncio.Event()
        chat = self.query_one("#chat-area", VerticalScroll)
        inp = self.query_one("#chat-input", ChatInput)

        expanded = expand_at_refs(text, self.runtime.project_root) if "@" in text else text

        user_row = Vertical(classes="user-row")
        await chat.mount(user_row)
        user_rich = RichText()
        user_rich.append("❯ ", style="bold color(80)")
        user_rich.append(text, style="bold color(255)")
        await user_row.mount(Static(user_rich, classes="message user-message"))
        self.call_after_refresh(chat.scroll_end, animate=False)

        user_msg = self.runtime.conversation.add_user_message(expanded)
        self.runtime.current_session.append_message(user_msg)

        ai_row = Vertical(classes="ai-row")
        await chat.mount(ai_row)
        streaming_label: Static | None = Static("", classes="message ai-message")
        await ai_row.mount(streaming_label)

        accumulated_text = ""
        tool_blocks: dict[str, ToolCallBlock | SubAgentBlock] = {}
        turn_start = _time.monotonic()
        self._thinking_start = turn_start
        self._thinking_verb = random.choice(THINKING_VERBS)
        self._spinner_idx = 0
        self._spinner_label = Static(
            f"  {SPINNER_FRAMES[0]} {self._thinking_verb}…",
            id="spinner-live",
        )
        await chat.mount(self._spinner_label)
        self._start_spinner()
        self.call_after_refresh(chat.scroll_end, animate=False)

        async def _flush_markdown() -> None:
            nonlocal streaming_label, accumulated_text
            if accumulated_text:
                if streaming_label is not None:
                    await streaming_label.remove()
                    streaming_label = None
                await ai_row.mount(
                    Markdown(accumulated_text, classes="message ai-message")
                )
                accumulated_text = ""
            elif streaming_label is not None:
                await streaming_label.remove()
                streaming_label = None

        agent = self.runtime.build_agent(
            on_message=self.runtime.current_session.append_message,
        )
        total_out = 0

        try:
            async for event in agent.run(
                self.runtime.conversation,
                cancel_event=self._cancel_event,
            ):
                if isinstance(event, AgentThinkingDelta):
                    self.call_after_refresh(chat.scroll_end, animate=False)

                elif isinstance(event, AgentTextDelta):
                    if streaming_label is None:
                        streaming_label = Static("", classes="message ai-message")
                        await ai_row.mount(streaming_label)
                    accumulated_text += event.text
                    rich_stream = RichText()
                    rich_stream.append("● ", style="bold color(99)")
                    rich_stream.append(accumulated_text)
                    streaming_label.update(rich_stream)
                    self.call_after_refresh(chat.scroll_end, animate=False)

                elif isinstance(event, AgentToolUse):
                    await _flush_markdown()

                    if event.tool_name == "agent":
                        block: ToolCallBlock | SubAgentBlock = SubAgentBlock(
                            str(event.arguments.get("subagent_type", "")),
                            str(event.arguments.get("description", "")),
                            classes="tool-block subagent-block",
                        )
                    else:
                        block = ToolCallBlock(
                            event.tool_name,
                            event.arguments,
                            classes="tool-block",
                        )
                    await ai_row.mount(block)
                    tool_blocks[event.tool_id] = block
                    self.call_after_refresh(chat.scroll_end, animate=False)

                elif isinstance(event, AgentPermissionRequest):
                    await self._handle_permission_request(event)

                elif isinstance(event, AgentToolResult):
                    block = tool_blocks.get(event.tool_id)
                    if block is not None:
                        block.set_result(event.output, event.is_error, event.elapsed)
                    self.call_after_refresh(chat.scroll_end, animate=False)

                elif isinstance(event, AgentTurnComplete):
                    await _flush_markdown()
                    total_out += event.output_tokens
                    self.runtime.total_usage["input_tokens"] += event.input_tokens
                    self.runtime.total_usage["output_tokens"] += event.output_tokens
                    self.runtime.total_usage["cache_read_tokens"] += event.cache_read_tokens
                    self.runtime.total_usage["cache_creation_tokens"] += (
                        event.cache_creation_tokens
                    )

                    collapsible = [
                        blk
                        for blk in tool_blocks.values()
                        if isinstance(blk, ToolCallBlock)
                        and blk.tool_name in COLLAPSIBLE_TOOLS
                        and not blk._loading
                    ]
                    if len(collapsible) >= 2:
                        total_elapsed = sum(blk._elapsed for blk in collapsible)
                        summary = ToolGroupSummary(
                            len(collapsible),
                            total_elapsed,
                            classes="tool-block tool-group-summary",
                        )
                        for blk in collapsible:
                            blk.display = False
                        await ai_row.mount(summary)

                    tool_blocks.clear()
                    ai_row = Vertical(classes="ai-row")
                    await chat.mount(ai_row)
                    self._update_status_bar()
                    self.call_after_refresh(chat.scroll_end, animate=False)

                elif isinstance(event, AgentHookNotification):
                    icon = "✓" if event.success else "✗"
                    self._show_system_message(
                        f"Hook [{event.hook_id}] {icon} {event.output}"
                    )

                elif isinstance(event, AgentCompactNotification):
                    self._show_system_message(event.message)
                    if event.boundary is not None:
                        self.runtime.current_session.append_compact_boundary(
                            event.boundary.summary,
                            list(event.boundary.keep),
                            event.boundary.summary_content,
                        )
                    self._update_status_bar()

                elif isinstance(event, AgentError):
                    await _flush_markdown()
                    self._show_error(event.message)

                elif isinstance(event, AgentLoopComplete):
                    await _flush_markdown()
                    elapsed = max(0.001, _time.monotonic() - turn_start)
                    out_tokens = event.total_output_tokens or total_out
                    tps = out_tokens / elapsed if out_tokens > 0 else 0.0
                    if out_tokens > 0:
                        self.runtime.last_speed = {
                            "output_tokens": out_tokens,
                            "elapsed": round(elapsed, 2),
                            "tokens_per_sec": round(tps, 1),
                        }

                    speed_part = f" · {tps:.1f} tok/s" if tps > 0 else ""
                    done_label = Static(
                        f"✻ {_to_past_tense(self._thinking_verb)} for {elapsed:.1f}s{speed_part}",
                        classes="message thinking-done",
                    )
                    await ai_row.mount(done_label)
                    self._update_status_bar()

            await _flush_markdown()
            self.call_after_refresh(chat.scroll_end, animate=False)

        except asyncio.CancelledError:
            if accumulated_text and streaming_label is not None:
                await streaming_label.remove()
                await ai_row.mount(
                    Markdown(
                        accumulated_text + "\n\n*[已中断]*",
                        classes="message ai-message",
                    )
                )
            self._show_system_message("（回复已中断）")
        except Exception as exc:  # noqa: BLE001
            self._show_error(str(exc))
        finally:
            self._finish_streaming()
            inp.disabled = False
            inp.focus()
            self._update_status_bar()

    # -----------------------------------------------------------------
    # 内联审批与快捷键
    # -----------------------------------------------------------------

    async def _handle_permission_request(self, request: AgentPermissionRequest) -> None:
        chat = self.query_one("#chat-area", VerticalScroll)
        widget = InlinePermissionWidget(request)
        self._pending_perm_request = request
        await chat.mount(widget)
        self.call_after_refresh(chat.scroll_end, animate=False)
        try:
            self.query_one("#chat-input", ChatInput).disabled = True
        except Exception:
            pass

    def on_inline_permission_widget_responded(
        self,
        event: InlinePermissionWidget.Responded,
    ) -> None:
        req = self._pending_perm_request
        if req is not None and not req.future.done():
            req.future.set_result(event.decision)
        self._pending_perm_request = None
        try:
            self.query_one("#perm-inline", InlinePermissionWidget).remove()
        except Exception:
            pass
        try:
            inp = self.query_one("#chat-input", ChatInput)
            inp.disabled = False
            inp.focus()
        except Exception:
            pass

    def action_cycle_mode(self) -> None:
        try:
            idx = _MODE_CYCLE.index(self.runtime.mode)
        except ValueError:
            idx = 0
        next_mode = _MODE_CYCLE[(idx + 1) % len(_MODE_CYCLE)]
        self.runtime.set_mode(next_mode)
        self._update_status_bar()

    def action_toggle_tool_blocks(self) -> None:
        for block in self.query(ToolCallBlock):
            if block._loading:
                continue
            block._collapsed = not block._collapsed
            if block._collapsed:
                block._render_collapsed()
            else:
                block._render_expanded()

        for summary in self.query(ToolGroupSummary):
            summary.toggle()
            parent = summary.parent
            if parent:
                for child in parent.children:
                    if isinstance(child, ToolCallBlock) and child.tool_name in COLLAPSIBLE_TOOLS:
                        child.display = summary._expanded

        for block in self.query(SubAgentBlock):
            if block._done:
                block._collapsed = not block._collapsed
                block._render_done()

    async def _cancel_active_turn(self) -> None:
        if self._pending_perm_request is not None and not self._pending_perm_request.future.done():
            self._pending_perm_request.future.set_result(
                ApprovalDecision(action="deny", feedback="用户中断了当前操作")
            )
            self._pending_perm_request = None
            try:
                self.query_one("#perm-inline", InlinePermissionWidget).remove()
            except Exception:
                pass
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._agent_task and not self._agent_task.done():
            self._agent_task.cancel()
            try:
                await self._agent_task
            except (asyncio.CancelledError, Exception):
                pass

    async def action_cancel(self) -> None:
        popup = self.query_one(CompletionPopup)
        if popup.is_visible:
            popup.hide()
            self.query_one("#chat-input", ChatInput).focus()
            return
        if self._streaming:
            await self._cancel_active_turn()

    async def action_handle_ctrl_c(self) -> None:
        if self._streaming:
            await self._cancel_active_turn()
            return
        await self._graceful_exit()

    async def _graceful_exit(self) -> None:
        if self._exit_requested:
            self.exit()
            return
        self._exit_requested = True
        for task in (self._startup_task, self._notification_task):
            if task and not task.done():
                task.cancel()
        try:
            await asyncio.wait_for(self.runtime.shutdown(), timeout=3.0)
        except Exception:  # noqa: BLE001
            pass
        self.exit()

    # -----------------------------------------------------------------
    # 辅助渲染与状态栏
    # -----------------------------------------------------------------

    async def _render_restored_messages(self) -> None:
        chat = self.query_one("#chat-area", VerticalScroll)
        await chat.remove_children()
        for msg in self.runtime.conversation.get_messages():
            if msg.tool_results or not msg.content:
                continue
            if msg.role == "user":
                row = Vertical(classes="user-row")
                await chat.mount(row)
                rich_u = RichText()
                rich_u.append("❯ ", style="bold color(80)")
                rich_u.append(msg.content, style="bold color(255)")
                await row.mount(Static(rich_u, classes="message user-message"))
            elif msg.role == "assistant":
                row = Vertical(classes="ai-row")
                await chat.mount(row)
                await row.mount(Markdown(msg.content, classes="message ai-message"))
        self.call_after_refresh(chat.scroll_end, animate=False)

    def _start_spinner(self) -> None:
        if self._spinner_timer is None:
            self._spinner_timer = self.set_interval(0.08, self._tick_spinner)

    def _stop_spinner(self) -> None:
        if self._spinner_timer is not None:
            self._spinner_timer.stop()
            self._spinner_timer = None

    def _tick_spinner(self) -> None:
        self._spinner_idx += 1
        frame = SPINNER_FRAMES[self._spinner_idx % len(SPINNER_FRAMES)]
        elapsed = _time.monotonic() - self._thinking_start
        if self._spinner_label is not None:
            self._spinner_label.update(
                f"  {frame} {self._thinking_verb}… ({elapsed:.0f}s)"
            )

    def _finish_streaming(self) -> None:
        self._streaming = False
        self._stop_spinner()
        self._agent_task = None
        self._cancel_event = None
        if self._spinner_label is not None:
            self._spinner_label.remove()
            self._spinner_label = None

    def _show_error(self, text: str) -> None:
        chat = self.query_one("#chat-area", VerticalScroll)
        chat.mount(Static(f"✖ {escape(text)}", classes="message error-message"))
        self.call_after_refresh(chat.scroll_end, animate=False)

    def _show_system_message(self, text: str) -> None:
        chat = self.query_one("#chat-area", VerticalScroll)
        chat.mount(Static(f"  {escape(text)}", classes="message system-message"))
        self.call_after_refresh(chat.scroll_end, animate=False)

    def _update_banner(self) -> None:
        try:
            self.query_one("#title-bar", Static).update(
                self._make_banner(
                    f"{self.runtime.current_provider.name} · {self.runtime.current_provider.model}",
                    self.runtime.project_root,
                )
            )
        except Exception:
            pass

    @staticmethod
    def _format_compact_tokens(tokens: int) -> str:
        if tokens >= 100_000:
            return f"{tokens / 1000:.0f}k"
        if tokens >= 1_000:
            return f"{tokens / 1000:.1f}k"
        return str(max(0, tokens))

    def _update_status_bar(self) -> None:
        try:
            mode = self.runtime.mode
            display = _MODE_DISPLAY.get(mode, mode)
            color = _MODE_COLORS.get(mode, "dim")
            mode_label = self.query_one("#mode-label", Static)
            if mode == "default":
                mode_label.update(f"[{color}]{display}[/{color}]")
            else:
                mode_label.update(f"[{color}]{display}[/{color}] (shift+tab)")

            running_bg = sum(
                1 for t in self.runtime.task_manager.list_tasks() if t.status == "running"
            )
            self.query_one("#ctx-label", Static).update(
                f"[cyan]● {running_bg} bg[/cyan]" if running_bg else ""
            )

            ctx_tokens = self.runtime.conversation.current_tokens()
            ctx_window = self.runtime.current_provider.context_window
            pct = (ctx_tokens / ctx_window * 100) if ctx_window > 0 else 0.0
            used_str = self._format_compact_tokens(ctx_tokens)
            win_str = self._format_compact_tokens(ctx_window)
            ctx_text = f"ctx {pct:.0f}% ({used_str}/{win_str})"
            if pct >= 90:
                ctx_markup = f"[red]{ctx_text}[/red]"
            elif pct >= 75:
                ctx_markup = f"[yellow]{ctx_text}[/yellow]"
            else:
                ctx_markup = ctx_text

            model_text = self.runtime.current_provider.model
            mcp_part = "[yellow]MCP…[/yellow]  " if self._mcp_connecting else ""
            self.query_one("#model-label", Static).update(
                f"{mcp_part}{escape(model_text)} · {ctx_markup}"
            )
        except Exception:
            pass

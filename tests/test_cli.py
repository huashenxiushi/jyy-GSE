"""CLI 入口、-p 非交互模式、@file 引用与 Textual TUI 无头测试。"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest

from textual.widgets import Markdown, Static

from assistant.__main__ import build_parser
from assistant.cli.runtime import (
    CLICommandController,
    CLIRuntime,
    expand_at_refs,
    run_prompt,
    scan_files_for_at,
)
from assistant.cli.tui import (
    AssistantTUI,
    ChatInput,
    CompletionPopup,
    InlinePermissionWidget,
    ToolCallBlock,
)
from assistant.core.client import LLMClient
from assistant.core.commands import dispatch_command
from assistant.core.config import AppConfig, ProviderConfig
from assistant.core.events import (
    StreamEnd,
    StreamEvent,
    TextDelta,
    ThinkingDelta,
    ToolCallComplete,
    ToolCallStart,
)


class FakeLLMClient(LLMClient):
    def __init__(self, provider: ProviderConfig, responses: list[list[StreamEvent]]) -> None:
        super().__init__(provider)
        self.responses = [list(r) for r in responses]
        self.calls: list[list[dict]] = []
        self.closed = False

    async def stream_chat(
        self,
        messages: list[dict],
        system_prompt: str = "",
        tools: list[dict] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        idx = len(self.calls)
        self.calls.append([dict(m) for m in messages])
        events = self.responses[min(idx, len(self.responses) - 1)]
        for event in events:
            await asyncio.sleep(0)
            yield event

    async def aclose(self) -> None:
        self.closed = True


def _make_config() -> AppConfig:
    return AppConfig(
        providers=[
            ProviderConfig(
                name="fake-a",
                protocol="openai",
                model="model-a",
                base_url="https://a.example.com",
                api_key="key-a",
                thinking=False,
            ),
            ProviderConfig(
                name="fake-b",
                protocol="anthropic",
                model="model-b",
                base_url="https://b.example.com",
                api_key="key-b",
                thinking=True,
            ),
        ],
        default_provider="fake-a",
    )


def _make_runtime(tmp_path: Path, responses: list[list[StreamEvent]], *, mode: str = "default") -> CLIRuntime:
    work_dir = tmp_path / "workspace"
    work_dir.mkdir(exist_ok=True)
    user_dir = tmp_path / "user_home"
    user_dir.mkdir(exist_ok=True)
    return CLIRuntime(
        config=_make_config(),
        mode=mode,  # type: ignore[arg-type]
        work_dir=work_dir,
        user_data_dir=user_dir,
        sessions_dir=tmp_path / "sessions",
        client_factory=lambda provider: FakeLLMClient(provider, responses),
    )


def test_cli_argument_parser_flags():
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.mode == "default"
    assert defaults.prompt is None
    assert defaults.output_format == "text"
    assert defaults.web is False
    assert defaults.remote is False
    assert defaults.port == 8000

    parsed = parser.parse_args(
        [
            "--mode",
            "plan",
            "--provider",
            "fake-b",
            "-p",
            "hello",
            "--output-format",
            "stream-json",
            "--alt-screen",
        ]
    )
    assert parsed.mode == "plan"
    assert parsed.provider == "fake-b"
    assert parsed.prompt == "hello"
    assert parsed.output_format == "stream-json"
    assert parsed.alt_screen is True


def test_at_file_scan_and_safe_expand(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.py").write_text("print('hi')\n", encoding="utf-8")
    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("secret", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("TOP-SECRET", encoding="utf-8")

    matches = scan_files_for_at("", ws)
    assert "hello.py" in matches
    assert "src/" in matches
    assert ".git/" not in matches
    assert scan_files_for_at("../", ws) == []

    expanded = expand_at_refs("看看 @hello.py 和 @../outside.txt", ws)
    assert "[File: hello.py]" in expanded
    assert "print('hi')" in expanded
    assert "TOP-SECRET" not in expanded
    assert "@../outside.txt" in expanded


async def test_run_prompt_text_and_auto_approval(tmp_path):
    responses = [
        [
            ToolCallStart(tool_id="c1", tool_name="write_file"),
            ToolCallComplete(
                tool_id="c1",
                tool_name="write_file",
                arguments={"file_path": "out.txt", "content": "from-cli\n"},
            ),
            StreamEnd(input_tokens=10, output_tokens=8),
        ],
        [
            TextDelta(text="已写入 out.txt"),
            StreamEnd(input_tokens=20, output_tokens=6),
        ],
    ]
    runtime = _make_runtime(tmp_path, responses, mode="default")
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = await run_prompt(
        runtime,
        "写一个 out.txt",
        output_format="text",
        stdout=stdout,
        stderr=stderr,
        connect_mcp=False,
    )

    assert code == 0
    assert stdout.getvalue().strip() == "已写入 out.txt"
    assert (runtime.project_root / "out.txt").read_text(encoding="utf-8") == "from-cli\n"
    assert len(runtime.current_session.load_messages()) == 4


async def test_run_prompt_stream_json_ndjson(tmp_path):
    responses = [
        [
            ThinkingDelta(text="先想一下"),
            ToolCallStart(tool_id="c1", tool_name="glob"),
            ToolCallComplete(
                tool_id="c1",
                tool_name="glob",
                arguments={"pattern": "*.txt"},
            ),
            StreamEnd(input_tokens=12, output_tokens=5),
        ],
        [
            TextDelta(text="扫描完成"),
            StreamEnd(input_tokens=22, output_tokens=4),
        ],
    ]
    runtime = _make_runtime(tmp_path, responses)
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = await run_prompt(
        runtime,
        "扫描 txt",
        output_format="stream-json",
        stdout=stdout,
        stderr=stderr,
        connect_mcp=False,
    )

    assert code == 0
    events = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    types = [e["type"] for e in events]
    assert "thinking" in types
    assert "tool_use" in types
    assert "tool_result" in types
    assert "assistant" in types
    assert types[-1] == "result"
    assert events[-1]["result"] == "扫描完成"
    assert events[-1]["num_turns"] == 2
    assert events[-1]["tool_calls"] == [{"name": "glob", "is_error": False}]


async def test_cli_command_controller_provider_and_undo(tmp_path):
    runtime = _make_runtime(
        tmp_path,
        [[TextDelta(text="答复"), StreamEnd(input_tokens=5, output_tokens=3)]],
    )
    undone_captured: list[str] = []
    controller = CLICommandController(
        runtime,
        on_undo_text=lambda text: undone_captured.append(text),
    )

    # 切换 Provider
    res = await dispatch_command("/provider fake-b", runtime.command_registry, controller)
    assert res.is_error is False
    assert runtime.current_provider.name == "fake-b"

    # 写入一轮对话后用 /undo 撤销
    u = runtime.conversation.add_user_message("测试撤回")
    a = runtime.conversation.add_assistant_message("好的")
    runtime.current_session.append_message(u)
    runtime.current_session.append_message(a)

    undo_controller = CLICommandController(
        runtime,
        on_undo_text=lambda text: undone_captured.append(text),
    )
    undo_res = await dispatch_command("/undo", runtime.command_registry, undo_controller)
    assert undo_res.is_error is False
    assert undone_captured == ["测试撤回"]
    assert runtime.conversation.message_count == 0
    await runtime.shutdown()


async def test_textual_tui_chat_mode_cycle_undo_and_approval(tmp_path):
    (tmp_path / "workspace").mkdir(exist_ok=True)
    (tmp_path / "workspace" / "note.txt").write_text("hello tui\n", encoding="utf-8")

    responses = [
        # 第 1 轮：只读 read_file + 文本回复
        [
            ToolCallStart(tool_id="t1", tool_name="read_file"),
            ToolCallComplete(
                tool_id="t1",
                tool_name="read_file",
                arguments={"file_path": "note.txt"},
            ),
            StreamEnd(input_tokens=10, output_tokens=5),
        ],
        [
            TextDelta(text="读到了 **hello tui**\n\n```python\nprint('ok')\n```"),
            StreamEnd(input_tokens=18, output_tokens=8),
        ],
        # 第 2 轮：write_file 触发内联审批
        [
            ToolCallStart(tool_id="t2", tool_name="write_file"),
            ToolCallComplete(
                tool_id="t2",
                tool_name="write_file",
                arguments={"file_path": "created.txt", "content": "approved!\n"},
            ),
            StreamEnd(input_tokens=15, output_tokens=6),
        ],
        [
            TextDelta(text="已创建 created.txt"),
            StreamEnd(input_tokens=22, output_tokens=6),
        ],
    ]
    runtime = _make_runtime(tmp_path, responses, mode="default")
    app = AssistantTUI(runtime, connect_mcp=False)

    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()

        # 1. 输入 "/" 触发命令补全弹窗，按 Escape 关闭
        chat_input = app.query_one("#chat-input", ChatInput)
        chat_input.insert("/")
        await pilot.pause()
        popup = app.query_one(CompletionPopup)
        assert popup.is_visible is True
        await pilot.press("escape")
        await pilot.pause()
        assert popup.is_visible is False
        chat_input.clear()

        # 2. Shift+Tab 切换权限模式再切回 default
        await pilot.press("shift+tab")
        await pilot.pause()
        assert runtime.mode == "accept_edits"
        runtime.set_mode("default")

        # 3. 发送第 1 轮消息并等待工具调用与回复完成
        chat_input.insert("读 note.txt")
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if not app._streaming:
                break
        assert app._streaming is False
        assert len(list(app.query(ToolCallBlock))) == 1
        assert len(list(app.query(Markdown))) == 1
        assert runtime.conversation.message_count == 4

        # 4. 输入 /undo 撤销上一轮，原提问应回到输入框
        chat_input.insert("/undo")
        await pilot.press("enter")
        await pilot.pause(0.05)
        assert chat_input.text == "读 note.txt"
        assert runtime.conversation.message_count == 0
        chat_input.clear()

        # 5. 发送第 2 轮触发 write_file 内联审批，按 1 允许本次执行
        chat_input.insert("写 created.txt")
        await pilot.press("enter")
        for _ in range(40):
            await pilot.pause(0.05)
            if list(app.query(InlinePermissionWidget)):
                break
        assert len(list(app.query(InlinePermissionWidget))) == 1

        await pilot.press("1")
        for _ in range(40):
            await pilot.pause(0.05)
            if not app._streaming:
                break

        assert app._streaming is False
        assert (runtime.project_root / "created.txt").read_text(encoding="utf-8") == "approved!\n"
        assert chat_input.disabled is False

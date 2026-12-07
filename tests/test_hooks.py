"""Hook 条件、配置校验、动作执行与生命周期引擎测试。"""

from __future__ import annotations

import asyncio
import sys

import httpx
import pytest

from assistant.core.hooks import (
    Action,
    ActionResult,
    ConditionParseError,
    HookContext,
    HookEngine,
    HookNotification,
    ToolRejectedError,
    execute_action,
    execute_http,
    load_hooks,
    load_hooks_from_files,
    parse_condition,
)
from assistant.core.hooks import engine as engine_module
from assistant.core.hooks import executors as executors_module
from assistant.core.hooks.loader import HookConfigError


def _shell(ps: str, bash: str) -> str:
    return ps if sys.platform == "win32" else bash


# ---------------------------------------------------------------------------
# 条件解析
# ---------------------------------------------------------------------------


def test_parse_condition_equality_inequality_and_fields():
    ctx = HookContext(
        event_name="pre_tool_use",
        tool_name="run_shell",
        tool_args={"command": "git push"},
    )

    assert parse_condition('tool == "run_shell"').evaluate(ctx)
    assert not parse_condition('tool != "run_shell"').evaluate(ctx)
    assert parse_condition('event == "pre_tool_use"').evaluate(ctx)
    assert parse_condition('args.command == "git push"').evaluate(ctx)
    assert parse_condition('target == "git push"').evaluate(ctx)
    assert parse_condition('file_path == ""').evaluate(ctx)
    assert parse_condition(None) is None
    assert parse_condition("   ") is None


def test_parse_condition_regex_and_glob_operators():
    ctx = HookContext(
        tool_name="run_shell",
        tool_args={"command": "git push --force origin main"},
    )

    raw_regex = parse_condition(
        r"args.command =~ /git\s+push\s+.*(--force|-f)/"
    )
    assert raw_regex.evaluate(ctx)

    quoted_regex = parse_condition(
        r'args.command =~ "/git\s+push/"'
    )
    assert quoted_regex.evaluate(ctx)

    assert parse_condition('tool ~= "*shell*"').evaluate(ctx)
    assert not parse_condition('tool ~= "read_*"').evaluate(ctx)

    with pytest.raises(ConditionParseError):
        parse_condition("args.command =~ /([a-z/")


def test_parse_condition_right_value_contains_operator():
    group = parse_condition('args.command == "echo a==b"')
    ctx = HookContext(tool_name="run_shell", tool_args={"command": "echo a==b"})
    assert group.evaluate(ctx)

    group_ne = parse_condition('args.command != "x!=y"')
    ctx_ne = HookContext(tool_name="run_shell", tool_args={"command": "x!=y"})
    assert not group_ne.evaluate(ctx_ne)


def test_parse_condition_logic_and_quotes_aware_splitting():
    group = parse_condition(
        'args.command == "a && b" && tool == "run_shell"'
    )
    assert group is not None
    assert len(group.conditions) == 2
    assert group.logic == "and"
    assert group.evaluate(
        HookContext(tool_name="run_shell", tool_args={"command": "a && b"})
    )
    assert not group.evaluate(
        HookContext(tool_name="run_shell", tool_args={"command": "a && c"})
    )

    regex_group = parse_condition(
        r'args.command =~ /rm\s+-rf.*&&/ || tool == "read_file"'
    )
    assert len(regex_group.conditions) == 2
    assert regex_group.logic == "or"
    assert regex_group.evaluate(
        HookContext(
            tool_name="run_shell",
            tool_args={"command": "rm -rf /tmp && echo done"},
        )
    )
    assert regex_group.evaluate(
        HookContext(tool_name="read_file", tool_args={})
    )


def test_parse_condition_rejects_mixed_logic_and_empty_clause():
    with pytest.raises(ConditionParseError):
        parse_condition('tool == "x" && tool != "y" || event == "z"')
    with pytest.raises(ConditionParseError):
        parse_condition('tool == "x" && ')
    with pytest.raises(ConditionParseError):
        parse_condition("invalid syntax without operator")


def test_condition_str_is_human_readable():
    group = parse_condition(
        r'tool == "run_shell" && args.command =~ /git\s+push/'
    )
    assert str(group) == (
        r'tool == "run_shell" && args.command =~ /git\s+push/'
    )

    or_group = parse_condition('tool == "a" || tool == "b"')
    assert str(or_group) == 'tool == "a" || tool == "b"'

    glob = parse_condition('tool ~= "*shell*"')
    assert str(glob) == 'tool ~= "*shell*"'


# ---------------------------------------------------------------------------
# 配置加载与三层合并
# ---------------------------------------------------------------------------


def test_load_hooks_valid_and_defaults():
    hooks = load_hooks(
        [
            {
                "event": "turn_start",
                "action": {"type": "prompt", "message": "hello"},
            },
            {
                "id": "run-check",
                "event": "pre_tool_use",
                "if": 'tool == "run_shell"',
                "async": False,
                "once": True,
                "action": {"type": "command", "command": "exit 0", "timeout": 5},
            },
        ]
    )

    assert len(hooks) == 2
    assert hooks[0].id == "turn_start_0"
    assert hooks[0].action.timeout == 30
    assert hooks[1].id == "run-check"
    assert hooks[1].once is True
    assert hooks[1].condition is not None


@pytest.mark.parametrize(
    "entry",
    [
        {
            "event": "session_start",
            "reject": True,
            "action": {"type": "prompt", "message": "m"},
        },
        {
            "event": "pre_tool_use",
            "async": True,
            "action": {"type": "prompt", "message": "m"},
        },
        {
            "event": "unknown_event",
            "action": {"type": "prompt", "message": "m"},
        },
        {
            "event": "turn_start",
            "action": {"type": "unknown", "message": "m"},
        },
        {
            "event": "turn_start",
            "action": {"type": "prompt"},
        },
        {
            "event": "turn_start",
            "action": {"type": "command", "command": "echo hi", "timeout": True},
        },
        {
            "event": "turn_start",
            "action": {"type": "command", "command": "echo hi", "timeout": 0},
        },
        {
            "event": "turn_start",
            "if": 'tool == "x" && a == "b" || c == "d"',
            "action": {"type": "prompt", "message": "m"},
        },
    ],
)
def test_load_hooks_rejects_invalid_entries(entry):
    with pytest.raises(HookConfigError):
        load_hooks([entry])


def test_load_hooks_rejects_duplicate_ids():
    entry = {
        "id": "dup",
        "event": "turn_start",
        "action": {"type": "prompt", "message": "m"},
    }
    with pytest.raises(HookConfigError):
        load_hooks([entry, dict(entry)])


def test_load_hooks_from_files_three_layer_merge(tmp_path):
    user = tmp_path / "user-hooks.yaml"
    project = tmp_path / "project-hooks.yaml"
    local = tmp_path / "local-hooks.yaml"

    user.write_text(
        "hooks:\n"
        "  - id: shared\n"
        "    event: turn_start\n"
        "    action: {type: prompt, message: USER}\n"
        "  - id: user-only\n"
        "    event: turn_end\n"
        "    action: {type: prompt, message: USER_ONLY}\n",
        encoding="utf-8",
    )
    project.write_text(
        "hooks:\n"
        "  - id: shared\n"
        "    event: turn_start\n"
        "    action: {type: prompt, message: PROJECT}\n",
        encoding="utf-8",
    )
    local.write_text(
        "- id: shared\n"
        "  event: turn_start\n"
        "  action: {type: prompt, message: LOCAL}\n",
        encoding="utf-8",
    )

    hooks = load_hooks_from_files(user, project, local)
    by_id = {hook.id: hook for hook in hooks}

    assert [hook.id for hook in hooks] == ["shared", "user-only"]
    assert by_id["shared"].action.message == "LOCAL"


def test_load_hooks_from_files_missing_and_bad_root(tmp_path):
    assert load_hooks_from_files(tmp_path / "missing.yaml") == []
    bad = tmp_path / "bad.yaml"
    bad.write_text("just-a-string", encoding="utf-8")
    with pytest.raises(HookConfigError):
        load_hooks_from_files(bad)


# ---------------------------------------------------------------------------
# 动作执行器
# ---------------------------------------------------------------------------


async def test_execute_command_cross_platform_and_env(tmp_path):
    ctx = HookContext(
        event_name="post_tool_use",
        tool_name="read_file",
        tool_args={"file_path": "a b.txt"},
        file_path="a b.txt",
        work_dir=tmp_path,
    )

    echo = await execute_action(
        Action(
            type="command",
            command=_shell("Write-Output HI", "echo HI"),
            timeout=10,
        ),
        ctx,
    )
    assert echo.success is True
    assert "HI" in echo.output

    env_cmd = _shell(
        "Write-Output $env:ASSISTANT_HOOK_FILE_PATH",
        'printf "%s" "$ASSISTANT_HOOK_FILE_PATH"',
    )
    env = await execute_action(
        Action(type="command", command=env_cmd, timeout=10),
        ctx,
    )
    assert env.success is True
    assert "a b.txt" in env.output

    failed = await execute_action(
        Action(type="command", command="exit 1", timeout=10),
        ctx,
    )
    assert failed.success is False
    assert "Exit code: 1" in failed.output


async def test_execute_command_timeout_kills_process(tmp_path):
    ctx = HookContext(work_dir=tmp_path)
    result = await execute_action(
        Action(
            type="command",
            command=_shell(
                "Start-Sleep -Seconds 3",
                "sleep 3",
            ),
            timeout=0.2,
        ),
        ctx,
    )
    assert result.success is False
    assert "timed out" in result.output


async def test_execute_http_uses_async_client_and_timeout(monkeypatch):
    captured: dict[str, object] = {}
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        captured["timeout"] = kwargs.get("timeout")
        return real_client(*args, **kwargs)

    monkeypatch.setattr(executors_module.httpx, "AsyncClient", factory)

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["header"] = request.headers.get("X-Test")
        captured["body"] = request.content.decode()
        return httpx.Response(200, text="ok-body")

    result = await execute_http(
        Action(
            type="http",
            url="https://example.com/$EVENT",
            method="POST",
            body='{"tool": "$TOOL_NAME"}',
            headers={"X-Test": "$TARGET"},
            timeout=3,
        ),
        HookContext(
            event_name="turn_start",
            tool_name="read_file",
            tool_args={"file_path": "note.txt"},
        ),
        transport=httpx.MockTransport(handler),
    )

    assert result.success is True
    assert "HTTP 200" in result.output
    assert "ok-body" in result.output
    assert captured["timeout"] == 3
    assert captured["method"] == "POST"
    assert captured["url"] == "https://example.com/turn_start"
    assert captured["header"] == "note.txt"
    assert captured["body"] == '{"tool": "read_file"}'


async def test_execute_http_returns_failure_for_non_2xx_and_network_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    result = await execute_http(
        Action(type="http", url="https://example.com", timeout=3),
        HookContext(),
        transport=httpx.MockTransport(handler),
    )
    assert result.success is False
    assert "HTTP 500" in result.output

    def raising_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    failure = await execute_http(
        Action(type="http", url="https://example.com", timeout=3),
        HookContext(),
        transport=httpx.MockTransport(raising_handler),
    )
    assert failure.success is False
    assert "HTTP error" in failure.output


async def test_execute_agent_is_stub():
    result = await execute_action(
        Action(type="agent", prompt="do something"),
        HookContext(),
    )
    assert result.success is True
    assert "not yet implemented" in result.output


async def test_execute_agent_with_runner_success_timeout_and_exception():
    async def runner(prompt, ctx, timeout):
        return ActionResult(output=f"runner:{prompt}", success=True)

    context = HookContext(tool_name="read_file")
    result = await execute_action(
        Action(type="agent", prompt="inspect $TOOL_NAME", timeout=1),
        context,
        agent_runner=runner,
    )
    assert result.success is True
    assert result.output == "runner:inspect read_file"

    async def slow_runner(prompt, ctx, timeout):
        await asyncio.sleep(0.2)
        return ActionResult(output="late", success=True)

    timed_out = await execute_action(
        Action(type="agent", prompt="slow", timeout=0.05),
        context,
        agent_runner=slow_runner,
    )
    assert timed_out.success is False
    assert "timed out" in timed_out.output

    async def boom_runner(prompt, ctx, timeout):
        raise RuntimeError("agent boom")

    failed = await execute_action(
        Action(type="agent", prompt="boom", timeout=1),
        context,
        agent_runner=boom_runner,
    )
    assert failed.success is False
    assert "agent boom" in failed.output


async def test_engine_agent_runner_pre_tool_reject_and_fork_isolation():
    async def deny_runner(prompt, ctx, timeout):
        return ActionResult(output="agent says no", success=False)

    engine = HookEngine(
        load_hooks(
            [
                {
                    "id": "agent-gate",
                    "event": "pre_tool_use",
                    "reject": True,
                    "action": {"type": "agent", "prompt": "check"},
                }
            ]
        ),
        agent_runner=deny_runner,
    )

    error, notifications = await engine.run_pre_tool_hooks(
        HookContext(tool_name="run_shell")
    )
    assert isinstance(error, ToolRejectedError)
    assert error.hook_id == "agent-gate"
    assert notifications[0].rejected is True

    fork = engine.fork_isolated()
    assert fork.agent_runner is None
    await engine.aclose()
    await fork.aclose()


# ---------------------------------------------------------------------------
# HookEngine
# ---------------------------------------------------------------------------


def _hook_engine() -> HookEngine:
    hooks = load_hooks(
        [
            {
                "id": "remind",
                "event": "pre_send",
                "action": {"type": "prompt", "message": "REMINDER"},
            }
        ]
    )
    return HookEngine(hooks)


async def test_engine_prompt_hook_collects_prompt_and_notification():
    engine = _hook_engine()
    notifications = await engine.run_hooks(
        "pre_send",
        HookContext(event_name="pre_send"),
    )

    assert [item.hook_id for item in notifications] == ["remind"]
    assert engine.consume_prompt_messages() == ["REMINDER"]
    assert engine.consume_prompt_messages() == []


async def test_engine_pre_tool_reject_prompt_and_command_exit_codes():
    engine = HookEngine(
        load_hooks(
            [
                {
                    "id": "block",
                    "event": "pre_tool_use",
                    "if": 'tool == "run_shell"',
                    "reject": True,
                    "action": {"type": "prompt", "message": "BLOCKED"},
                }
            ]
        )
    )
    error, notifications = await engine.run_pre_tool_hooks(
        HookContext(tool_name="run_shell", tool_args={"command": "rm x"})
    )
    assert isinstance(error, ToolRejectedError)
    assert error.hook_id == "block"
    assert error.reason == "BLOCKED"
    assert notifications[0].rejected is True

    allowed_engine = HookEngine(
        load_hooks(
            [
                {
                    "id": "lint-ok",
                    "event": "pre_tool_use",
                    "reject": True,
                    "action": {"type": "command", "command": "exit 0"},
                }
            ]
        )
    )
    allowed_error, _ = await allowed_engine.run_pre_tool_hooks(
        HookContext(tool_name="run_shell", tool_args={"command": "git status"})
    )
    assert allowed_error is None

    denied_engine = HookEngine(
        load_hooks(
            [
                {
                    "id": "lint-fail",
                    "event": "pre_tool_use",
                    "reject": True,
                    "action": {"type": "command", "command": "exit 2"},
                }
            ]
        )
    )
    denied_error, denied_notes = await denied_engine.run_pre_tool_hooks(
        HookContext(tool_name="run_shell", tool_args={"command": "git push"})
    )
    assert isinstance(denied_error, ToolRejectedError)
    assert denied_notes[0].success is False
    assert denied_notes[0].rejected is True


async def test_engine_once_hook_only_runs_once():
    engine = HookEngine(
        load_hooks(
            [
                {
                    "id": "once-hook",
                    "event": "turn_start",
                    "once": True,
                    "action": {"type": "prompt", "message": "ONCE"},
                }
            ]
        )
    )
    first = await engine.run_hooks("turn_start", HookContext())
    second = await engine.run_hooks("turn_start", HookContext())

    assert len(first) == 1
    assert second == []
    assert engine.consume_prompt_messages() == ["ONCE"]


async def test_engine_async_hook_background_and_aclose():
    engine = HookEngine(
        load_hooks(
            [
                {
                    "id": "async-prompt",
                    "event": "turn_end",
                    "async": True,
                    "action": {"type": "prompt", "message": "ASYNC"},
                }
            ]
        )
    )
    assert await engine.run_hooks("turn_end", HookContext()) == []
    await asyncio.sleep(0.05)
    notifications = engine.drain_notifications()
    assert [item.hook_id for item in notifications] == ["async-prompt"]
    await engine.aclose()

    slow_engine = HookEngine(
        load_hooks(
            [
                {
                    "id": "slow",
                    "event": "turn_end",
                    "async": True,
                    "action": {
                        "type": "command",
                        "command": _shell(
                            "Start-Sleep -Seconds 5",
                            "sleep 5",
                        ),
                        "timeout": 20,
                    },
                }
            ]
        ),
        work_dir=None,
    )
    await slow_engine.run_hooks("turn_end", HookContext())
    await asyncio.sleep(0.05)
    assert slow_engine._background_tasks
    await slow_engine.aclose()
    assert slow_engine._background_tasks == set()


async def test_engine_hook_exception_never_propagates(monkeypatch):
    async def boom(action, ctx, *, agent_runner=None):
        raise RuntimeError("hook boom")

    monkeypatch.setattr(engine_module, "execute_action", boom)
    engine = _hook_engine()

    notifications = await engine.run_hooks(
        "pre_send",
        HookContext(event_name="pre_send"),
    )

    assert len(notifications) == 1
    assert notifications[0].success is False
    assert "hook boom" in notifications[0].output

    pre_engine = HookEngine(
        load_hooks(
            [
                {
                    "id": "pre-boom",
                    "event": "pre_tool_use",
                    "action": {"type": "prompt", "message": "x"},
                }
            ]
        )
    )
    error, pre_notifications = await pre_engine.run_pre_tool_hooks(
        HookContext(tool_name="read_file")
    )
    assert error is None
    assert pre_notifications[0].success is False


async def test_engine_condition_filter_and_fork_isolation():
    engine = HookEngine(
        load_hooks(
            [
                {
                    "id": "only-shell",
                    "event": "turn_start",
                    "once": True,
                    "if": 'tool == "run_shell"',
                    "action": {"type": "prompt", "message": "SHELL"},
                }
            ]
        )
    )
    assert await engine.run_hooks(
        "turn_start",
        HookContext(tool_name="read_file"),
    ) == []
    assert engine.hooks[0].executed is False

    await engine.run_hooks(
        "turn_start",
        HookContext(tool_name="run_shell"),
    )
    assert engine.hooks[0].executed is True
    assert len(engine.drain_notifications()) == 1

    fork = engine.fork_isolated()
    assert fork.hooks[0] is not engine.hooks[0]
    assert fork.hooks[0].executed is False
    assert fork._prompt_messages is not engine._prompt_messages
    assert fork._notifications is not engine._notifications
    assert fork._background_tasks is not engine._background_tasks

    fork_notifications = await fork.run_hooks(
        "turn_start",
        HookContext(tool_name="run_shell"),
    )
    assert [item.hook_id for item in fork_notifications] == ["only-shell"]
    assert fork.consume_prompt_messages() == ["SHELL"]
    assert engine.drain_notifications() == []
    await engine.aclose()
    await fork.aclose()


async def test_engine_notification_drain_clears_queue():
    engine = _hook_engine()
    await engine.run_hooks("pre_send", HookContext())
    first = engine.drain_notifications()
    second = engine.drain_notifications()
    assert len(first) == 1
    assert isinstance(first[0], HookNotification)
    assert second == []

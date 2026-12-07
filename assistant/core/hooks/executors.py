"""Hook 动作执行器：command / prompt / http / agent。"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sys
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from assistant.core.hooks.models import Action, ActionResult, HookContext

logger = logging.getLogger(__name__)

_HTTP_RESPONSE_PREVIEW = 500

HookAgentRunner = Callable[
    [str, HookContext, float],
    Awaitable[ActionResult],
]


async def execute_command(action: Action, ctx: HookContext) -> ActionResult:
    """跨平台执行命令（Windows PowerShell / Unix bash），超时强杀。"""
    command = ctx.expand(action.command)

    if sys.platform == "win32":
        prefix = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "$OutputEncoding = [System.Text.Encoding]::UTF8; "
        )
        args = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            prefix + command,
        ]
    else:
        args = ["bash", "-lc", command]

    env = dict(os.environ)
    env.update(ctx.to_env())

    kwargs: dict[str, Any] = {}
    if ctx.work_dir is not None:
        kwargs["cwd"] = str(ctx.work_dir)

    try:
        process = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            **kwargs,
        )
    except Exception as exc:  # noqa: BLE001 - 启动失败需结构化返回
        return ActionResult(
            output=f"Command execution error: {exc}",
            success=False,
        )

    communicate_task = asyncio.create_task(process.communicate())
    try:
        stdout, _ = await asyncio.wait_for(
            asyncio.shield(communicate_task),
            timeout=action.timeout,
        )
    except asyncio.CancelledError:
        await _kill_and_reap(process, communicate_task)
        raise
    except asyncio.TimeoutError:
        await _kill_and_reap(process, communicate_task)
        return ActionResult(
            output=(
                f"Command timed out after {action.timeout}s: {command}"
            ),
            success=False,
        )
    except Exception as exc:  # noqa: BLE001 - 执行失败需结构化返回
        await _kill_and_reap(process, communicate_task)
        return ActionResult(
            output=f"Command execution error: {exc}",
            success=False,
        )

    output = (
        stdout.decode("utf-8", errors="replace").strip() if stdout else ""
    )
    if process.returncode != 0:
        text = output or "(no output)"
        return ActionResult(
            output=f"{text}\n\nExit code: {process.returncode}",
            success=False,
        )
    return ActionResult(output=output or "(no output)", success=True)


async def _kill_and_reap(
    process: asyncio.subprocess.Process,
    communicate_task: asyncio.Task[Any],
) -> None:
    with contextlib.suppress(Exception):
        process.kill()
    with contextlib.suppress(Exception):
        await communicate_task


async def execute_prompt(action: Action, ctx: HookContext) -> ActionResult:
    """展开提示词动作。"""
    return ActionResult(output=ctx.expand(action.message), success=True)


async def execute_http(
    action: Action,
    ctx: HookContext,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ActionResult:
    """使用原生异步 httpx 发起请求，尊重 action.timeout。"""
    url = ctx.expand(action.url)
    method = (action.method or "POST").upper()
    headers = {
        key: ctx.expand(str(value))
        for key, value in action.headers.items()
    }
    body = ctx.expand(action.body) if action.body else None
    if body and "Content-Type" not in headers:
        headers["Content-Type"] = "application/json"

    try:
        async with httpx.AsyncClient(
            timeout=action.timeout,
            transport=transport,
        ) as client:
            response = await client.request(
                method,
                url,
                headers=headers or None,
                content=body,
            )
            preview = response.text[:_HTTP_RESPONSE_PREVIEW]
            return ActionResult(
                output=f"HTTP {response.status_code}: {preview}",
                success=200 <= response.status_code < 300,
            )
    except Exception as exc:  # noqa: BLE001 - 网络异常转为通知
        return ActionResult(output=f"HTTP error: {exc}", success=False)


async def execute_agent(
    action: Action,
    ctx: HookContext,
    *,
    agent_runner: HookAgentRunner | None = None,
) -> ActionResult:
    if agent_runner is None:
        _ = ctx.expand(action.prompt)
        logger.info(
            "agent hook action is not yet implemented (planned for Step 11)"
        )
        return ActionResult(
            output=(
                "agent hook action is not yet implemented "
                "(planned for Step 11)"
            ),
            success=True,
        )

    prompt = ctx.expand(action.prompt)
    try:
        result = await asyncio.wait_for(
            agent_runner(prompt, ctx, float(action.timeout)),
            timeout=action.timeout,
        )
        if isinstance(result, ActionResult):
            return result
        return ActionResult(output=str(result), success=True)
    except asyncio.TimeoutError:
        return ActionResult(
            output=f"Hook agent action timed out after {action.timeout}s",
            success=False,
        )
    except Exception as exc:  # noqa: BLE001 - Hook 失败转结构化结果
        return ActionResult(
            output=f"Hook agent action failed: {exc}",
            success=False,
        )


async def execute_action(
    action: Action,
    ctx: HookContext,
    *,
    agent_runner: HookAgentRunner | None = None,
) -> ActionResult:
    if action.type == "command":
        return await execute_command(action, ctx)
    if action.type == "prompt":
        return await execute_prompt(action, ctx)
    if action.type == "http":
        return await execute_http(action, ctx)
    if action.type == "agent":
        return await execute_agent(
            action,
            ctx,
            agent_runner=agent_runner,
        )
    return ActionResult(
        output=f"Unknown action type: {action.type}",
        success=False,
    )

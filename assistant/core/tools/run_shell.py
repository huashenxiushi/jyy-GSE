"""run_shell 工具：跨平台执行命令并捕获 UTF-8 输出。"""

from __future__ import annotations

import asyncio
import contextlib
import sys
from typing import cast

from pydantic import BaseModel, Field

from assistant.core.permissions.os_sandbox import OSSandbox, SandboxConfig
from assistant.core.tools.base import Tool, ToolResult


class RunShellParams(BaseModel):
    command: str
    timeout: int = Field(default=30, ge=1, le=300)


class RunShellTool(Tool):
    name = "run_shell"
    description = (
        "Run a shell command in the workspace directory. "
        "On Windows it uses PowerShell; on Linux/macOS it uses bash. "
        "Returns combined stdout/stderr and the exit code."
    )
    params_model = RunShellParams
    category = "command"
    is_concurrency_safe = False

    def __init__(
        self,
        work_dir=None,
        os_sandbox: OSSandbox | None = None,
        sandbox_config: SandboxConfig | None = None,
    ) -> None:
        super().__init__(work_dir)
        self.os_sandbox = os_sandbox
        self.sandbox_config = sandbox_config or SandboxConfig()

    async def execute(self, params: BaseModel) -> ToolResult:
        params = cast(RunShellParams, params)
        command = params.command
        if (
            self.os_sandbox is not None
            and sys.platform != "win32"
            and self.os_sandbox.available()
        ):
            command = self.os_sandbox.wrap(command, self.sandbox_config)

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

        try:
            process = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(self.work_dir),
            )
        except Exception as exc:  # noqa: BLE001 - 启动失败需要结构化返回
            return ToolResult(output=f"Error: failed to start command: {exc}", is_error=True)

        communicate_task = asyncio.create_task(process.communicate())
        try:
            stdout, _ = await asyncio.wait_for(
                asyncio.shield(communicate_task), timeout=params.timeout
            )
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                process.kill()
            with contextlib.suppress(Exception):
                await communicate_task
            raise
        except asyncio.TimeoutError:
            with contextlib.suppress(Exception):
                process.kill()
            with contextlib.suppress(Exception):
                await communicate_task
            return ToolResult(
                output=f"Error: command timed out after {params.timeout}s",
                is_error=True,
            )
        except Exception as exc:  # noqa: BLE001 - 执行失败需要结构化返回
            with contextlib.suppress(Exception):
                process.kill()
            with contextlib.suppress(Exception):
                await communicate_task
            return ToolResult(output=f"Error: command failed: {exc}", is_error=True)

        output = stdout.decode("utf-8", errors="replace").rstrip()
        if not output:
            output = "(no output)"
        if process.returncode != 0:
            output += f"\n\nExit code: {process.returncode}"
        return ToolResult(output=output)

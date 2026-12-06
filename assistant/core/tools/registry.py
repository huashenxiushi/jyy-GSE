"""工具注册中心与统一执行守卫。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from assistant.core.tools.base import (
    DEFAULT_TOOL_TIMEOUT,
    MAX_OUTPUT_CHARS,
    Tool,
    ToolResult,
)
from assistant.core.tools.edit_file import EditFileTool
from assistant.core.tools.glob_tool import GlobTool
from assistant.core.tools.grep_tool import GrepTool
from assistant.core.tools.read_file import ReadFileTool
from assistant.core.tools.run_shell import RunShellTool
from assistant.core.tools.write_file import WriteFileTool


class ToolRegistry:
    """集中注册、导出 Schema 并统一执行工具。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get_schemas(self, protocol: Literal["openai", "anthropic"]) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        for tool in self._tools.values():
            if tool.should_defer:
                continue
            if protocol == "openai":
                schemas.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.get_input_schema(),
                        },
                    }
                )
            elif protocol == "anthropic":
                schemas.append(
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "input_schema": tool.get_input_schema(),
                    }
                )
            else:
                raise ValueError(f"Unsupported protocol: {protocol}")
        return schemas

    async def execute_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        timeout: float = DEFAULT_TOOL_TIMEOUT,
        truncate: bool = True,
    ) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            return ToolResult(output=f"Error: unknown tool '{name}'", is_error=True)

        try:
            params = tool.params_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolResult(
                output=f"Error: invalid arguments for '{name}': {exc}",
                is_error=True,
            )

        effective_timeout: float | int = timeout
        wait_timeout: float | int = timeout
        raw_timeout = getattr(params, "timeout", None)
        if isinstance(raw_timeout, (int, float)):
            effective_timeout = min(max(raw_timeout, 1), 300)
            wait_timeout = effective_timeout + 2

        try:
            result = await asyncio.wait_for(
                tool.execute(params), timeout=wait_timeout
            )
        except asyncio.TimeoutError:
            return ToolResult(
                output=f"Error: tool '{name}' timed out after {effective_timeout}s",
                is_error=True,
            )
        except Exception as exc:  # noqa: BLE001 - 工具异常统一转为结构化结果
            return ToolResult(output=f"Error executing '{name}': {exc}", is_error=True)

        if truncate and len(result.output) > MAX_OUTPUT_CHARS:
            total = len(result.output)
            result = ToolResult(
                output=result.output[:MAX_OUTPUT_CHARS]
                + f"\n... [truncated, total {total} chars]",
                is_error=result.is_error,
            )
        return result


def create_default_registry(work_dir: str | Path | None = None) -> ToolRegistry:
    """注册全部 6 个核心工具。"""
    registry = ToolRegistry()
    for tool_class in (
        ReadFileTool,
        WriteFileTool,
        EditFileTool,
        RunShellTool,
        GlobTool,
        GrepTool,
    ):
        registry.register(tool_class(work_dir))
    return registry

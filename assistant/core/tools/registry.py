"""工具注册中心与统一执行守卫。"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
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
        self._discovered: set[str] = set()

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> bool:
        removed = self._tools.pop(name, None) is not None
        self._discovered.discard(name)
        return removed

    def unregister_prefix(self, prefix: str) -> int:
        names = [
            name for name in self._tools if name.startswith(prefix)
        ]
        for name in names:
            self._tools.pop(name, None)
            self._discovered.discard(name)
        return len(names)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def mark_discovered(self, name: str) -> None:
        if name in self._tools:
            self._discovered.add(name)

    def is_discovered(self, name: str) -> bool:
        return name in self._discovered

    def reset_discovered(self) -> None:
        self._discovered.clear()

    def get_deferred_tool_names(
        self,
        *,
        include_discovered: bool = False,
    ) -> list[str]:
        return sorted(
            tool.name
            for tool in self._tools.values()
            if tool.should_defer
            and (include_discovered or tool.name not in self._discovered)
        )

    def find_deferred_tools_by_names(
        self,
        names: Sequence[str],
    ) -> list[Tool]:
        deferred = [
            tool
            for tool in self._tools.values()
            if tool.should_defer
        ]
        matched: list[Tool] = []
        seen: set[str] = set()

        for raw_name in names:
            requested = raw_name.strip()
            if not requested:
                continue
            exact = self._tools.get(requested)
            candidates: list[Tool] = []
            if exact is not None and exact.should_defer:
                candidates = [exact]
            else:
                for tool in deferred:
                    short = tool.name.split("__")[-1]
                    remote = getattr(tool, "remote_name", None)
                    if (
                        short == requested
                        or remote == requested
                        or tool.name.endswith(f"__{requested}")
                    ):
                        candidates.append(tool)
            if len(candidates) != 1:
                continue
            tool = candidates[0]
            if tool.name not in seen:
                seen.add(tool.name)
                matched.append(tool)
        return matched

    def search_deferred_tools(
        self,
        query: str,
        max_results: int = 5,
    ) -> list[Tool]:
        normalized = (query or "").strip().lower()
        if not normalized:
            return []
        tokens = [
            token
            for token in re.split(r"[\s_-]+", normalized)
            if token
        ]

        scored: list[tuple[int, Tool]] = []
        for tool in self._tools.values():
            if not tool.should_defer:
                continue
            name = tool.name.lower()
            description = tool.description.lower()
            schema = tool.get_input_schema()
            properties = schema.get("properties", {})
            param_names = " ".join(
                str(key).lower()
                for key in (
                    properties if isinstance(properties, dict) else {}
                )
            )

            score = 0
            if normalized in name:
                score += 10
            if normalized in description:
                score += 5
            for token in tokens:
                if token in name:
                    score += 3
                if token in description:
                    score += 2
                if token in param_names:
                    score += 1
            if score > 0:
                scored.append((score, tool))

        scored.sort(key=lambda item: (-item[0], item[1].name))
        return [
            tool for _score, tool in scored[: max(1, max_results)]
        ]

    @staticmethod
    def format_schema(
        tool: Tool,
        protocol: Literal["openai", "anthropic"],
    ) -> dict[str, Any]:
        if protocol == "openai":
            return {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.get_input_schema(),
                },
            }
        if protocol == "anthropic":
            return {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.get_input_schema(),
            }
        raise ValueError(f"Unsupported protocol: {protocol}")

    def get_schemas(
        self,
        protocol: Literal["openai", "anthropic"],
    ) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        for tool in self._tools.values():
            if (
                tool.should_defer
                and tool.name not in self._discovered
            ):
                continue
            schemas.append(self.format_schema(tool, protocol))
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

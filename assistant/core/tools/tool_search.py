"""ToolSearch：按名称或关键词加载延迟 MCP 工具 Schema。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field

from assistant.core.tools.base import Tool, ToolResult
from assistant.core.tools.registry import ToolRegistry


class ToolSearchParams(BaseModel):
    query: str = Field(
        description=(
            "Search keywords for deferred tools, or "
            "'select:<name1>[,<name2>...]' to load specific "
            "deferred tools by exact name."
        )
    )
    max_results: int = Field(default=5, ge=1, le=20)


class ToolSearchTool(Tool):
    name = "tool_search"
    description = (
        "Search and load deferred external (MCP) tools on demand. "
        "Use 'select:<tool_name>[,<tool_name>...]' to load known "
        "deferred tools directly, or pass keywords to find relevant "
        "tools. Loaded tools become callable on the next turn."
    )
    params_model = ToolSearchParams
    category = "read"
    is_concurrency_safe = True
    should_defer = False

    def __init__(
        self,
        registry: ToolRegistry,
        protocol_getter: (
            Callable[[], Literal["openai", "anthropic"]] | None
        ) = None,
        work_dir: str | Path | None = None,
    ) -> None:
        super().__init__(work_dir)
        self.registry = registry
        self.protocol_getter = protocol_getter

    def _remaining_message(self) -> str:
        remaining = self.registry.get_deferred_tool_names()
        if not remaining:
            return "当前没有尚未发现的延迟工具。"
        preview = remaining[:30]
        suffix = (
            f" ... and {len(remaining) - 30} more"
            if len(remaining) > 30
            else ""
        )
        return (
            "未匹配到延迟工具。当前剩余未发现工具："
            + ", ".join(preview)
            + suffix
        )

    async def execute(self, params: BaseModel) -> ToolResult:
        assert isinstance(params, ToolSearchParams)
        query = params.query.strip()
        if query.lower().startswith("select:"):
            names = [
                item.strip()
                for item in query[len("select:") :].split(",")
                if item.strip()
            ]
            matched = self.registry.find_deferred_tools_by_names(names)
        else:
            matched = self.registry.search_deferred_tools(
                query,
                params.max_results,
            )

        if not matched:
            return ToolResult(output=self._remaining_message())

        # 先按工具名标记，再格式化 Schema，兼容 OpenAI/Anthropic。
        for tool in matched:
            self.registry.mark_discovered(tool.name)

        protocol = (
            self.protocol_getter()
            if self.protocol_getter is not None
            else "openai"
        )
        schemas = [
            self.registry.format_schema(tool, protocol)
            for tool in matched
        ]
        body = json.dumps(schemas, ensure_ascii=False, indent=2)
        names = ", ".join(tool.name for tool in matched)
        return ToolResult(
            output=(
                f"Loaded {len(matched)} deferred tool(s): {names}\n"
                f"They are callable starting from the next turn.\n"
                f"```json\n{body}\n```"
            )
        )

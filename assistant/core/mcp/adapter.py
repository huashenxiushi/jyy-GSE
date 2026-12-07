"""MCP 工具命名与 Tool 适配器。"""

from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from assistant.core.mcp.protocol import MCPError, MCPToolDef
from assistant.core.tools.base import Tool, ToolResult

MAX_TOOL_NAME_LEN = 64
_INVALID_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]")


def _sanitize(value: str, fallback: str) -> str:
    cleaned = _INVALID_NAME_CHARS.sub("_", value).strip("_")
    return cleaned or fallback


def make_mcp_tool_name(server_name: str, tool_name: str) -> str:
    """生成 `mcp__<server>__<tool>` 安全名称，超长时附短哈希。"""
    safe_server = _sanitize(server_name, "server")
    safe_tool = _sanitize(tool_name, "tool")
    full = f"mcp__{safe_server}__{safe_tool}"
    if len(full) <= MAX_TOOL_NAME_LEN:
        return full
    digest = hashlib.sha256(
        f"{server_name}:{tool_name}".encode("utf-8")
    ).hexdigest()[:6]
    return f"{full[: MAX_TOOL_NAME_LEN - 7]}_{digest}"


class _MCPPassThroughParams(BaseModel):
    model_config = ConfigDict(extra="allow")


class MCPToolAdapter(Tool):
    """把远端 MCP 工具包装为本地 Tool，完整保留 inputSchema。"""

    def __init__(
        self,
        client: Any,
        server_name: str,
        tool_def: MCPToolDef,
        *,
        defer: bool = True,
        work_dir: str | Path | None = None,
    ) -> None:
        super().__init__(work_dir)
        self._client = client
        self.server_name = server_name
        self.remote_name = tool_def.name
        self.name = make_mcp_tool_name(server_name, tool_def.name)
        self.description = (
            f"[MCP:{server_name}] "
            f"{tool_def.description or tool_def.name}"
        )
        self.should_defer = defer
        self.category = (
            "read"
            if tool_def.read_only_hint and not tool_def.destructive_hint
            else "command"
        )
        self.is_concurrency_safe = self.category == "read"
        self.params_model = _MCPPassThroughParams
        self._input_schema = copy.deepcopy(tool_def.input_schema)

    def get_input_schema(self) -> dict[str, Any]:
        schema = copy.deepcopy(self._input_schema)
        if "type" not in schema:
            schema["type"] = "object"
        if "properties" not in schema:
            schema["properties"] = {}
        return schema

    async def execute(self, params: BaseModel) -> ToolResult:
        arguments = params.model_dump()
        required = self.get_input_schema().get("required", [])
        if isinstance(required, list):
            missing = [
                key
                for key in required
                if isinstance(key, str) and key not in arguments
            ]
            if missing:
                return ToolResult(
                    output=(
                        f"Error: missing required MCP argument(s): "
                        f"{', '.join(missing)}"
                    ),
                    is_error=True,
                )
        try:
            result = await self._client.call_tool(
                self.remote_name,
                arguments,
            )
        except MCPError as exc:
            return ToolResult(
                output=(
                    f"Error calling MCP tool '{self.name}': {exc}"
                ),
                is_error=True,
            )
        return ToolResult(
            output=result.text,
            is_error=result.is_error,
        )

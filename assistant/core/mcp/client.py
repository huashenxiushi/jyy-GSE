"""MCP 客户端：握手、分页拉取工具与调用工具。"""

from __future__ import annotations

from typing import Any

from assistant.core.mcp.config import MCPServerConfig
from assistant.core.mcp.protocol import (
    CLIENT_INFO,
    MCP_PROTOCOL_VERSION,
    MCPCallResult,
    MCPServerInfo,
    MCPToolDef,
    extract_tool_result_text,
)
from assistant.core.mcp.transports import (
    MCPTransport,
    StdioTransport,
    StreamableHttpTransport,
)


class MCPClient:
    def __init__(
        self,
        config: MCPServerConfig,
        *,
        transport: MCPTransport | None = None,
    ) -> None:
        self.config = config
        if transport is not None:
            self._transport = transport
        elif config.transport == "stdio":
            self._transport = StdioTransport(config)
        else:
            self._transport = StreamableHttpTransport(config)
        self._server_info = MCPServerInfo(
            name=config.name,
            transport=config.transport,
        )
        self._closed = False

    @property
    def is_alive(self) -> bool:
        return (
            not self._closed
            and self._transport.is_alive
        )

    @property
    def instructions(self) -> str:
        return self._server_info.instructions

    @property
    def server_info(self) -> MCPServerInfo:
        return self._server_info

    async def connect(self) -> MCPServerInfo:
        try:
            await self._transport.start()
            result = await self._transport.send_request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": CLIENT_INFO,
                },
            )
            await self._transport.send_notification(
                "notifications/initialized"
            )
        except Exception:
            await self.close()
            raise

        payload = result if isinstance(result, dict) else {}
        server = payload.get("serverInfo")
        server = server if isinstance(server, dict) else {}
        self._server_info = MCPServerInfo(
            name=self.config.name,
            transport=self.config.transport,
            server_name=str(server.get("name", "")),
            server_version=str(server.get("version", "")),
            instructions=str(payload.get("instructions", "") or ""),
        )
        self._closed = False
        return self._server_info

    async def list_tools(self) -> list[MCPToolDef]:
        tools: list[MCPToolDef] = []
        cursor: str | None = None
        for _ in range(50):
            params: dict[str, Any] = {}
            if cursor:
                params["cursor"] = cursor
            result = await self._transport.send_request(
                "tools/list",
                params or None,
            )
            payload = result if isinstance(result, dict) else {}
            raw_tools = payload.get("tools")
            if isinstance(raw_tools, list):
                for item in raw_tools:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("name")
                    if not isinstance(name, str) or not name:
                        continue
                    schema = item.get("inputSchema")
                    if not isinstance(schema, dict):
                        schema = {
                            "type": "object",
                            "properties": {},
                        }
                    annotations = item.get("annotations")
                    annotations = (
                        annotations
                        if isinstance(annotations, dict)
                        else {}
                    )
                    tools.append(
                        MCPToolDef(
                            name=name,
                            description=str(
                                item.get("description", "") or ""
                            ),
                            input_schema=schema,
                            read_only_hint=bool(
                                annotations.get("readOnlyHint", False)
                            ),
                            destructive_hint=bool(
                                annotations.get(
                                    "destructiveHint",
                                    False,
                                )
                            ),
                        )
                    )

            next_cursor = payload.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor:
                break
            cursor = next_cursor
        return tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> MCPCallResult:
        result = await self._transport.send_request(
            "tools/call",
            {"name": name, "arguments": arguments},
        )
        payload = result if isinstance(result, dict) else {}
        return extract_tool_result_text(payload)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._transport.close()

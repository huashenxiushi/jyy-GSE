"""MCP 多 Server 生命周期管理与工具注册。"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal, Sequence

from assistant.core.mcp.adapter import MCPToolAdapter
from assistant.core.mcp.client import MCPClient
from assistant.core.mcp.config import MCPServerConfig

if TYPE_CHECKING:
    from assistant.core.tools.registry import ToolRegistry


@dataclass(frozen=True)
class ServerStatus:
    name: str
    transport: Literal["stdio", "http"]
    status: Literal["connected", "error", "disabled"]
    tool_names: tuple[str, ...] = ()
    instructions: str = ""
    error: str = ""


@dataclass
class ConnectResult:
    tools: list[MCPToolAdapter] = field(default_factory=list)
    servers: list[ServerStatus] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class MCPManager:
    def __init__(
        self,
        configs: Sequence[MCPServerConfig] | None = None,
        *,
        client_factory: Callable[[MCPServerConfig], Any] | None = None,
    ) -> None:
        self.configs: list[MCPServerConfig] = list(configs or ())
        self._client_factory = client_factory or (
            lambda config: MCPClient(config)
        )
        self._clients: dict[str, Any] = {}
        self._tools: dict[str, list[MCPToolAdapter]] = {}
        self._statuses: dict[str, ServerStatus] = {}

    def load_configs(
        self,
        configs: Sequence[MCPServerConfig],
    ) -> None:
        self.configs = list(configs)

    async def connect_all(self) -> ConnectResult:
        await self.shutdown()

        tools: list[MCPToolAdapter] = []
        statuses: list[ServerStatus] = []
        errors: list[str] = []

        for config in self.configs:
            if not config.enabled:
                status = ServerStatus(
                    name=config.name,
                    transport=config.transport,
                    status="disabled",
                )
                statuses.append(status)
                self._statuses[config.name] = status
                continue

            client = self._client_factory(config)
            try:
                info = await client.connect()
                remote_tools = await client.list_tools()
                adapters = [
                    MCPToolAdapter(
                        client,
                        config.name,
                        tool_def,
                        defer=config.defer_tools,
                    )
                    for tool_def in remote_tools
                ]
                self._clients[config.name] = client
                self._tools[config.name] = adapters
                tools.extend(adapters)
                status = ServerStatus(
                    name=config.name,
                    transport=config.transport,
                    status="connected",
                    tool_names=tuple(
                        adapter.name for adapter in adapters
                    ),
                    instructions=info.instructions,
                )
            except Exception as exc:  # noqa: BLE001 - 单点失败隔离
                errors.append(f"{config.name}: {exc}")
                with contextlib.suppress(Exception):
                    await client.close()
                status = ServerStatus(
                    name=config.name,
                    transport=config.transport,
                    status="error",
                    error=str(exc),
                )
            statuses.append(status)
            self._statuses[config.name] = status

        return ConnectResult(
            tools=tools,
            servers=statuses,
            errors=errors,
        )

    async def register_all_tools(
        self,
        registry: "ToolRegistry",
    ) -> ConnectResult:
        result = await self.connect_all()
        for tool in result.tools:
            registry.register(tool)
        return result

    async def reload(
        self,
        registry: "ToolRegistry",
        configs: Sequence[MCPServerConfig],
    ) -> ConnectResult:
        await self.shutdown()
        registry.unregister_prefix("mcp__")
        registry.reset_discovered()
        self.load_configs(configs)
        return await self.register_all_tools(registry)

    def list_server_statuses(self) -> list[ServerStatus]:
        return list(self._statuses.values())

    def get_server_instructions(self) -> list[tuple[str, str]]:
        instructions: list[tuple[str, str]] = []
        for name, client in self._clients.items():
            text = getattr(client, "instructions", "")
            if isinstance(text, str) and text.strip():
                instructions.append((name, text.strip()))
        return instructions

    async def shutdown(self) -> None:
        for client in list(self._clients.values()):
            with contextlib.suppress(Exception):
                await client.close()
        self._clients.clear()
        self._tools.clear()
        self._statuses.clear()

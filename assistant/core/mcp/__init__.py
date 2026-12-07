"""MCP 客户端、双传输、适配器与多 Server 管理器公共出口。"""

from assistant.core.mcp.adapter import MCPToolAdapter, make_mcp_tool_name
from assistant.core.mcp.client import MCPClient
from assistant.core.mcp.config import (
    MCPConfigError,
    MCPServerConfig,
    load_mcp_configs_from_files,
    resolve_env_template,
)
from assistant.core.mcp.manager import ConnectResult, MCPManager, ServerStatus
from assistant.core.mcp.protocol import (
    CLIENT_INFO,
    MCP_PROTOCOL_VERSION,
    JsonRpcError,
    MCPCallResult,
    MCPConnectionError,
    MCPError,
    MCPServerInfo,
    MCPTimeoutError,
    MCPToolDef,
    build_notification,
    build_request,
    extract_tool_result_text,
)
from assistant.core.mcp.transports import (
    MCPTransport,
    StdioTransport,
    StreamableHttpTransport,
)

__all__ = [
    "CLIENT_INFO",
    "MCP_PROTOCOL_VERSION",
    "ConnectResult",
    "JsonRpcError",
    "MCPCallResult",
    "MCPClient",
    "MCPConfigError",
    "MCPConnectionError",
    "MCPError",
    "MCPManager",
    "MCPServerConfig",
    "MCPServerInfo",
    "MCPTimeoutError",
    "MCPToolAdapter",
    "MCPToolDef",
    "MCPTransport",
    "ServerStatus",
    "StdioTransport",
    "StreamableHttpTransport",
    "build_notification",
    "build_request",
    "extract_tool_result_text",
    "load_mcp_configs_from_files",
    "make_mcp_tool_name",
    "resolve_env_template",
]

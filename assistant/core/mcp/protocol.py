"""MCP JSON-RPC 2.0 协议常量、异常与数据模型。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

MCP_PROTOCOL_VERSION = "2025-03-26"
CLIENT_INFO = {"name": "assistant", "version": "0.1.0"}


class MCPError(Exception):
    """MCP 客户端错误基类。"""


class MCPConnectionError(MCPError):
    """传输层连接、进程退出或非法响应。"""


class MCPTimeoutError(MCPError):
    """MCP 请求超时。"""


class JsonRpcError(MCPError):
    """服务端返回 JSON-RPC error。"""

    def __init__(
        self,
        code: int,
        message: str,
        data: Any = None,
    ) -> None:
        self.code = code
        self.message = message
        self.data = data
        super().__init__(f"JSON-RPC error {code}: {message}")


@dataclass(frozen=True)
class MCPToolDef:
    name: str
    description: str
    input_schema: dict[str, Any]
    read_only_hint: bool = False
    destructive_hint: bool = False


@dataclass(frozen=True)
class MCPCallResult:
    text: str
    is_error: bool = False


@dataclass(frozen=True)
class MCPServerInfo:
    name: str
    transport: Literal["stdio", "http"]
    server_name: str = ""
    server_version: str = ""
    instructions: str = ""


def build_request(
    request_id: int,
    method: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
    }
    if params is not None:
        payload["params"] = params
    return payload


def build_notification(
    method: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        payload["params"] = params
    return payload


def extract_tool_result_text(result: dict[str, Any]) -> MCPCallResult:
    """把 MCP content 数组转换为可读文本，并保留 isError。"""
    blocks = result.get("content", [])
    parts: list[str] = []
    if isinstance(blocks, list):
        for block in blocks:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text":
                parts.append(str(block.get("text", "")))
            elif block_type == "image":
                mime = block.get("mimeType", "image/*")
                parts.append(f"[image: {mime}]")
            elif block_type == "resource":
                resource = block.get("resource")
                if isinstance(resource, dict):
                    if "text" in resource:
                        parts.append(str(resource["text"]))
                    else:
                        parts.append(
                            f"[binary resource: {resource.get('uri', '')}]"
                        )
                else:
                    parts.append("[binary resource]")

    text = "\n".join(part for part in parts if part).strip()
    return MCPCallResult(
        text=text or "(no output)",
        is_error=bool(result.get("isError", False)),
    )

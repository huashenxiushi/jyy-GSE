"""MCP 三层 YAML 配置加载、校验与环境变量模板。"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

_ENV_TEMPLATE_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class MCPConfigError(ValueError):
    """MCP YAML 配置语法或字段非法。"""


@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    command: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = 30.0
    enabled: bool = True
    defer_tools: bool = True

    @property
    def transport(self) -> Literal["stdio", "http"]:
        return "stdio" if self.command is not None else "http"


def resolve_env_template(value: str) -> str:
    """展开 `${VAR}`；变量缺失或为空时抛出 MCPConfigError。"""

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        resolved = os.environ.get(name, "")
        if not resolved:
            raise MCPConfigError(f"环境变量未设置或为空: {name}")
        return resolved

    return _ENV_TEMPLATE_RE.sub(_replace, value)


def resolve_env_mapping(values: dict[str, str]) -> dict[str, str]:
    return {
        key: resolve_env_template(value)
        for key, value in values.items()
    }


def _expect_str(value: Any, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise MCPConfigError(f"{label} 必须是字符串")
    if not allow_empty and not value.strip():
        raise MCPConfigError(f"{label} 不能为空")
    return value


def _string_mapping(value: Any, label: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise MCPConfigError(f"{label} 必须是字符串映射")
    result: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise MCPConfigError(f"{label} 的键和值都必须是字符串")
        result[key] = item
    return result


def _parse_server(name: Any, entry: Any) -> MCPServerConfig:
    if not isinstance(name, str) or not name.strip():
        raise MCPConfigError("MCP Server 名称必须是非空字符串")
    if not isinstance(entry, dict):
        raise MCPConfigError(f"Server '{name}' 配置必须是映射")

    command = entry.get("command")
    url = entry.get("url")
    if command is not None and url is not None:
        raise MCPConfigError(
            f"Server '{name}' 的 command 与 url 不能同时指定"
        )
    if command is None and url is None:
        raise MCPConfigError(
            f"Server '{name}' 必须二选一提供 command 或 url"
        )

    if command is not None:
        command = _expect_str(command, f"Server '{name}'.command")
    if url is not None:
        url = _expect_str(url, f"Server '{name}'.url")

    raw_args = entry.get("args", [])
    if raw_args is None:
        raw_args = []
    if not isinstance(raw_args, list) or any(
        not isinstance(item, str) for item in raw_args
    ):
        raise MCPConfigError(f"Server '{name}'.args 必须是字符串列表")

    raw_cwd = entry.get("cwd")
    cwd = None
    if raw_cwd is not None:
        cwd = _expect_str(raw_cwd, f"Server '{name}'.cwd")

    raw_timeout = entry.get("timeout", 30.0)
    if (
        isinstance(raw_timeout, bool)
        or not isinstance(raw_timeout, (int, float))
        or raw_timeout <= 0
    ):
        raise MCPConfigError(f"Server '{name}'.timeout 必须是正数")

    def _bool_field(field_name: str, default: bool) -> bool:
        value = entry.get(field_name, default)
        if not isinstance(value, bool):
            raise MCPConfigError(
                f"Server '{name}'.{field_name} 必须是布尔值"
            )
        return value

    return MCPServerConfig(
        name=name,
        command=command,
        args=tuple(raw_args),
        env=_string_mapping(entry.get("env"), f"Server '{name}'.env"),
        cwd=cwd,
        url=url,
        headers=_string_mapping(
            entry.get("headers"),
            f"Server '{name}'.headers",
        ),
        timeout=float(raw_timeout),
        enabled=_bool_field("enabled", True),
        defer_tools=_bool_field("defer_tools", True),
    )


def _read_config_file(path: Path) -> dict[str, MCPServerConfig]:
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise MCPConfigError(f"无法读取 MCP 配置 {path}: {exc}") from exc

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise MCPConfigError(f"MCP 配置 {path} 顶层必须是映射")

    raw_servers = data.get("mcp_servers")
    if raw_servers is None:
        raw_servers = data.get("servers", {})
    if raw_servers is None:
        return {}
    if not isinstance(raw_servers, dict):
        raise MCPConfigError(
            f"MCP 配置 {path} 的 mcp_servers/servers 必须是映射"
        )

    return {
        name: _parse_server(name, entry)
        for name, entry in raw_servers.items()
    }


def load_mcp_configs_from_files(
    user_path: str | Path | None,
    project_path: str | Path | None = None,
    local_path: str | Path | None = None,
) -> list[MCPServerConfig]:
    """按 user → project → local 合并，同名 Server 高优先覆盖。"""
    merged: dict[str, MCPServerConfig] = {}
    for raw_path in (user_path, project_path, local_path):
        if raw_path is None:
            continue
        path = Path(raw_path).expanduser()
        merged.update(_read_config_file(path))
    return list(merged.values())

"""MCP 配置、双传输、适配器、管理器与延迟加载量化测试。"""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from assistant.core.mcp import (
    ConnectResult,
    MCPCallResult,
    MCPClient,
    MCPConfigError,
    MCPConnectionError,
    MCPManager,
    MCPServerConfig,
    MCPServerInfo,
    MCPTimeoutError,
    MCPToolAdapter,
    MCPToolDef,
    StdioTransport,
    StreamableHttpTransport,
    load_mcp_configs_from_files,
    make_mcp_tool_name,
    resolve_env_template,
)
from assistant.core.tools.registry import ToolRegistry, create_default_registry
from assistant.core.tools.tool_search import ToolSearchTool

MOCK_SERVER = textwrap.dedent(
    """
    import json
    import sys
    import time

    TOOLS_PAGE_ONE = [
        {
            "name": "ping",
            "description": "Ping the mock server",
            "inputSchema": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "write",
            "description": "Write something",
            "inputSchema": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
            },
            "annotations": {
                "readOnlyHint": False,
                "destructiveHint": True,
            },
        },
    ]
    TOOLS_PAGE_TWO = [
        {
            "name": "fail",
            "description": "Always fails",
            "inputSchema": {"type": "object", "properties": {}},
        }
    ]

    def send(payload):
        sys.stdout.write(json.dumps(payload) + "\\n")
        sys.stdout.flush()

    for line in sys.stdin:
        try:
            request = json.loads(line)
        except Exception:
            continue
        method = request.get("method")
        request_id = request.get("id")
        params = request.get("params") or {}
        if method == "initialize":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": None,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "serverInfo": {"name": "mock", "version": "1.0"},
                        "instructions": "Mock MCP instructions",
                    },
                }
            )
        elif method == "tools/list":
            if params.get("cursor") == "page2":
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {"tools": TOOLS_PAGE_TWO},
                    }
                )
            else:
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "tools": TOOLS_PAGE_ONE,
                            "nextCursor": "page2",
                        },
                    }
                )
        elif method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if name == "slow":
                time.sleep(1.0)
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [{"type": "text", "text": "slow"}]
                        },
                    }
                )
            elif name == "fail":
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [
                                {"type": "text", "text": "failed"}
                            ],
                            "isError": True,
                        },
                    }
                )
            else:
                text = arguments.get("message", "pong")
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [
                                {"type": "text", "text": text}
                            ]
                        },
                    }
                )
    """
)

CRASH_SERVER = textwrap.dedent(
    """
    import sys
    import time

    time.sleep(0.1)
    sys.stderr.write("mock stderr fatal\\n")
    sys.stderr.flush()
    sys.exit(3)
    """
)


def _write_script(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def _stdio_config(script: Path, *, name: str = "mock", timeout: float = 10.0):
    return MCPServerConfig(
        name=name,
        command=sys.executable,
        args=(str(script),),
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


def test_config_three_layer_merge_and_template(monkeypatch, tmp_path):
    user = tmp_path / "user-mcp.yaml"
    project = tmp_path / "project-mcp.yaml"
    local = tmp_path / "local-mcp.yaml"
    user.write_text(
        "mcp_servers:\n"
        "  alpha:\n"
        "    command: python-user\n"
        "    timeout: 10\n"
        "  beta:\n"
        '    url: "https://user.example/mcp"\n'
        "    headers:\n"
        '      Authorization: "Bearer ${MCP_TOKEN}"\n',
        encoding="utf-8",
    )
    project.write_text(
        "servers:\n"
        "  alpha:\n"
        "    command: python-project\n"
        "    timeout: 20\n",
        encoding="utf-8",
    )
    local.write_text(
        "mcp_servers:\n"
        "  alpha:\n"
        "    command: python-local\n"
        "    timeout: 5\n"
        "    defer_tools: false\n",
        encoding="utf-8",
    )

    configs = load_mcp_configs_from_files(user, project, local)
    by_name = {config.name: config for config in configs}

    assert [config.name for config in configs] == ["alpha", "beta"]
    assert by_name["alpha"].command == "python-local"
    assert by_name["alpha"].timeout == 5.0
    assert by_name["alpha"].defer_tools is False
    assert by_name["beta"].headers["Authorization"] == "Bearer ${MCP_TOKEN}"

    monkeypatch.setenv("MCP_TOKEN", "secret")
    assert (
        resolve_env_template(by_name["beta"].headers["Authorization"])
        == "Bearer secret"
    )
    with pytest.raises(MCPConfigError):
        resolve_env_template("${MISSING_MCP_TOKEN}")


@pytest.mark.parametrize(
    "entry",
    [
        {"command": "python", "url": "https://example.com"},
        {"timeout": 5},
        {"command": "python", "timeout": True},
        {"command": "python", "timeout": 0},
        {"command": "python", "args": "not-a-list"},
        {"command": "python", "env": {"KEY": 1}},
        {"command": "python", "headers": ["x"]},
        {"command": "python", "enabled": "maybe"},
    ],
)
def test_config_rejects_invalid_server(entry, tmp_path):
    path = tmp_path / "mcp.yaml"
    path.write_text(
        yaml.safe_dump({"mcp_servers": {"bad": entry}}),
        encoding="utf-8",
    )
    with pytest.raises(MCPConfigError):
        load_mcp_configs_from_files(path)


def test_config_missing_file_is_empty(tmp_path):
    assert load_mcp_configs_from_files(tmp_path / "missing.yaml") == []


# ---------------------------------------------------------------------------
# stdio 真实子进程端到端
# ---------------------------------------------------------------------------


async def test_stdio_client_end_to_end(tmp_path):
    script = _write_script(tmp_path, "mock_mcp.py", MOCK_SERVER)
    client = MCPClient(_stdio_config(script))

    info = await client.connect()
    assert info.server_name == "mock"
    assert info.instructions == "Mock MCP instructions"

    tools = await client.list_tools()
    assert [tool.name for tool in tools] == ["ping", "write", "fail"]
    assert tools[0].read_only_hint is True
    assert tools[1].destructive_hint is True

    ping = await client.call_tool("ping", {"message": "hello"})
    assert ping.text == "hello"
    assert ping.is_error is False

    failed = await client.call_tool("fail", {})
    assert failed.text == "failed"
    assert failed.is_error is True

    await client.close()
    assert client.is_alive is False


async def test_stdio_stderr_diagnostics_on_crash(tmp_path):
    script = _write_script(tmp_path, "crash_mcp.py", CRASH_SERVER)
    client = MCPClient(_stdio_config(script))

    with pytest.raises(MCPConnectionError) as exc_info:
        await client.connect()

    assert "mock stderr fatal" in str(exc_info.value)


async def test_stdio_stdout_loop_has_no_typeerror_on_crash(tmp_path):
    script = _write_script(tmp_path, "crash_mcp.py", CRASH_SERVER)
    transport = StdioTransport(_stdio_config(script))
    await transport.start()
    stdout_task = transport._stdout_task
    assert stdout_task is not None

    with pytest.raises(MCPConnectionError):
        await transport.send_request("initialize")

    await asyncio.wait_for(stdout_task, timeout=2)
    assert stdout_task.exception() is None
    await transport.close()


async def test_stdio_pending_requests_are_cleared(tmp_path):
    script = _write_script(tmp_path, "mock_mcp.py", MOCK_SERVER)
    config = _stdio_config(script)
    transport = StdioTransport(config)
    client = MCPClient(config, transport=transport)

    await client.connect()
    await client.list_tools()
    await client.call_tool("ping", {"message": "hello"})

    assert transport._pending == {}
    await client.close()


async def test_stdio_timeout(tmp_path):
    script = _write_script(tmp_path, "mock_mcp.py", MOCK_SERVER)
    client = MCPClient(_stdio_config(script, timeout=0.2))
    await client.connect()

    with pytest.raises(MCPTimeoutError):
        await client.call_tool("slow", {})

    await client.close()


# ---------------------------------------------------------------------------
# Streamable HTTP
# ---------------------------------------------------------------------------


class _HttpState:
    def __init__(self, *, sse: bool = False, timeout: bool = False) -> None:
        self.sse = sse
        self.timeout = timeout
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method == "DELETE":
            return httpx.Response(204)
        if self.timeout:
            raise httpx.ReadTimeout("timeout", request=request)

        payload = json.loads(request.content.decode() or "{}")
        method = payload.get("method")
        request_id = payload.get("id")

        if method == "initialize":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "serverInfo": {
                            "name": "http-mock",
                            "version": "1.0",
                        },
                        "instructions": "HTTP instructions",
                    },
                },
                headers={"Mcp-Session-Id": "session-1"},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            body = {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": None,
                "result": {
                    "tools": [
                        {
                            "name": "http_ping",
                            "description": "HTTP ping",
                            "inputSchema": {
                                "type": "object",
                                "properties": {},
                            },
                            "annotations": {"readOnlyHint": True},
                        }
                    ]
                },
            }
            if self.sse:
                data = json.dumps(body)
                return httpx.Response(
                    200,
                    text=f"event: message\ndata: {data}\n\n",
                    headers={
                        "content-type": "text/event-stream",
                        "Mcp-Session-Id": "session-1",
                    },
                )
            return httpx.Response(200, json=body)
        if method == "tools/call":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": "http-pong"}
                        ]
                    },
                },
            )
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": request_id, "result": {}},
        )


def _http_config(headers=None, timeout: float = 5.0):
    return MCPServerConfig(
        name="http",
        url="https://mcp.example/rpc",
        headers=headers or {},
        timeout=timeout,
    )


async def test_http_json_session_headers_and_delete(monkeypatch):
    monkeypatch.setenv("MCP_TOKEN", "secret")
    state = _HttpState()
    config = _http_config({"Authorization": "Bearer ${MCP_TOKEN}"})
    client = MCPClient(
        config,
        transport=StreamableHttpTransport(
            config,
            http_transport=httpx.MockTransport(state),
        ),
    )

    info = await client.connect()
    tools = await client.list_tools()
    result = await client.call_tool("http_ping", {})
    await client.close()

    assert info.instructions == "HTTP instructions"
    assert tools[0].read_only_hint is True
    assert result.text == "http-pong"

    init_request = state.requests[0]
    assert init_request.headers["authorization"] == "Bearer secret"
    tools_request = next(
        request
        for request in state.requests
        if json.loads(request.content.decode())["method"] == "tools/list"
    )
    assert tools_request.headers["mcp-session-id"] == "session-1"
    delete_request = state.requests[-1]
    assert delete_request.method == "DELETE"
    assert delete_request.headers["mcp-session-id"] == "session-1"


async def test_http_sse_response(monkeypatch):
    monkeypatch.setenv("MCP_TOKEN", "secret")
    state = _HttpState(sse=True)
    config = _http_config()
    client = MCPClient(
        config,
        transport=StreamableHttpTransport(
            config,
            http_transport=httpx.MockTransport(state),
        ),
    )

    await client.connect()
    tools = await client.list_tools()
    result = await client.call_tool("http_ping", {})
    await client.close()

    assert tools[0].name == "http_ping"
    assert result.text == "http-pong"


async def test_http_timeout_maps_to_mcp_timeout(tmp_path):
    state = _HttpState(timeout=True)
    config = _http_config(timeout=0.1)
    transport = StreamableHttpTransport(
        config,
        http_transport=httpx.MockTransport(state),
    )
    await transport.start()

    with pytest.raises(MCPTimeoutError):
        await transport.send_request("initialize")

    await transport.close()


async def test_http_missing_env_template_raises(tmp_path):
    config = _http_config({"Authorization": "Bearer ${MISSING_HTTP_TOKEN}"})
    transport = StreamableHttpTransport(
        config,
        http_transport=httpx.MockTransport(_HttpState()),
    )
    with pytest.raises(MCPConfigError):
        await transport.start()


# ---------------------------------------------------------------------------
# 适配器
# ---------------------------------------------------------------------------


class _FakeMcpClient:
    def __init__(self, text: str = "ok", is_error: bool = False) -> None:
        self.text = text
        self.is_error = is_error
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.instructions = "fake instructions"

    async def call_tool(self, name: str, arguments: dict[str, Any]):
        self.calls.append((name, arguments))
        return MCPCallResult(text=self.text, is_error=self.is_error)


def test_make_mcp_tool_name_sanitizes_and_hashes():
    assert (
        make_mcp_tool_name("my server!", "do/thing")
        == "mcp__my_server__do_thing"
    )

    long_name = make_mcp_tool_name("s" * 50, "t" * 50)
    assert len(long_name) == 64
    assert long_name.startswith("mcp__")
    assert long_name[-7] == "_"
    another = make_mcp_tool_name("s" * 50, "u" * 50)
    assert another != long_name


async def test_adapter_preserves_schema_and_required(tmp_path):
    schema = {
        "type": "object",
        "properties": {
            "filter": {
                "type": "object",
                "properties": {
                    "tags": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["a", "b"],
                        },
                    }
                },
                "required": ["tags"],
            }
        },
        "required": ["filter"],
    }
    client = _FakeMcpClient()
    adapter = MCPToolAdapter(
        client,
        "demo",
        MCPToolDef(
            name="search",
            description="Search",
            input_schema=schema,
            read_only_hint=True,
        ),
        work_dir=tmp_path,
    )

    assert adapter.name == "mcp__demo__search"
    assert adapter.category == "read"
    copied = adapter.get_input_schema()
    assert copied == schema
    copied["properties"]["filter"]["properties"]["tags"]["items"][
        "enum"
    ].append("c")
    assert adapter.get_input_schema()["properties"]["filter"][
        "properties"
    ]["tags"]["items"]["enum"] == ["a", "b"]

    params = adapter.params_model.model_validate(
        {"filter": {"tags": ["a"]}}
    )
    result = await adapter.execute(params)
    assert result.output == "ok"
    assert client.calls == [
        ("search", {"filter": {"tags": ["a"]}})
    ]

    missing = adapter.params_model.model_validate({})
    missing_result = await adapter.execute(missing)
    assert missing_result.is_error is True
    assert "filter" in missing_result.output


def test_adapter_category_defaults_to_command(tmp_path):
    adapter = MCPToolAdapter(
        _FakeMcpClient(),
        "demo",
        MCPToolDef(
            name="write",
            description="Write",
            input_schema={"type": "object", "properties": {}},
        ),
        work_dir=tmp_path,
    )
    assert adapter.category == "command"
    assert adapter.should_defer is True
    assert adapter.is_concurrency_safe is False


# ---------------------------------------------------------------------------
# 管理器
# ---------------------------------------------------------------------------


class _ManagerClient:
    def __init__(
        self,
        config: MCPServerConfig,
        tools: list[MCPToolDef],
        *,
        fail: bool = False,
    ) -> None:
        self.config = config
        self.tools = tools
        self.fail = fail
        self.closed = False
        self._instructions = f"{config.name} instructions"

    async def connect(self) -> MCPServerInfo:
        if self.fail:
            raise MCPConnectionError("connect boom")
        return MCPServerInfo(
            name=self.config.name,
            transport=self.config.transport,
            instructions=self._instructions,
        )

    async def list_tools(self) -> list[MCPToolDef]:
        return list(self.tools)

    async def call_tool(self, name, arguments):
        return MCPCallResult(text="ok")

    async def close(self) -> None:
        self.closed = True

    @property
    def instructions(self) -> str:
        return self._instructions


def _manager_config(name: str, *, fail: bool = False):
    return MCPServerConfig(
        name=name,
        command="python",
        timeout=5,
        env={"SECRET": "top-secret"},
    )


async def test_manager_isolates_failures_and_reloads():
    tools = [
        MCPToolDef(
            name="ping",
            description="Ping",
            input_schema={"type": "object", "properties": {}},
            read_only_hint=True,
        )
    ]

    def factory(config: MCPServerConfig):
        return _ManagerClient(
            config,
            tools if config.name == "good" else [],
            fail=(config.name == "bad"),
        )

    manager = MCPManager(
        [_manager_config("good"), _manager_config("bad")],
        client_factory=factory,
    )
    registry = ToolRegistry()
    result = await manager.connect_all()

    assert isinstance(result, ConnectResult)
    assert [status.status for status in result.servers] == [
        "connected",
        "error",
    ]
    assert result.errors and "bad" in result.errors[0]
    assert manager.get_server_instructions() == [
        ("good", "good instructions")
    ]
    serialized = repr(manager.list_server_statuses())
    assert "top-secret" not in serialized

    await manager.register_all_tools(registry)
    assert registry.get("mcp__good__ping") is not None
    registry.mark_discovered("mcp__good__ping")

    new_tools = [
        MCPToolDef(
            name="pong",
            description="Pong",
            input_schema={"type": "object", "properties": {}},
        )
    ]

    def new_factory(config: MCPServerConfig):
        return _ManagerClient(config, new_tools)

    manager._client_factory = new_factory
    reloaded = await manager.reload(registry, [_manager_config("good")])

    assert reloaded.errors == []
    assert registry.get("mcp__good__ping") is None
    assert registry.get("mcp__good__pong") is not None
    assert registry.is_discovered("mcp__good__ping") is False
    await manager.shutdown()


# ---------------------------------------------------------------------------
# 百级工具 Token 降耗
# ---------------------------------------------------------------------------


def _bulk_tool_def(index: int) -> MCPToolDef:
    schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query for records and documents",
            },
            "filters": {
                "type": "object",
                "properties": {
                    "tags": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["alpha", "beta", "gamma"],
                        },
                    },
                    "created_after": {
                        "type": "string",
                        "description": "ISO timestamp lower bound",
                    },
                },
            },
        },
        "required": ["query"],
    }
    return MCPToolDef(
        name=f"bulk_tool_{index}",
        description=(
            f"Bulk external tool {index} for searching and filtering "
            "large collections of records with nested parameters."
        ),
        input_schema=schema,
        read_only_hint=True,
    )


def test_hundred_tools_token_reduction_at_least_85_percent(tmp_path):
    client = _FakeMcpClient()
    adapters = [
        MCPToolAdapter(
            client,
            "bulk",
            _bulk_tool_def(index),
            work_dir=tmp_path,
        )
        for index in range(100)
    ]

    full_registry = create_default_registry(tmp_path)
    for adapter in adapters:
        adapter.should_defer = False
        full_registry.register(adapter)

    deferred_registry = create_default_registry(tmp_path)
    deferred_adapters = [
        MCPToolAdapter(
            client,
            "bulk",
            _bulk_tool_def(index),
            work_dir=tmp_path,
        )
        for index in range(100)
    ]
    for adapter in deferred_adapters:
        deferred_registry.register(adapter)
    deferred_registry.register(
        ToolSearchTool(deferred_registry, work_dir=tmp_path)
    )

    def tokens(payload) -> int:
        return len(json.dumps(payload, ensure_ascii=False)) // 4

    full_tokens = tokens(full_registry.get_schemas("openai"))
    deferred_names = deferred_registry.get_deferred_tool_names()
    initial_tokens = tokens(deferred_registry.get_schemas("openai"))
    names_tokens = tokens(", ".join(deferred_names))

    for name in deferred_names[:2]:
        deferred_registry.mark_discovered(name)
    loaded_tools = [
        deferred_registry.get(name) for name in deferred_names[:2]
    ]
    loaded_only_tokens = tokens(
        [
            deferred_registry.format_schema(tool, "openai")
            for tool in loaded_tools
            if tool is not None
        ]
    )

    deferred_tokens = (
        initial_tokens + names_tokens + loaded_only_tokens
    )
    reduction = 1 - (deferred_tokens / full_tokens)
    assert reduction >= 0.85, (
        f"full={full_tokens}, deferred={deferred_tokens}, "
        f"reduction={reduction:.2%}"
    )

"""MCP stdio 与 Streamable HTTP 双传输实现。"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
from abc import ABC, abstractmethod
from collections import deque
from typing import Any

import httpx

from assistant.core.mcp.config import (
    MCPServerConfig,
    resolve_env_mapping,
)
from assistant.core.mcp.protocol import (
    JsonRpcError,
    MCPConnectionError,
    MCPTimeoutError,
    build_notification,
    build_request,
)


class MCPTransport(ABC):
    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def send_request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any: ...

    @abstractmethod
    async def send_notification(
        self,
        method: str,
        params: dict[str, Any] | None = None,
    ) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    @property
    @abstractmethod
    def is_alive(self) -> bool: ...


class StdioTransport(MCPTransport):
    """换行分隔 JSON-RPC 2.0 子进程传输。"""

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        stderr_tail_lines: int = 20,
    ) -> None:
        super().__init__(config)
        self._process: asyncio.subprocess.Process | None = None
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_id = 0
        self._stderr_lines: deque[str] = deque(maxlen=stderr_tail_lines)
        self._closed = False

    @property
    def is_alive(self) -> bool:
        return (
            self._process is not None
            and self._process.returncode is None
            and not self._closed
        )

    @property
    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_lines)

    async def start(self) -> None:
        if self._process is not None:
            return
        assert self.config.command is not None
        resolved = shutil.which(self.config.command) or self.config.command
        env = dict(os.environ)
        env.update(resolve_env_mapping(self.config.env))

        try:
            self._process = await asyncio.create_subprocess_exec(
                resolved,
                *self.config.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=self.config.cwd,
                limit=16 * 1024 * 1024,
            )
        except (OSError, ValueError) as exc:
            raise MCPConnectionError(
                f"无法启动 MCP Server '{self.config.name}': {exc}"
            ) from exc

        self._closed = False
        self._stdout_task = asyncio.create_task(self._stdout_loop())
        self._stderr_task = asyncio.create_task(self._stderr_loop())

    async def _stdout_loop(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        try:
            while True:
                line = await process.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                request_id = payload.get("id")
                if request_id is None:
                    # 服务端通知，忽略。
                    continue
                future = self._pending.pop(request_id, None)
                if future is None or future.done():
                    continue
                error = payload.get("error")
                if error is not None:
                    future.set_exception(
                        JsonRpcError(
                            int(error.get("code", -1)),
                            str(error.get("message", "unknown error")),
                            error.get("data"),
                        )
                    )
                else:
                    future.set_result(payload.get("result"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - EOF 时统一转为连接错误
            if not self._closed:
                self._fail_pending(f"读取 MCP stdout 失败: {exc}")
        finally:
            if not self._closed:
                # 给 stderr 读循环一点时间收集诊断信息。
                await asyncio.sleep(0.05)
                self._fail_pending("MCP Server 连接已关闭")

    async def _stderr_loop(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        while True:
            line = await process.stderr.readline()
            if not line:
                return
            text = line.decode("utf-8", errors="replace").rstrip()
            if text:
                self._stderr_lines.append(text)

    def _fail_pending(self, message: str) -> None:
        if self._pending:
            return_code = (
                self._process.returncode
                if self._process is not None
                else None
            )
            detail = message
            if return_code is not None:
                detail += f" (exit code {return_code})"
            tail = self.stderr_tail
            if tail:
                detail += f"\nstderr:\n{tail}"
            for future in self._pending.values():
                if not future.done():
                    if self._closed:
                        future.cancel()
                    else:
                        future.set_exception(
                            MCPConnectionError(detail)
                        )
            self._pending.clear()

    async def _write(self, payload: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise MCPConnectionError("MCP stdio 传输尚未启动")
        data = (
            json.dumps(payload, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        try:
            process.stdin.write(data)
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            raise MCPConnectionError(
                f"MCP Server 写入失败: {exc}"
            ) from exc

    async def send_request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        if not self.is_alive:
            raise MCPConnectionError(
                f"MCP Server '{self.config.name}' 未连接"
            )
        self._next_id += 1
        request_id = self._next_id
        future: asyncio.Future[Any] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[request_id] = future
        try:
            try:
                await self._write(
                    build_request(request_id, method, params)
                )
            except Exception:
                future.cancel()
                raise

            effective_timeout = (
                timeout if timeout is not None else self.config.timeout
            )
            try:
                return await asyncio.wait_for(
                    future,
                    timeout=effective_timeout,
                )
            except asyncio.TimeoutError as exc:
                if not future.done():
                    future.cancel()
                raise MCPTimeoutError(
                    f"MCP 请求超时 ({effective_timeout}s): {method}"
                ) from exc
            except asyncio.CancelledError:
                if not future.done():
                    future.cancel()
                raise
        finally:
            self._pending.pop(request_id, None)

    async def send_notification(
        self,
        method: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        if not self.is_alive:
            raise MCPConnectionError(
                f"MCP Server '{self.config.name}' 未连接"
            )
        await self._write(build_notification(method, params))

    async def close(self) -> None:
        self._closed = True
        tasks = [
            task
            for task in (self._stdout_task, self._stderr_task)
            if task is not None
        ]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(
                asyncio.CancelledError,
                Exception,
            ):
                await task
        self._stdout_task = None
        self._stderr_task = None

        process = self._process
        if process is not None:
            if process.stdin is not None:
                with contextlib.suppress(Exception):
                    process.stdin.close()
                with contextlib.suppress(Exception):
                    await process.stdin.wait_closed()
            if process.returncode is None:
                try:
                    await asyncio.wait_for(process.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    with contextlib.suppress(Exception):
                        process.kill()
                    with contextlib.suppress(Exception):
                        await process.wait()
            self._process = None

        for future in self._pending.values():
            if not future.done():
                future.cancel()
        self._pending.clear()


class StreamableHttpTransport(MCPTransport):
    """MCP Streamable HTTP 传输（JSON + SSE + Session Id）。"""

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(config)
        self._http_transport = http_transport
        self._client: httpx.AsyncClient | None = None
        self._session_id: str | None = None
        self._next_id = 0
        self._closed = False

    @property
    def is_alive(self) -> bool:
        return (
            self._client is not None
            and not self._client.is_closed
            and not self._closed
        )

    async def start(self) -> None:
        if self._client is not None:
            return
        headers = resolve_env_mapping(self.config.headers)
        self._client = httpx.AsyncClient(
            headers=headers,
            timeout=self.config.timeout,
            follow_redirects=True,
            transport=self._http_transport,
        )
        self._closed = False

    def _request_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    async def _post(
        self,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> httpx.Response:
        client = self._client
        if client is None or self.config.url is None:
            raise MCPConnectionError("MCP HTTP 传输尚未启动")
        request_kwargs: dict[str, Any] = {
            "json": payload,
            "headers": self._request_headers(),
        }
        if timeout is not None:
            request_kwargs["timeout"] = timeout
        try:
            response = await client.post(
                self.config.url,
                **request_kwargs,
            )
        except httpx.TimeoutException as exc:
            raise MCPTimeoutError(
                f"MCP HTTP 请求超时: {self.config.url}"
            ) from exc
        except httpx.HTTPError as exc:
            raise MCPConnectionError(
                f"MCP HTTP 请求失败: {exc}"
            ) from exc

        session_id = response.headers.get("Mcp-Session-Id")
        if session_id:
            self._session_id = session_id
        if response.status_code >= 400:
            raise MCPConnectionError(
                f"MCP HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )
        return response

    @staticmethod
    def _jsonrpc_result(
        payload: Any,
        request_id: int,
    ) -> Any:
        data = payload
        if isinstance(data, list):
            data = next(
                (
                    item
                    for item in data
                    if isinstance(item, dict)
                    and item.get("id") == request_id
                ),
                None,
            )
        if not isinstance(data, dict):
            raise MCPConnectionError("MCP 返回了非法 JSON-RPC 响应")
        error = data.get("error")
        if error is not None:
            raise JsonRpcError(
                int(error.get("code", -1)),
                str(error.get("message", "unknown error")),
                error.get("data"),
            )
        return data.get("result")

    @staticmethod
    def _parse_sse_result(text: str, request_id: int) -> Any:
        events: list[str] = []
        data_lines: list[str] = []
        for raw_line in text.splitlines():
            line = raw_line.rstrip("\r")
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
            elif not line.strip():
                if data_lines:
                    events.append("\n".join(data_lines))
                    data_lines = []
        if data_lines:
            events.append("\n".join(data_lines))

        for event in events:
            try:
                payload = json.loads(event)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            if payload.get("id") != request_id:
                continue
            error = payload.get("error")
            if error is not None:
                raise JsonRpcError(
                    int(error.get("code", -1)),
                    str(error.get("message", "unknown error")),
                    error.get("data"),
                )
            return payload.get("result")
        raise MCPConnectionError(
            f"MCP SSE 响应中未找到 request id {request_id}"
        )

    async def send_request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        self._next_id += 1
        request_id = self._next_id
        response = await self._post(
            build_request(request_id, method, params),
            timeout=timeout,
        )
        content_type = response.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            return self._parse_sse_result(response.text, request_id)
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise MCPConnectionError(
                f"MCP 返回非 JSON 响应: {response.text[:200]}"
            ) from exc
        return self._jsonrpc_result(payload, request_id)

    async def send_notification(
        self,
        method: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        response = await self._post(build_notification(method, params))
        if response.status_code not in (200, 202, 204):
            raise MCPConnectionError(
                f"MCP 通知失败: HTTP {response.status_code}"
            )

    async def close(self) -> None:
        self._closed = True
        client = self._client
        self._client = None
        if client is None:
            return
        if self._session_id and self.config.url:
            with contextlib.suppress(Exception):
                await client.delete(
                    self.config.url,
                    headers=self._request_headers(),
                )
        with contextlib.suppress(Exception):
            await client.aclose()

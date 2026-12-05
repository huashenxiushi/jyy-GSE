"""FastAPI + WebSocket 后端：流式对话与单步工具调用。"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from assistant.core.client import LLMClient, create_client
from assistant.core.config import AppConfig, ConfigError, ProviderConfig, load_config
from assistant.core.conversation import (
    ConversationManager,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from assistant.core.events import (
    StreamEnd,
    TextDelta,
    ThinkingComplete,
    ThinkingDelta,
    ToolCallComplete,
    ToolCallStart,
)
from assistant.core.tools.base import ToolResult
from assistant.core.tools.registry import ToolRegistry, create_default_registry

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
INDEX_FILE = WEB_DIR / "index.html"


class ProviderSwitchRequest(BaseModel):
    name: str


def _is_generating(app: FastAPI) -> bool:
    task = app.state.active_task
    return task is not None and not task.done()


def create_app(
    config: AppConfig | None = None,
    client_factory: Callable[[ProviderConfig], LLMClient] = create_client,
    tool_registry: ToolRegistry | None = None,
) -> FastAPI:
    """应用工厂：所有依赖可注入，便于无 Key 单元测试。"""
    if config is None:
        config = load_config()

    current_provider = config.get_provider()
    client = client_factory(current_provider)
    conversation = ConversationManager()
    registry = tool_registry if tool_registry is not None else create_default_registry()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        active = app.state.active_task
        if active is not None and not active.done():
            active.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await active
        await app.state.client.aclose()

    app = FastAPI(title="会成长的个人助手", lifespan=lifespan)
    app.state.config = config
    app.state.current_provider = current_provider
    app.state.client = client
    app.state.conversation = conversation
    app.state.active_task = None
    app.state.client_factory = client_factory
    app.state.tool_registry = registry

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(INDEX_FILE.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/providers")
    async def providers() -> dict:
        return {
            "current": app.state.current_provider.name,
            "providers": app.state.config.public_providers(),
        }

    @app.get("/api/tools")
    async def tools() -> dict:
        return {
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "category": tool.category,
                    "is_read_only": tool.is_read_only,
                }
                for tool in app.state.tool_registry.list_tools()
            ]
        }

    @app.post("/api/provider")
    async def switch_provider(payload: ProviderSwitchRequest) -> dict[str, str]:
        if _is_generating(app):
            raise HTTPException(status_code=409, detail="正在生成回复，请等待或点击停止")
        try:
            provider = app.state.config.get_provider(payload.name)
        except ConfigError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        await app.state.client.aclose()
        app.state.client = app.state.client_factory(provider)
        app.state.current_provider = provider
        return {"current": provider.name}

    @app.post("/api/clear")
    async def clear() -> dict[str, str]:
        if _is_generating(app):
            raise HTTPException(status_code=409, detail="正在生成回复，请等待或点击停止")
        app.state.conversation.clear()
        return {"status": "cleared"}

    @app.get("/api/history")
    async def history() -> dict:
        return {"messages": app.state.conversation.to_public_history()}

    async def _stream_reply(websocket: WebSocket, content: str) -> None:
        conversation_manager: ConversationManager = app.state.conversation
        llm_client: LLMClient = app.state.client
        registry: ToolRegistry = app.state.tool_registry
        protocol = app.state.current_provider.protocol

        checkpoint = conversation_manager.message_count
        conversation_manager.add_user_message(content)

        def new_state() -> dict[str, Any]:
            return {
                "text": "",
                "thinking": "",
                "thinking_blocks": [],
                "tool_calls": [],
                "input_tokens": 0,
                "output_tokens": 0,
            }

        first_state = new_state()
        second_state = new_state()
        phase = "first"
        tool_assistant_saved = False
        assistant_saved = False

        async def run_stream(
            state: dict[str, Any],
            tools_arg: list[dict] | None,
            send_tool_events: bool,
        ) -> None:
            async for event in llm_client.stream_chat(
                conversation_manager.to_api_messages(protocol), tools=tools_arg
            ):
                if isinstance(event, ThinkingDelta):
                    state["thinking"] += event.text
                    await websocket.send_json({"type": "thinking_delta", "text": event.text})
                elif isinstance(event, ThinkingComplete):
                    if not state["thinking"]:
                        state["thinking"] = event.thinking
                    state["thinking_blocks"].append(
                        ThinkingBlock(thinking=event.thinking, signature=event.signature)
                    )
                elif isinstance(event, TextDelta):
                    state["text"] += event.text
                    await websocket.send_json({"type": "text_delta", "text": event.text})
                elif isinstance(event, ToolCallStart):
                    if send_tool_events:
                        await websocket.send_json(
                            {
                                "type": "tool_call_start",
                                "tool_id": event.tool_id,
                                "tool_name": event.tool_name,
                            }
                        )
                elif isinstance(event, ToolCallComplete):
                    if send_tool_events:
                        state["tool_calls"].append(event)
                elif isinstance(event, StreamEnd):
                    state["input_tokens"] += event.input_tokens
                    state["output_tokens"] += event.output_tokens

        try:
            await run_stream(first_state, registry.get_schemas(protocol), True)
            tool_calls: list[ToolCallComplete] = first_state["tool_calls"]

            if not tool_calls:
                if first_state["text"]:
                    conversation_manager.add_assistant_message(
                        first_state["text"],
                        first_state["thinking"] or None,
                        thinking_blocks=first_state["thinking_blocks"],
                    )
                    assistant_saved = True
                else:
                    conversation_manager.rollback_to(checkpoint)
                await websocket.send_json(
                    {
                        "type": "done",
                        "usage": {
                            "input_tokens": first_state["input_tokens"],
                            "output_tokens": first_state["output_tokens"],
                        },
                        "cancelled": False,
                    }
                )
                return

            tool_uses = [
                ToolUseBlock(
                    tool_use_id=call.tool_id,
                    tool_name=call.tool_name,
                    arguments=call.arguments,
                )
                for call in tool_calls
            ]
            conversation_manager.add_assistant_message(
                first_state["text"],
                first_state["thinking"] or None,
                tool_uses=tool_uses,
                thinking_blocks=first_state["thinking_blocks"],
            )
            tool_assistant_saved = True
            phase = "tools"

            result_blocks: list[ToolResultBlock] = []
            for call in tool_calls:
                await websocket.send_json(
                    {
                        "type": "tool_use",
                        "tool_id": call.tool_id,
                        "tool_name": call.tool_name,
                        "arguments": call.arguments,
                    }
                )
                if call.parse_error:
                    result = ToolResult(
                        output=f"Error: invalid tool arguments JSON: {call.parse_error}",
                        is_error=True,
                    )
                else:
                    result = await registry.execute_tool(call.tool_name, call.arguments)
                result_blocks.append(
                    ToolResultBlock(
                        tool_use_id=call.tool_id,
                        tool_name=call.tool_name,
                        content=result.output,
                        is_error=result.is_error,
                    )
                )
                await websocket.send_json(
                    {
                        "type": "tool_result",
                        "tool_id": call.tool_id,
                        "tool_name": call.tool_name,
                        "output": result.output,
                        "is_error": result.is_error,
                    }
                )

            conversation_manager.add_tool_results_message(result_blocks)
            phase = "second"

            await run_stream(second_state, None, send_tool_events=False)

            final_text = second_state["text"] or "(工具已执行完成)"
            conversation_manager.add_assistant_message(
                final_text,
                second_state["thinking"] or None,
                thinking_blocks=second_state["thinking_blocks"],
            )
            assistant_saved = True

            await websocket.send_json(
                {
                    "type": "done",
                    "usage": {
                        "input_tokens": first_state["input_tokens"]
                        + second_state["input_tokens"],
                        "output_tokens": first_state["output_tokens"]
                        + second_state["output_tokens"],
                    },
                    "cancelled": False,
                }
            )
        except asyncio.CancelledError:
            if assistant_saved:
                pass
            elif phase == "second" and second_state["text"]:
                conversation_manager.add_assistant_message(
                    second_state["text"],
                    second_state["thinking"] or None,
                    thinking_blocks=second_state["thinking_blocks"],
                )
            elif phase == "first" and first_state["text"] and not tool_assistant_saved:
                conversation_manager.add_assistant_message(
                    first_state["text"],
                    first_state["thinking"] or None,
                    thinking_blocks=first_state["thinking_blocks"],
                )
            else:
                conversation_manager.rollback_to(checkpoint)
            with contextlib.suppress(Exception):
                await websocket.send_json(
                    {
                        "type": "done",
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                        "cancelled": True,
                    }
                )
            raise
        except Exception as exc:  # noqa: BLE001 - 单轮失败不能拖垮服务
            if assistant_saved:
                pass
            elif phase == "second" and second_state["text"]:
                conversation_manager.add_assistant_message(
                    second_state["text"],
                    second_state["thinking"] or None,
                    thinking_blocks=second_state["thinking_blocks"],
                )
            elif phase == "first" and first_state["text"] and not tool_assistant_saved:
                conversation_manager.add_assistant_message(
                    first_state["text"],
                    first_state["thinking"] or None,
                    thinking_blocks=first_state["thinking_blocks"],
                )
            else:
                conversation_manager.rollback_to(checkpoint)
            with contextlib.suppress(Exception):
                await websocket.send_json({"type": "error", "message": str(exc)})
        finally:
            app.state.active_task = None

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "message": "无效的 JSON 消息"})
                    continue
                if not isinstance(data, dict):
                    await websocket.send_json({"type": "error", "message": "消息格式不正确"})
                    continue

                message_type = data.get("type")
                if message_type == "ping":
                    await websocket.send_json({"type": "pong"})
                elif message_type == "cancel":
                    if _is_generating(app):
                        app.state.active_task.cancel()
                elif message_type == "chat":
                    content = data.get("content")
                    if not isinstance(content, str) or not content.strip():
                        await websocket.send_json({"type": "error", "message": "消息不能为空"})
                        continue
                    if _is_generating(app):
                        await websocket.send_json(
                            {"type": "error", "message": "正在生成回复，请等待或点击停止"}
                        )
                        continue
                    app.state.active_task = asyncio.create_task(_stream_reply(websocket, content))
                else:
                    await websocket.send_json(
                        {"type": "error", "message": f"未知消息类型: {message_type}"}
                    )
        except WebSocketDisconnect:
            if _is_generating(app):
                app.state.active_task.cancel()

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="启动会成长的个人助手 Web 服务")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    parser.add_argument("--config", default=None, help="配置文件路径（默认 config.yaml）")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        raise SystemExit(f"配置加载失败: {exc}") from exc

    app = create_app(config)
    print(f"Local: http://localhost:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

"""FastAPI + WebSocket 后端：多供应商流式纯对话。"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from assistant.core.client import LLMClient, create_client
from assistant.core.config import AppConfig, ConfigError, ProviderConfig, load_config
from assistant.core.conversation import ConversationManager
from assistant.core.events import StreamEnd, TextDelta, ThinkingDelta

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
) -> FastAPI:
    """应用工厂：所有依赖可注入，便于无 Key 单元测试。"""
    if config is None:
        config = load_config()

    current_provider = config.get_provider()
    client = client_factory(current_provider)
    conversation = ConversationManager()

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

        conversation_manager.add_user_message(content)
        thinking_buf = ""
        text_buf = ""
        input_tokens = 0
        output_tokens = 0

        try:
            async for event in llm_client.stream_chat(conversation_manager.to_api_messages()):
                if isinstance(event, ThinkingDelta):
                    thinking_buf += event.text
                    await websocket.send_json({"type": "thinking_delta", "text": event.text})
                elif isinstance(event, TextDelta):
                    text_buf += event.text
                    await websocket.send_json({"type": "text_delta", "text": event.text})
                elif isinstance(event, StreamEnd):
                    input_tokens = event.input_tokens
                    output_tokens = event.output_tokens

            if text_buf:
                conversation_manager.add_assistant_message(text_buf, thinking_buf or None)
            else:
                conversation_manager.pop_last_if_user()

            await websocket.send_json(
                {
                    "type": "done",
                    "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
                    "cancelled": False,
                }
            )
        except asyncio.CancelledError:
            if text_buf:
                conversation_manager.add_assistant_message(text_buf, thinking_buf or None)
            else:
                conversation_manager.pop_last_if_user()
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
            if text_buf:
                conversation_manager.add_assistant_message(text_buf, thinking_buf or None)
            else:
                conversation_manager.pop_last_if_user()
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

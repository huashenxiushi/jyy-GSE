# Step 1 Spec：多模型流式纯对话与移动端 Web 底座

> 对应蓝图：Milestone 1 / Step 1（参考 `docs/references/mewcode-prompts.md` ch02，改造为原生异步 Web-first 架构）
> 内部包名：`assistant`
> 前置文档：`AGENTS.md`、`docs/specs/00-overview.md`

---

## 1. 本步目标与严格边界

### In Scope（本步必须实现）
1. 基于 `uv` 的 Python 项目骨架（`pyproject.toml`、`.gitignore`、`config.example.yaml`）。
2. YAML 多供应商配置管理（6 字段 + `${ENV_VAR}` 环境变量展开 + 严格校验 + 脱敏导出）。
3. 统一的异步 LLM Provider 抽象层（支持 `openai` 兼容协议与 `anthropic` 协议，支持 SSE 流式输出与思考流 `ThinkingDelta`，重点兼容 DeepSeek `reasoning_content` 与 Claude `extended thinking`）。
4. 内存多轮对话管理器（支持多轮上下文、清空、异常/空回复不破坏交替顺序）。
5. FastAPI + WebSocket 异步后端（依赖注入，方便无 Key 单测）+ 零构建移动端优先单页 HTML 前端。
6. 完整的 `pytest` 单元测试，无需真实 API Key 即可全部通过。

### Out of Scope（本步严禁提前实现）
- ❌ 任何 Tool / ToolRegistry / Tool Calling（留给 Step 2）
- ❌ 文件读写、命令行执行、代码编辑（留给 Step 2）
- ❌ Agent Loop、ReAct 循环、Plan Mode（留给 Step 3）
- ❌ SQLite / JSONL 会话落盘、权限系统、记忆、MCP、Skill、smail/ehall（留给后续步骤）

---

## 2. 本步允许新建的文件清单

严格限制在以下文件内，禁止创建无关文件或后续阶段的占位目录：

```text
.
├── pyproject.toml
├── .gitignore
├── config.example.yaml
├── assistant/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── events.py
│   │   ├── client.py
│   │   └── conversation.py
│   ├── server/
│   │   ├── __init__.py
│   │   └── app.py
│   └── web/
│       └── index.html
└── tests/
    ├── test_config.py
    ├── test_conversation.py
    ├── test_client.py
    └── test_server.py
```

---

## 3. 项目配置规范

### 3.1 `pyproject.toml`
- `name = "assistant"`，`version = "0.1.0"`，`requires-python = ">=3.11"`
- 构建后端使用 `hatchling`，配置 `[tool.hatch.build.targets.wheel]` 下 `packages = ["assistant"]`，确保 `uv run pytest` 可直接 `import assistant`
- 核心依赖（`dependencies`）：
  - `fastapi>=0.115.0`
  - `uvicorn[standard]>=0.32.0`
  - `openai>=1.60.0`
  - `anthropic>=0.47.0`
  - `pyyaml>=6.0`
  - `pydantic>=2.0`
- 开发依赖（`[dependency-groups] dev`）：
  - `pytest>=8.0`
  - `pytest-asyncio>=0.24.0`
  - `httpx>=0.27.0`
- Pytest 配置：
  ```toml
  [tool.pytest.ini_options]
  asyncio_mode = "auto"
  testpaths = ["tests"]
  ```

### 3.2 `.gitignore`
必须至少忽略：
- `.venv/`、`__pycache__/`、`*.pyc`、`.pytest_cache/`、`*.egg-info/`、`dist/`、`build/`
- `config.yaml`、`.env`、`.env.*`（严禁提交密钥）
- `*.log`、`.DS_Store`

### 3.3 `config.example.yaml`
提供开箱即用的脱敏模板（含 DeepSeek 普通对话、DeepSeek 思考模型、Anthropic Claude 三个示例）：

```yaml
default_provider: deepseek-chat

providers:
  - name: deepseek-chat
    protocol: openai
    model: deepseek-chat
    base_url: https://api.deepseek.com/v1
    api_key: ${DEEPSEEK_API_KEY}
    thinking: false

  - name: deepseek-reasoner
    protocol: openai
    model: deepseek-reasoner
    base_url: https://api.deepseek.com/v1
    api_key: ${DEEPSEEK_API_KEY}
    thinking: true

  - name: claude-sonnet
    protocol: anthropic
    model: claude-sonnet-4-20250514
    base_url: https://api.anthropic.com
    api_key: ${ANTHROPIC_API_KEY}
    thinking: true
```

---

## 4. 模块详细设计与接口契约

### 4.1 `assistant/core/config.py`

1. **自定义异常**：`class ConfigError(Exception): pass`
2. **数据模型（Pydantic v2 `BaseModel`）**：
   - `ProviderConfig`（严格包含 6 个核心配置字段）：
     - `name: str`（非空去首尾空格）
     - `protocol: Literal["openai", "anthropic"]`
     - `model: str`（非空）
     - `base_url: str`（非空）
     - `api_key: str`（非空）
     - `thinking: bool = False`
   - `AppConfig`：
     - `providers: list[ProviderConfig]`（至少 1 项；`name` 不可重复，否则报 `ConfigError`）
     - `default_provider: str | None = None`（若提供则必须存在于 `providers` 中，否则报 `ConfigError`）
     - `get_provider(self, name: str | None = None) -> ProviderConfig`：
       - `name` 为 `None` 时返回 `default_provider`（若未设置则返回 `providers[0]`）；
       - `name` 不存在时抛出 `ConfigError`。
     - `public_providers(self) -> list[dict[str, Any]]`：
       - 返回脱敏后的列表，每项仅包含 `name`、`protocol`、`model`、`thinking`，**绝对不得包含 `api_key` 或 `base_url` 凭证信息**。
3. **环境变量展开函数**：`expand_env_vars(value: str) -> str`
   - 匹配 `${VAR_NAME}` 格式（正则 `\$\{([A-Za-z_][A-Za-z0-9_]*)\}`）；
   - 若对应环境变量存在且非空则替换；若不存在或为空字符串，抛出 `ConfigError(f"Missing environment variable: {var_name}")`；
   - 在加载配置时对每个 provider 的 `api_key` 和 `base_url` 执行展开。
4. **加载入口**：`load_config(path: str | Path | None = None) -> AppConfig`
   - 路径优先级：显式传入 `path` > 环境变量 `ASSISTANT_CONFIG` > 默认 `"config.yaml"`；
   - 文件不存在、YAML 解析失败、根节点不是映射、字段校验失败时，统一抛出语义清晰的 `ConfigError`。

---

### 4.2 `assistant/core/events.py`

使用 `@dataclass(frozen=True)` 定义统一流式事件，供后续 Step 2 / Step 3 无痛扩展：

```python
@dataclass(frozen=True)
class ThinkingDelta:
    text: str

@dataclass(frozen=True)
class TextDelta:
    text: str

@dataclass(frozen=True)
class StreamEnd:
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = "stop"

StreamEvent = ThinkingDelta | TextDelta | StreamEnd
```

---

### 4.3 `assistant/core/client.py`

> **解耦红线**：仅本文件允许 `import openai` 和 `import anthropic`。

1. **抽象基类 `LLMClient(ABC)`**：
   - `def __init__(self, provider: ProviderConfig) -> None`
   - `@abstractmethod async def stream_chat(self, messages: list[dict[str, Any]], system_prompt: str = "") -> AsyncIterator[StreamEvent]`
   - `async def aclose(self) -> None`（默认空实现，子类释放异步客户端连接）

2. **`OpenAIClient(LLMClient)`**：
   - 内部持有 `openai.AsyncOpenAI(api_key=provider.api_key, base_url=provider.base_url)`（允许通过可选构造参数注入 `client` 实例以便单元测试）。
   - 请求构造：
     - 若 `system_prompt` 非空，在 `messages` 前插入 `{"role": "system", "content": system_prompt}`；
     - 调用 `chat.completions.create(model=self.provider.model, messages=req_messages, stream=True, stream_options={"include_usage": True})`；
     - 若 `self.provider.thinking` 为 `True` 且模型为非原生 reasoner 兼容端点时，不强行传会导致报错的私有字段（DeepSeek `deepseek-reasoner` 原生自动返回 `reasoning_content`）。
   - 流式事件解析：
     - 每个 chunk 若 `chunk.usage` 非空，记录 `input_tokens = chunk.usage.prompt_tokens`、`output_tokens = chunk.usage.completion_tokens`；
     - 若 `chunk.choices` 非空，取 `choice = chunk.choices[0]`、`delta = choice.delta`：
       - 读取 `reasoning = getattr(delta, "reasoning_content", None)`（同时兼容 `model_extra.get("reasoning_content")`），非空时 `yield ThinkingDelta(text=reasoning)`；
       - 若 `delta.content` 非空，`yield TextDelta(text=delta.content)`；
       - 若 `choice.finish_reason` 非空，记录 `finish_reason`；
     - 流结束后统一 `yield StreamEnd(input_tokens=..., output_tokens=..., finish_reason=...)`。

3. **`AnthropicClient(LLMClient)`**：
   - 内部持有 `anthropic.AsyncAnthropic(api_key=provider.api_key, base_url=provider.base_url)`（允许可选注入 `client` 实例以便单元测试）。
   - 请求构造：
     - `kwargs: dict[str, Any] = {"model": self.provider.model, "messages": messages, "max_tokens": 4096}`；
     - 若 `system_prompt` 非空，设置 `kwargs["system"] = system_prompt`；
     - 若 `self.provider.thinking` 为 `True`，设置 `kwargs["max_tokens"] = 8192` 且 `kwargs["thinking"] = {"type": "enabled", "budget_tokens": 4096}`。
   - 流式事件解析（使用 `async with self._client.messages.stream(**kwargs) as stream:`）：
     - 遍历 `async for event in stream:`：
       - 若 `event.type == "content_block_delta"`：
         - `event.delta.type == "thinking_delta"` 且文本非空 → `yield ThinkingDelta(text=event.delta.thinking)`；
         - `event.delta.type == "text_delta"` 且文本非空 → `yield TextDelta(text=event.delta.text)`；
     - 循环结束后获取 `final = await stream.get_final_message()`，提取 `usage.input_tokens`、`usage.output_tokens`、`stop_reason`，`yield StreamEnd(...)`。

4. **工厂函数**：`create_client(provider: ProviderConfig) -> LLMClient`
   - 按 `provider.protocol` 返回 `OpenAIClient` 或 `AnthropicClient`，未知协议抛出 `ConfigError`。

---

### 4.4 `assistant/core/conversation.py`

1. **消息数据类**：
   ```python
   @dataclass(frozen=True)
   class Message:
       role: Literal["user", "assistant"]
       content: str
       thinking: str | None = None
   ```
2. **`ConversationManager`**：
   - 维护内部消息列表 `self._messages: list[Message]`；
   - `add_user_message(self, content: str) -> Message`（空/纯空白内容抛 `ValueError`）；
   - `add_assistant_message(self, content: str, thinking: str | None = None) -> Message`；
   - `pop_last_if_user(self) -> Message | None`：当本轮流式生成出错或取消且模型未产生任何有效文本时，用于回滚刚加入的 user 消息，防止破坏 Anthropic 严格要求的 user/assistant 交替顺序；
   - `get_messages(self) -> list[Message]`（返回浅拷贝，防止外部直接修改内部列表）；
   - `to_api_messages(self) -> list[dict[str, Any]]`（导出 `[{"role": m.role, "content": m.content}, ...]`）；
   - `to_public_history(self) -> list[dict[str, Any]]`（导出 `[{"role": m.role, "content": m.content, "thinking": m.thinking}, ...]`，供前端渲染）；
   - `clear(self) -> None`；
   - `@property def message_count(self) -> int`。

---

### 4.5 `assistant/server/app.py`

> **关键防坑规则**：模块顶层**禁止**直接调用 `load_config()`，避免在未创建 `config.yaml` 的环境下运行 `pytest` 时导入报错。

1. **应用工厂**：
   ```python
   def create_app(
       config: AppConfig | None = None,
       client_factory: Callable[[ProviderConfig], LLMClient] = create_client,
   ) -> FastAPI:
   ```
   - 若 `config` 为 `None`，调用 `load_config()` 加载；
   - 在 `app.state` 中维护单实例运行时状态：
     - `config: AppConfig`
     - `current_provider: ProviderConfig`
     - `client: LLMClient`
     - `conversation: ConversationManager`
     - `active_task: asyncio.Task | None`（记录当前正在执行的流式任务，用于并发保护与取消）
   - 在 FastAPI `lifespan` 关闭阶段优雅调用 `await client.aclose()`。

2. **REST 接口**：
   - `GET /`：返回 `assistant/web/index.html`（`FileResponse` / `HTMLResponse`，UTF-8）。
   - `GET /api/health`：`200 OK`，返回 `{"status": "ok"}`。
   - `GET /api/providers`：`200 OK`，返回：
     ```json
     {
       "current": "deepseek-chat",
       "providers": [
         {"name": "deepseek-chat", "protocol": "openai", "model": "deepseek-chat", "thinking": false}
       ]
     }
     ```
   - `POST /api/provider`：
     - Request：`{"name": "<provider_name>"}`
     - 若正在流式生成中，返回 `409 Conflict`；
     - 若名称不存在，返回 `404 Not Found`；
     - 否则关闭旧 `client`，通过 `client_factory` 创建新 `client`，返回 `200 OK` 与新的 `{"current": "<name>"}`。
   - `POST /api/clear`：
     - 若正在流式生成中，返回 `409 Conflict`；
     - 清空 `conversation`，返回 `200 OK` `{"status": "cleared"}`。
   - `GET /api/history`：
     - 返回 `{"messages": conversation.to_public_history()}`。

3. **WebSocket 接口 `WS /ws`**：
   - 接收客户端 JSON 消息：
     - `{"type": "chat", "content": "..."}`：
       - 若 `content` 为空或纯空白 → 发送 `{"type": "error", "message": "消息不能为空"}`；
       - 若已有 `active_task` 在运行 → 发送 `{"type": "error", "message": "正在生成回复，请等待或点击停止"}`；
       - 否则启动异步任务：
         1. 加入 `conversation.add_user_message(content)`；
         2. 迭代 `client.stream_chat(conversation.to_api_messages())`：
            - `ThinkingDelta` → 拼接 `thinking_buf`，推送 `{"type": "thinking_delta", "text": event.text}`；
            - `TextDelta` → 拼接 `text_buf`，推送 `{"type": "text_delta", "text": event.text}`；
            - `StreamEnd` → 记录 usage；
         3. 正常结束：若 `text_buf` 非空则 `conversation.add_assistant_message(text_buf, thinking_buf or None)`，否则调用 `conversation.pop_last_if_user()`；推送 `{"type": "done", "usage": {"input_tokens": ..., "output_tokens": ...}, "cancelled": false}`；
         4. 收到 `asyncio.CancelledError`（用户点停止）：若 `text_buf` 非空则保存已生成部分文本，否则回滚 `pop_last_if_user()`；推送 `{"type": "done", "usage": {"input_tokens": 0, "output_tokens": 0}, "cancelled": true}`；
         5. 发生其他异常：若 `text_buf` 为空则回滚 `pop_last_if_user()`；推送 `{"type": "error", "message": str(exc)}`（不崩溃退出服务）；
         6. `finally` 中清空 `active_task = None`。
     - `{"type": "cancel"}`：若 `active_task` 在运行则调用 `active_task.cancel()`。
     - `{"type": "ping"}`：回复 `{"type": "pong"}`。
     - 非法 JSON 或未知 `type`：发送 `{"type": "error", "message": "..."}`，不断开连接。

4. **CLI 启动入口（`if __name__ == "__main__":`）**：
   - 支持 `uv run python -m assistant.server.app --host 0.0.0.0 --port 8000 --config config.yaml`；
   - 启动时在控制台打印本地访问地址（`http://localhost:8000`）。

---

### 4.6 `assistant/web/index.html`

- **零构建单页**：纯 HTML + CSS + 原生 ES6 JS，**不依赖外部 CDN**（保证离线或内网秒开）。
- **移动端竖屏优先布局**：
  - `<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0">`；
  - 容器使用 `height: 100dvh`，Flex 纵向三段式：固定顶栏 + 可滚动消息区 + 固定底部输入区。
- **顶栏设计**：
  - 左侧：标题“会成长的个人助手” + WebSocket 连接状态指示点（绿=已连接，红=断开且自动重连）；
  - 右侧：Provider 下拉选择器（切换时调用 `POST /api/provider`）+ “清空”按钮（调用 `POST /api/clear`）；
  - 注释标注后续扩展位（审批中心 / 深度研究 / 评测）。
- **交互与渲染**：
  - 初始化时并发拉取 `GET /api/providers` 和 `GET /api/history` 渲染已有消息；
  - 流式逐字追加渲染，自动平滑滚动到底部；
  - 若收到 `thinking_delta`，在助手气泡顶部展示可折叠 `<details>` 灰色思考块（标题如“思考过程”）；
  - 实现轻量内置 Markdown 渲染（至少支持 HTML 转义防 XSS、围栏代码块 ```` ``` ````、行内代码 `` `code` ``、加粗 `**text**`、无序列表 `- item` 和换行）；
  - 发送后按钮变为“停止”（点击发送 `{"type": "cancel"}`），Enter 发送、Shift+Enter 换行；
  - 错误事件以醒目的轻提示条/红色错误卡片展示。

---

## 5. 单元测试与验收标准

必须编写以下 4 个测试文件，并全部通过 `uv run pytest`：

1. **`tests/test_config.py`**：
   - 加载合法 YAML 并验证所有 6 个字段；
   - `${ENV_VAR}` 正常展开与缺失时抛出 `ConfigError`；
   - 非法 `protocol`、空 `providers`、重复 `name`、不存在的 `default_provider` 均抛出 `ConfigError`；
   - `public_providers()` 返回结果绝不包含 `api_key`。
2. **`tests/test_conversation.py`**：
   - 多轮 user/assistant 添加、`to_api_messages()` 与 `to_public_history()` 格式正确；
   - `get_messages()` 返回副本不被外部篡改；
   - `pop_last_if_user()` 正确回滚未完成用户消息，且末尾为 assistant 时不误删；
   - `clear()` 清空全部消息；空用户消息抛 `ValueError`。
3. **`tests/test_client.py`**：
   - 使用 Fake 异步流（不发起真实网络请求）测试 `OpenAIClient`：能依次产出 `ThinkingDelta`（来自 `reasoning_content`）、`TextDelta`、`StreamEnd`（含 usage）；
   - 使用 Fake 异步流测试 `AnthropicClient`：能依次产出 `ThinkingDelta`、`TextDelta`、`StreamEnd`，且 `thinking=True` 时正确传入 `thinking` 参数与更大 `max_tokens`；
   - `create_client()` 按协议返回正确实例。
4. **`tests/test_server.py`**：
   - 使用 `fastapi.testclient.TestClient` + 注入 `FakeLLMClient` 测试：
     - `GET /` 返回 HTML，`GET /api/health` 返回 ok；
     - `GET /api/providers` 脱敏且 `current` 正确；
     - `POST /api/provider` 切换成功 & 不存在返回 404；
     - `WS /ws` 发送 `chat` 收到完整 `thinking_delta` → `text_delta` → `done`，且 `GET /api/history` 可见该轮完整对话；
     - `POST /api/clear` 后历史清空；
     - `WS /ws` 发送 `cancel` 能中断慢速 Fake 流并返回 `cancelled: true`；
     - Fake 流抛异常时，WebSocket 收到 `error` 事件且不会把脏 user 消息留在对话历史中。

### 人工联调验收（测试通过后由用户验证）
1. 复制 `config.example.yaml` 为 `config.yaml`，配置 DeepSeek API Key；
2. 运行 `uv run python -m assistant.server.app`；
3. 电脑浏览器与同局域网手机打开页面，分别测试 `deepseek-chat` 多轮流式对话与 `deepseek-reasoner` 折叠思考流显示。

# Step 3 Spec：异步 ReAct Agent Loop、后台任务解耦与 JSONL 会话恢复

> 对应蓝图：Milestone 1 / Step 3（融合 `docs/references/mewcode-prompts.md` ch04 Agent Loop + ch09 轻量 JSONL 会话存档 + 移动端断线恢复架构）
> 内部包名：`assistant`
> 前置文档：`AGENTS.md`、`docs/specs/00-overview.md`、`docs/specs/step01-web-chat.md`、`docs/specs/step02-tools.md`

---

## 1. 本步目标与严格边界

### In Scope（本步必须实现）
1. **高层异步事件流（`assistant/core/events.py`）**：在保留全部 `StreamEvent` 的前提下，定义 `AgentEvent` 体系，让 `Agent` 引擎与 Web/CLI 彻底解耦。
2. **异步 ReAct Agent Loop（`assistant/core/agent.py`）**：
   - `StreamCollector` 双路流式收集器（实时推流 + 组装完整 `LLMResponse`）；
   - ReAct 自动多轮循环（LLM → 分批执行工具 → 结果回灌 → 继续调用，直到满足停止条件）；
   - 工具按安全性分批执行（`partition_tool_calls`：连续只读安全工具 `asyncio.gather` 并发，副作用工具串行，结果按原顺序写回）；
   - 5 种停止条件兜底（正常完成、达到迭代上限、外部取消、连续工具错误熔断、LLM 流报错）；
   - **Plan Mode 两段式**：`plan` 模式仅开放只读工具（`is_read_only=True`）并注入只读规划指引，`default` 模式恢复全工具；
   - 为后续 Lab 2 / Lab 3 预留 `effort` 预算档位与 `system_prompt` 注入参数。
3. **纯 JSONL 会话持久化与容错恢复（`assistant/core/session.py`）**：
   - 每个会话一个 `.assistant/sessions/<session_id>.jsonl` 文件，不单独维护 meta 文件；
   - 每追加一条 `Message` 立即追加写入一行 JSON 并 `flush()`；
   - 容错加载：跳过损坏行/非法行，结合 `ensure_tool_pairing` 保证恢复后可继续对话；
   - 支持列出历史会话、新建会话、加载/切换历史会话、删除会话。
4. **后台任务解耦与手机断线重连恢复（`assistant/server/app.py` + `assistant/web/index.html`）**：
   - `server/app.py` 移除 Step 2 的手写两轮逻辑，改为驱动 `Agent.run(...)`；
   - 支持多 WebSocket 客户端连接池广播；
   - **WebSocket 断开不再取消后台 `Agent` 任务**（手机锁屏/切后台时任务继续跑完并落盘）；
   - 缓存当前运行中任务的实时事件并通过 `GET /api/state` 提供状态同步，重连或刷新页面后无缝接续进度；
   - 前端增加 `DEFAULT / PLAN` 模式切换与会话切换/新建 UI。
5. **完整 `pytest` 单元测试**（无需真实 API Key，全绿零警告）。

### Out of Scope（本步严禁提前实现）
- ❌ 五层防御权限系统、路径沙箱、危险命令黑名单、审批卡片（留给 Step 4）
- ❌ 7 模块结构化系统提示词、Prompt Caching、自动笔记提取、项目指令文件 `@include`（留给 Step 5）
- ❌ 30 天过期会话定时清理、两层上下文压缩（留给 Step 5 / Step 8）
- ❌ 斜杠命令分发中心、Skill、Hook、MCP、SubAgent（留给后续步骤）

---

## 2. 本步允许新建 / 修改的文件清单

### 新建文件
```text
assistant/core/agent.py
assistant/core/session.py
tests/test_agent.py
tests/test_session.py
```

### 修改文件
```text
.gitignore
assistant/core/events.py
assistant/server/app.py
assistant/web/index.html
tests/test_server.py
```

*(注：`.gitignore` 需新增忽略 `.assistant/`，避免本地运行产生的 JSONL 会话日志被提交进 Git；无需新增第三方依赖。)*

---

## 3. 模块详细设计与接口契约

### 3.1 `assistant/core/events.py`（扩展 `AgentEvent`）

保留全部 `StreamEvent` 不变，新增 `@dataclass(frozen=True)` 的高层 `AgentEvent`：

```python
@dataclass(frozen=True)
class AgentThinkingDelta:
    text: str

@dataclass(frozen=True)
class AgentTextDelta:
    text: str

@dataclass(frozen=True)
class AgentToolCallStart:
    tool_id: str
    tool_name: str

@dataclass(frozen=True)
class AgentToolUse:
    tool_id: str
    tool_name: str
    arguments: dict[str, Any]

@dataclass(frozen=True)
class AgentToolResult:
    tool_id: str
    tool_name: str
    output: str
    is_error: bool
    elapsed: float

@dataclass(frozen=True)
class AgentTurnComplete:
    turn: int
    input_tokens: int
    output_tokens: int

@dataclass(frozen=True)
class AgentLoopComplete:
    total_turns: int
    total_input_tokens: int
    total_output_tokens: int
    stop_reason: Literal[
        "completed",
        "max_iterations",
        "cancelled",
        "consecutive_tool_errors",
        "error",
    ]

@dataclass(frozen=True)
class AgentError:
    message: str

AgentEvent = (
    AgentThinkingDelta
    | AgentTextDelta
    | AgentToolCallStart
    | AgentToolUse
    | AgentToolResult
    | AgentTurnComplete
    | AgentLoopComplete
    | AgentError
)
```

---

### 3.2 `assistant/core/agent.py`

1. **常量与类型**：
   ```python
   AgentMode = Literal["default", "plan"]
   EffortLevel = Literal["low", "medium", "high"]

   EFFORT_MAX_ITERATIONS: dict[EffortLevel, int] = {
       "low": 10,
       "medium": 20,
       "high": 40,
   }
   MAX_CONSECUTIVE_TOOL_ERROR_TURNS = 3

   PLAN_MODE_PROMPT = (
       "当前处于 PLAN（只读规划）模式：你只能使用只读工具调研信息并输出清晰、可执行的计划，"
       "不得修改任何文件或执行有副作用的命令。请先充分核实事实，再给出分步方案。"
   )
   ```

2. **双路流式收集器（`LLMResponse` + `StreamCollector`）**：
   - `LLMResponse` 字段：`text: str = ""`、`thinking: str = ""`、`thinking_blocks: list[ThinkingBlock]`、`tool_calls: list[ToolCallComplete]`、`input_tokens: int = 0`、`output_tokens: int = 0`、`finish_reason: str = "stop"`。
   - `StreamCollector.consume(stream: AsyncIterator[StreamEvent]) -> AsyncIterator[AgentEvent]`：
     - `ThinkingDelta` → 累积 `response.thinking`，`yield AgentThinkingDelta(text=...)`；
     - `ThinkingComplete` → 补齐 `response.thinking`（若为空）并加入 `response.thinking_blocks`；
     - `TextDelta` → 累积 `response.text`，`yield AgentTextDelta(text=...)`；
     - `ToolCallStart` → `yield AgentToolCallStart(tool_id=..., tool_name=...)`；
     - `ToolCallDelta` → 忽略（已由 `client.py` 拼接）；
     - `ToolCallComplete` → 追加至 `response.tool_calls`；
     - `StreamEnd` → 记录 `input_tokens`、`output_tokens`、`finish_reason`。

3. **工具分批调度（`ToolBatch` + `partition_tool_calls`）**：
   ```python
   @dataclass(frozen=True)
   class ToolBatch:
       concurrent: bool
       calls: tuple[ToolCallComplete, ...]
   ```
   - `partition_tool_calls(tool_calls: list[ToolCallComplete], registry: ToolRegistry) -> list[ToolBatch]`：
     - 查 `tool = registry.get(tc.tool_name)`；
     - 仅当 `tool is not None and tool.is_concurrency_safe and tc.parse_error is None` 时视为 `safe = True`；
     - 连续的 `safe=True` 调用合并进同一个 `concurrent=True` 批次；任何 `safe=False` 调用单独成 `concurrent=False` 批次（严守前后相对顺序，例如 `[read, read, edit, read]` 拆为 `[并发(read, read), 串行(edit), 并发(read)]`）。

4. **`Agent` 主类**：
   - 构造参数：
     ```python
     class Agent:
         def __init__(
             self,
             client: LLMClient,
             registry: ToolRegistry,
             protocol: Literal["openai", "anthropic"],
             mode: AgentMode = "default",
             max_iterations: int | None = None,
             on_message: Callable[[Message], None] | None = None,
         ) -> None:
     ```
     - `on_message` 回调：每当 `Agent` 向 `conversation` 追加一条持久化消息（assistant 消息或 tool_results 消息）时立刻触发，供上层 `Session` 实时落盘 JSONL（保持 `Agent` 与具体存储解耦！）。
   - 核心方法：
     ```python
     async def run(
         self,
         conversation: ConversationManager,
         *,
         system_prompt: str = "",
         effort: EffortLevel = "medium",
         max_iterations: int | None = None,
         mode: AgentMode | None = None,
         cancel_event: asyncio.Event | None = None,
     ) -> AsyncIterator[AgentEvent]:
     ```
   - **主循环逻辑（ReAct）**：
     - 计算本轮生效的 `effective_mode = mode or self.mode` 和 `limit = max_iterations or self.max_iterations or EFFORT_MAX_ITERATIONS[effort]`；
     - 构造 `effective_system_prompt`：若 `effective_mode == "plan"`，将 `PLAN_MODE_PROMPT` 拼接到 `system_prompt` 后；
     - 过滤本轮可见工具 Schema：
       - `effective_mode == "plan"` 时，仅导出 `tool.is_read_only == True` 的工具 Schema；
       - `effective_mode == "default"` 时，导出全部非延迟工具 Schema；
     - 初始化 `turn = 0`、`total_in = 0`、`total_out = 0`、`consecutive_error_turns = 0`；
     - `while True`:
       1. 检查取消：若 `cancel_event is not None and cancel_event.is_set()` → `yield AgentLoopComplete(..., stop_reason="cancelled")` 并退出；
       2. 检查迭代上限：若 `turn >= limit` → `yield AgentError(f"已达到最大迭代轮次上限（{limit} 轮），已自动停止。")` + `yield AgentLoopComplete(..., stop_reason="max_iterations")` 并退出；
       3. `turn += 1`；
       4. 调 `LLMClient.stream_chat(conversation.to_api_messages(self.protocol), system_prompt=effective_system_prompt, tools=active_schemas)` 并通过 `StreamCollector` 消费转发事件：
          - 消费流时若 `cancel_event` 置位或捕获 `asyncio.CancelledError`：
            - 若本轮流式已有部分正文且尚未写入工具调用，保存该部分 assistant 消息并触发 `on_message`；
            - `yield AgentLoopComplete(..., stop_reason="cancelled")` 并退出（若来自 `asyncio.CancelledError`，确保状态干净后再决定返回或传播，推荐由调用方统一用 `cancel_event` + `task.cancel()` 协作终止）；
          - 若 LLM 调用抛异常：
            - 若流中已有部分正文则保存并触发 `on_message`；
            - `yield AgentError(str(exc))` + `yield AgentLoopComplete(..., stop_reason="error")` 并退出。
       5. 累计 `total_in` / `total_out`，`yield AgentTurnComplete(turn=turn, input_tokens=resp.input_tokens, output_tokens=resp.output_tokens)`；
       6. **无工具调用 → 正常结束**：
          - 若 `resp.text` 非空（或这是第 >1 轮且之前已执行过工具，空文本兜底为 `"(工具已执行完成)"`），调用 `conversation.add_assistant_message(...)` 并触发 `on_message`；
          - `yield AgentLoopComplete(..., stop_reason="completed")` 并退出。
       7. **有工具调用 → 保存 assistant 消息并分批执行**：
          - 构造 `ToolUseBlock` 列表，调用 `conversation.add_assistant_message(resp.text, resp.thinking or None, tool_uses=..., thinking_blocks=...)` 并触发 `on_message`；
          - 按 `partition_tool_calls(resp.tool_calls, self.registry)` 逐批执行：
            - 先按批次内顺序 `yield AgentToolUse(...)`；
            - 单工具执行守卫 `_execute_one(call)`:
              - 若 `call.parse_error` 非空 → 返回 `ToolResult(output=f"Error: invalid tool arguments JSON: {call.parse_error}", is_error=True)`；
              - 若 `effective_mode == "plan"` 且目标工具存在但 `not tool.is_read_only` → 直接拦截返回 `ToolResult(output=f"Error: tool '{call.tool_name}' is not allowed in plan mode", is_error=True)`；
              - 否则调用 `await self.registry.execute_tool(call.tool_name, call.arguments)` 并用 `time.perf_counter()` 记录 `elapsed`；
            - `batch.concurrent == True` 且 `len(batch.calls) > 1` 时，用 `await asyncio.gather(*(_execute_one(c) for c in batch.calls))` 并发跑；否则串行跑；
            - 按原顺序收集 `ToolResultBlock` 并 `yield AgentToolResult(...)`；
            - 若某批执行中途收到 `cancel_event`，为尚未执行的剩余工具补齐中断 `ToolResultBlock`（保持历史工具配对完整！），写入 `conversation` 并触发 `on_message`，`yield AgentLoopComplete(..., stop_reason="cancelled")` 并退出；
          - 全部批次完成后，调用 `conversation.add_tool_results_message(result_blocks)` 并触发 `on_message`；
          - **连续工具失败熔断检查**：
            - 若本轮全部工具调用均失败（`all(r.is_error for r in result_blocks)`），`consecutive_error_turns += 1`，否则清零 `0`；
            - 若 `consecutive_error_turns >= MAX_CONSECUTIVE_TOOL_ERROR_TURNS`：`yield AgentError("连续多次工具调用失败，已触发保护性中止。")` + `yield AgentLoopComplete(..., stop_reason="consecutive_tool_errors")` 并退出；
          - 进入下一轮 `while True`。

---

### 3.3 `assistant/core/session.py`

1. **常量与数据类**：
   - 默认目录：`DEFAULT_SESSIONS_DIR = Path(".assistant/sessions")`；
   - 会话 ID 生成：`generate_session_id() -> str`，格式 `YYYYMMDD-HHMMSS-<4位随机小写十六进制>`（使用 UTC 或本地时间均可，保证按字典序即按创建时间顺序）。
   - `SessionSummary`（`@dataclass(frozen=True)`）：
     - `session_id: str`
     - `title: str`（取首条非空 user 文本消息前 40 字符，无消息时为 `"新会话"`）
     - `message_count: int`
     - `created_at: float`（首条记录时间戳或文件创建/修改时间）
     - `updated_at: float`（末条记录时间戳或文件修改时间）

2. **记录编解码**：
   - `message_to_record(message: Message, ts: float | None = None) -> dict[str, Any]`：
     - 必填字段：`role`、`content`、`ts`（`float`，Unix 秒时间戳）；
     - 可选字段（非空时才写入，减少噪音）：`thinking`、`tool_uses`（含 `tool_use_id`/`tool_name`/`arguments`）、`tool_results`（含 `tool_use_id`/`tool_name`/`content`/`is_error`）；
     - 不落盘 `thinking_blocks` 中的 `signature`（跨会话无需重传）和任何 API Key。
   - `record_to_message(line: str) -> tuple[Message, float] | None`：
     - 解析失败（`JSONDecodeError`）、非 dict、`role not in ("user", "assistant")` 时返回 `None`（安全跳过坏行，不抛异常）。

3. **`Session` 与 `SessionManager`**：
   - `Session`：
     - 属性：`session_id: str`、`path: Path`
     - `append_message(self, message: Message) -> None`：以 UTF-8 追加一行 `json.dumps(..., ensure_ascii=False, separators=(",", ":")) + "\n"` 并立刻 `flush()`（文件不存在时自动创建父目录与文件）。
     - `load_messages(self) -> list[Message]`：逐行读取，跳过空行与损坏行，返回还原后的 `list[Message]`。
     - `clear(self) -> None`：清空/截断对应的 JSONL 文件（若存在）。
   - `SessionManager`：
     - `__init__(self, sessions_dir: str | Path = DEFAULT_SESSIONS_DIR)`
     - `create_session(self) -> Session`（生成唯一 ID 并返回 `Session`；惰性建文件或立即建空文件均可，约定：立即建空文件以便 `list_sessions()` 能列出当前新建会话！）
     - `get_session(self, session_id: str) -> Session | None`（严格校验 `session_id` 仅含安全字符 `[A-Za-z0-9_-]`，防止路径穿越！）
     - `load_into_conversation(self, session_id: str, conversation: ConversationManager) -> Session`：不存在时抛 `FileNotFoundError`；清空 `conversation` 并恢复所有合法 `Message`（确保 `conversation.load_messages(...)` 或逐条还原不触发重复落盘）。
     - `list_sessions(self) -> list[SessionSummary]`：扫描 `*.jsonl`，直接读行计算标题、消息数与最后活跃时间，按 `updated_at` 倒序排列（无独立 meta 文件）。
     - `delete_session(self, session_id: str) -> bool`：安全删除指定 JSONL 文件。

---

### 3.4 `assistant/server/app.py`（后台解耦 + 多连接广播 + 状态同步）

1. **`create_app` 签名扩展（完全向后兼容 Step 1 & Step 2）**：
   ```python
   def create_app(
       config: AppConfig | None = None,
       client_factory: Callable[[ProviderConfig], LLMClient] = create_client,
       tool_registry: ToolRegistry | None = None,
       sessions_dir: str | Path | None = None,
   ) -> FastAPI:
   ```
   - `sessions_dir`：未传时默认使用 `DEFAULT_SESSIONS_DIR`；初始化 `SessionManager(sessions_dir)`，并在启动时自动创建一个初始活跃 `Session`（或复用最近一个非空会话？**约定**：为了单元测试确定性与干净启动，启动默认 `create_session()` 新建会话；前端可以通过历史列表一键切回任意旧会话）。
   - `app.state` 新增状态：
     - `session_manager: SessionManager`
     - `current_session: Session`
     - `mode: AgentMode`（默认 `"default"`）
     - `connections: set[WebSocket]`（活跃连接池，支持多端同时观看）
     - `cancel_event: asyncio.Event | None`
     - `active_events: list[dict[str, Any]]`（当前正在运行的一轮中已经广播过的事件缓存，供手机断线重连时补拉进度；本轮结束后清空）
     - `total_usage: dict[str, int]`（当前会话累计 `input_tokens` / `output_tokens`）

2. **广播与后台执行**：
   - `async def _broadcast(payload: dict[str, Any]) -> None`：
     - 向 `list(app.state.connections)` 并发/逐个发送 JSON，对已断开的死连接自动从 `connections` 移除，绝不因单个客户端断线影响后台任务。
   - `async def _run_agent_turn(content: str, effort: EffortLevel = "medium") -> None`：
     - 在调用 `Agent.run` 前：清空 `active_events`、创建新 `cancel_event = asyncio.Event()`；
     - `user_msg = conversation.add_user_message(content)` 并立即 `current_session.append_message(user_msg)`；
     - 构造 `Agent(client=app.state.client, registry=app.state.tool_registry, protocol=app.state.current_provider.protocol, mode=app.state.mode, on_message=app.state.current_session.append_message)`；
     - 迭代 `async for event in agent.run(conversation, effort=effort, cancel_event=cancel_event)`，将 `AgentEvent` 映射为前端 JSON 事件（**保持与 Step 1 / Step 2 完全一致的字段名**，再新增 `turn_complete`）：
       - `AgentThinkingDelta` → `{"type": "thinking_delta", "text": ...}`
       - `AgentTextDelta` → `{"type": "text_delta", "text": ...}`
       - `AgentToolCallStart` → `{"type": "tool_call_start", "tool_id": ..., "tool_name": ...}`
       - `AgentToolUse` → `{"type": "tool_use", "tool_id": ..., "tool_name": ..., "arguments": ...}`
       - `AgentToolResult` → `{"type": "tool_result", "tool_id": ..., "tool_name": ..., "output": ..., "is_error": ..., "elapsed": round(event.elapsed, 3)}`
       - `AgentTurnComplete` → `{"type": "turn_complete", "turn": ..., "usage": {"input_tokens": ..., "output_tokens": ...}}`
       - `AgentError` → `{"type": "error", "message": ...}`
       - `AgentLoopComplete` → 累加 `total_usage`；若 `stop_reason != "error"`（避免报错时多发一个覆盖 toast，或按约定：仅在非 `"error"` 时发 `done`，而在 `"error"` 时若 Step 1 测试只期望收到 `error` 事件则不发多余 `done`！**注意核对 Step 1 已有测试 `test_ws_error_rolls_back_user_message`**：当第一轮完全没有产出任何正文和工具且发生 `AgentError` 时，回滚刚写入的 user 消息（并同步回滚或保持历史干净），仅发 `error` 事件，与 Step 1/2 行为 100% 兼容！其余情况发 `{"type": "done", "usage": {"input_tokens": ..., "output_tokens": ...}, "cancelled": event.stop_reason == "cancelled", "stop_reason": event.stop_reason, "total_turns": event.total_turns}`）。
     - 每个广播出去的进行中事件（`thinking_delta` / `text_delta` / `tool_call_start` / `tool_use` / `tool_result` / `turn_complete`）同步追加到 `app.state.active_events`；
     - `finally`：清空 `active_task = None`、`cancel_event = None`、`active_events = []`。
   - **关键变化（`WebSocketDisconnect`）**：
     - 客户端断开连接时，**仅执行 `app.state.connections.discard(websocket)`，绝不取消 `app.state.active_task`**！
     - 只有在客户端显式发送 `{"type": "cancel"}` 或服务关闭（`lifespan` 退出）时，才置位 `cancel_event` 并取消 `active_task`。

3. **新增与更新的 REST 接口**：
   - `GET /api/state`（重连同步核心接口）：
     ```json
     {
       "session_id": "20261205-...",
       "mode": "default",
       "current_provider": "deepseek-chat",
       "running": false,
       "usage": {"input_tokens": 0, "output_tokens": 0},
       "messages": [...],
       "active_events": [...]
     }
     ```
   - `POST /api/mode`：Body `{"mode": "default" | "plan"}`（生成中返回 `409`；非法值 Pydantic 自动 `422`；成功返回 `{"mode": "..."}`）。
   - `GET /api/sessions`：返回 `{"current": "<session_id>", "sessions": [{"session_id", "title", "message_count", "created_at", "updated_at"}]}`。
   - `POST /api/sessions`：新建并切换至新会话（生成中返回 `409`），清空内存 `conversation` 与 `total_usage`，返回 `{"session_id": "..."}`。
   - `POST /api/sessions/{session_id}/load`：切换并恢复指定历史会话（生成中返回 `409`，不存在返回 `404`），返回 `{"session_id": "...", "messages": [...]}`。
   - `POST /api/clear`：同时清空内存 `conversation` 和当前 `current_session` 的 JSONL 文件。
   - `WS /ws`：
     - `chat` 消息可选携带 `"effort": "low" | "medium" | "high"`（默认 `"medium"`）；
     - 不在连接建立时主动推送 `sync`（保持对 Step 1/2 测试零破坏），前端通过 `GET /api/state` 同步状态。

---

### 3.5 `assistant/web/index.html`（轻量升级）

- **顶栏新增**：
  - 模式切换按钮：`DEFAULT` / `PLAN`（点击调 `POST /api/mode`，`PLAN` 模式高亮提示“只读规划”）；
  - 会话选择器（下拉列表展示历史会话标题与消息数）+ “+ 新会话”按钮（调 `POST /api/sessions`）。
- **断线重连无缝恢复**：
  - `socket.onopen` 时自动调用 `syncState()`（拉取 `GET /api/state`）：
    - 更新 `mode`、会话选中项、`messages` 历史；
    - 若 `state.running === true`：切回“停止”按钮，并把 `state.active_events` 依次喂给 `handleEvent()`，立即还原后台任务正在跑的思考块/工具卡片/流式正文！
    - 若 `state.running === false`：切回“发送”按钮（后台在锁屏期间跑完的内容已在 `state.messages` 里完整展示）。
- **多轮 ReAct 状态反馈**：
  - 处理 `turn_complete` 事件，在工具耗时（`elapsed`）可用时在工具卡片徽标旁显示耗时（如 `成功 · 0.12s`）。

---

## 4. 单元测试与验收标准

全部测试必须通过 `uv run python -m pytest -v`（零警告、无需真实 API Key）：

1. **`tests/test_agent.py`**（核心 ReAct 引擎测试）：
   - 多轮 ReAct 链式调用（第 1 轮 `glob` → 第 2 轮 `read_file` → 第 3 轮最终答复），验证事件顺序与 `total_turns == 3`；
   - `partition_tool_calls` 分批正确性：`[read, read, edit, read]` 正确拆为 `[并发(2), 串行(1), 并发(1)]`；
   - 并发安全验证：两个慢速只读工具并发执行总耗时明显小于两者串行之和，且结果顺序与调用顺序严格一致；
   - 停止条件覆盖：
     - 达到 `max_iterations` 触发 `AgentError` + `stop_reason="max_iterations"`；
     - `cancel_event` 触发取消，返回 `stop_reason="cancelled"` 且历史不留悬空 `tool_use`；
     - 连续 3 轮全部工具调用报错触发熔断 `stop_reason="consecutive_tool_errors"`；
     - LLM 抛异常触发 `AgentError` + `stop_reason="error"`；
   - Plan Mode：`plan` 模式下传给 LLM 的工具仅含只读工具（`read_file`/`glob`/`grep`），且若模型强行调用 `write_file` 会被拦截报错；
   - `effort` 档位正确映射到默认最大迭代轮次；
   - `on_message` 回调在每条 assistant / tool_results 消息写入时被准确调用。

2. **`tests/test_session.py`**（JSONL 持久化与恢复测试）：
   - 追加写入文本消息、带 `tool_uses` 的 assistant 消息、带 `tool_results` 的 user 消息后可完整还原；
   - 损坏行（截断 JSON、非 dict、非法 role）恢复时自动跳过不报错；
   - `list_sessions()` 无需 meta 文件即可算出正确标题、消息数并按活跃时间倒序；
   - `get_session("../escape")` 路径穿越防护返回 `None`；
   - `delete_session()` 正常删除文件。

3. **`tests/test_server.py`**（升级与新增，**保持 `build_client` 使用 `tmp_path / "sessions"` 避免污染工作区**）：
   - 保留 Step 1 / Step 2 全部行为测试（将 Step 2 中原 `assert fake.tools_passed[1] is None` 改为验证 ReAct 第 2 轮仍传入 6 个工具且在模型无工具调用时自然结束）；
   - 多轮 ReAct 端到端测试（WS 收到 2 轮工具调用 + 最终答复 + `turn_complete` + `done`）；
   - **断线不中断任务 + 重连状态恢复测试**：WS 发消息触发慢速任务后主动断开 WS，验证后台任务仍在运行/最终写完历史，并通过 `GET /api/state` 能读到 `running` / `active_events` 或最终完整 `messages`；
   - `POST /api/mode` 切换 `plan` / `default`（验证 `plan` 模式下传给 LLM 的工具只有 3 个只读工具）；
   - `GET /api/sessions`、`POST /api/sessions`、`POST /api/sessions/{id}/load` 全流程测试。

### 人工联调验收
1. 启动 `uv run python -m assistant.server.app`；
2. 提问一个需要多步连环工具的任务（例如：“先用 `glob` 找出 `assistant/core/` 下所有 `.py` 文件，再读一下 `events.py` 里有哪些事件类，总结给我”），观察多轮工具卡片自动连续执行直到给出总结；
3. 切到 `PLAN` 模式，要求它“修改 README”，验证它只读调研不改文件；
4. 刷新浏览器页面或重开标签页，验证能从历史列表完整恢复刚才的 JSONL 会话，且在生成中途刷新页面也能无缝接上进度。

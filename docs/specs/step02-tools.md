# Step 2 Spec：工具系统、注册中心与流式工具调用

> 对应蓝图：Milestone 1 / Step 2（参考 `docs/references/mewcode-prompts.md` ch03 及 `mewcode` 工具/序列化设计，并针对 Windows 原生环境与 DeepSeek 思考+工具调用做了改进）
> 内部包名：`assistant`
> 前置文档：`AGENTS.md`、`docs/specs/00-overview.md`、`docs/specs/step01-web-chat.md`

---

## 1. 本步目标与严格边界

### In Scope（本步必须实现）
1. 统一的 `Tool` 抽象基类（基于 Pydantic `BaseModel` 自动生成 JSON Schema）与 `ToolResult` 结构化结果。
2. 集中式 `ToolRegistry`（注册、按名查找、按协议导出 OpenAI Chat Completions / Anthropic 工具列表、统一参数校验 + 超时 + 异常兜底 + 超长输出截断）。
3. 6 个跨平台核心工具（优先兼容 Windows 原生与 UTF-8）：
   - `read_file`、`write_file`、`edit_file`、`run_shell`、`glob`、`grep`。
4. 流式工具调用解析（`events.py` + `client.py`）：支持 OpenAI `delta.tool_calls` 碎片按 `index` 拼接与 Anthropic `tool_use` + `input_json_delta` 拼接，并保留 Anthropic `thinking signature` 与 DeepSeek `reasoning_content`。
5. 结构化对话历史与协议序列化解耦（`conversation.py` + 新增 `serialization.py`），正确处理双协议下的 `tool_use` / `tool_result` 与思考块回传，并提供工具配对兜底避免产生悬空 `tool_use`。
6. `server/app.py` 与 `web/index.html` 支持 **单步工具调用**（模型触发工具 → 后端执行并推送折叠卡片 → 回灌结果让模型给出答复后停下）。
7. 覆盖工具、注册中心、双协议序列化、流式工具解析、WebSocket 单步工具流的完整 `pytest` 单元测试（全部无需真实 API Key）。

### Out of Scope（本步严禁提前实现）
- ❌ 多轮自动工具循环（ReAct Agent Loop）、并发/串行分批执行、Plan Mode（留给 Step 3）
- ❌ 后台脱离 WebSocket 执行、JSONL 会话持久化与断线恢复（留给 Step 3）
- ❌ 五层防御权限系统、路径沙箱、危险命令黑名单、审批卡片（留给 Step 4）
- ❌ 上下文压缩、ToolSearch 延迟加载实现、MCP、Skill、Hook（留给后续步骤）

---

## 2. 本步允许新建 / 修改的文件清单

### 新建文件
```text
assistant/core/serialization.py
assistant/core/tools/__init__.py
assistant/core/tools/base.py
assistant/core/tools/registry.py
assistant/core/tools/read_file.py
assistant/core/tools/write_file.py
assistant/core/tools/edit_file.py
assistant/core/tools/run_shell.py
assistant/core/tools/glob_tool.py
assistant/core/tools/grep_tool.py
tests/test_tools.py
tests/test_serialization.py
```

### 修改文件
```text
assistant/core/events.py
assistant/core/conversation.py
assistant/core/client.py
assistant/server/app.py
assistant/web/index.html
tests/test_conversation.py
tests/test_client.py
tests/test_server.py
```

*(注：无需新增第三方依赖，现有 `pyproject.toml` 已完全满足本步需求。)*

---

## 3. 核心设计改进（相对 `mewcode` 原版）

1. **协议序列化独立为 `serialization.py`**：`ConversationManager` 只存 provider 无关的结构化 `Message`，由 `serialization.py` 分别序列化为 OpenAI Chat Completions 与 Anthropic Messages 格式，并正确回传 DeepSeek `reasoning_content` 与 Anthropic `thinking` + `signature`。
2. **OpenAI 工具 Schema 直接输出 Chat Completions 格式**：`ToolRegistry.get_schemas("openai")` 直接输出 `{"type": "function", "function": {...}}`，消除多余的 Responses→ChatCompletions 二次转换。
3. **Windows 原生友好**：`run_shell` 在 Windows 下通过 `powershell.exe -NoProfile -NonInteractive` 并强制 UTF-8 编码执行，避免 `cmd.exe` 中文乱码；`glob`/`grep` 统一输出 POSIX 相对路径，且 `grep` 同时支持目录与单文件并自动跳过二进制/超大文件。
4. **统一执行守卫在 `ToolRegistry.execute_tool()`**：参数 Pydantic 校验、超时控制、异常捕获、输出长度上限统一收口，单个工具实现保持极简。
5. **零成本预留位**：`Tool` 基类直接带 `category`、`is_concurrency_safe`、`should_defer` 属性（供 Step 3 并发分批与 Step 10 MCP 延迟加载无缝复用）。

---

## 4. 模块详细设计与接口契约

### 4.1 `assistant/core/events.py`（扩展）

在保留 Step 1 的 `ThinkingDelta`、`TextDelta`、`StreamEnd` 基础上，新增以下 `@dataclass(frozen=True)`：

```python
@dataclass(frozen=True)
class ThinkingComplete:
    """思考块结束（Anthropic 需要回传 signature；DeepSeek signature 为空串）。"""
    thinking: str
    signature: str = ""

@dataclass(frozen=True)
class ToolCallStart:
    """检测到模型开始发起工具调用（便于前端即时显示加载态）。"""
    tool_id: str
    tool_name: str

@dataclass(frozen=True)
class ToolCallDelta:
    """工具调用 JSON 参数的流式碎片。"""
    tool_id: str
    text: str

@dataclass(frozen=True)
class ToolCallComplete:
    """单次工具调用参数已拼接完成并解析为 dict。"""
    tool_id: str
    tool_name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    parse_error: str | None = None  # JSON 解析失败时记录错误，不崩溃

StreamEvent = (
    ThinkingDelta
    | ThinkingComplete
    | TextDelta
    | ToolCallStart
    | ToolCallDelta
    | ToolCallComplete
    | StreamEnd
)
```

---

### 4.2 `assistant/core/tools/base.py`

```python
SKIP_DIRS: frozenset[str] = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".tox", "dist", "build",
})
MAX_OUTPUT_CHARS: int = 30_000
DEFAULT_TOOL_TIMEOUT: float = 30.0
ToolCategory = Literal["read", "write", "command"]

@dataclass(frozen=True)
class ToolResult:
    output: str
    is_error: bool = False

class Tool(ABC):
    name: str
    description: str
    params_model: type[BaseModel]
    category: ToolCategory = "read"
    is_concurrency_safe: bool = False
    should_defer: bool = False  # 预留给 Step 10 MCP 工具延迟加载

    @property
    def is_read_only(self) -> bool:
        return self.category == "read"

    def get_input_schema(self) -> dict[str, Any]:
        schema = self.params_model.model_json_schema()
        schema.pop("title", None)
        return schema

    @abstractmethod
    async def execute(self, params: BaseModel) -> ToolResult:
        raise NotImplementedError
```

---

### 4.3 `assistant/core/tools/registry.py`

1. **`ToolRegistry`**：
   - `register(self, tool: Tool) -> None`：若重名则覆盖（或登记到 `self._tools[tool.name] = tool`）。
   - `get(self, name: str) -> Tool | None`
   - `list_tools(self) -> list[Tool]`
   - `get_schemas(self, protocol: Literal["openai", "anthropic"]) -> list[dict[str, Any]]`：
     - 跳过 `should_defer=True` 的工具（本步 6 个内置工具均为 `False`）；
     - `protocol == "openai"` 返回：
       ```python
       {
           "type": "function",
           "function": {
               "name": tool.name,
               "description": tool.description,
               "parameters": tool.get_input_schema(),
           },
       }
       ```
     - `protocol == "anthropic"` 返回：
       ```python
       {
           "name": tool.name,
           "description": tool.description,
           "input_schema": tool.get_input_schema(),
       }
       ```
   - `async def execute_tool(self, name: str, arguments: dict[str, Any], timeout: float = DEFAULT_TOOL_TIMEOUT) -> ToolResult`：
     1. 找不到工具 → 返回 `ToolResult(output=f"Error: unknown tool '{name}'", is_error=True)`；
     2. 使用 `tool.params_model.model_validate(arguments)` 校验参数；若抛 `ValidationError` → 返回 `ToolResult(output=f"Error: invalid arguments for '{name}': {exc}", is_error=True)`；
     3. 计算实际超时：若校验后的 `params` 带有 `timeout` 属性（如 `run_shell`），取 `min(max(params.timeout, 1), 300)`，否则用入参 `timeout`；
     4. `await asyncio.wait_for(tool.execute(parsed), timeout=effective_timeout)`：
        - 捕获 `asyncio.TimeoutError` → 返回 `ToolResult(output=f"Error: tool '{name}' timed out after {effective_timeout}s", is_error=True)`；
        - 捕获其他 `Exception` → 返回 `ToolResult(output=f"Error executing '{name}': {exc}", is_error=True)`；
     5. 输出长度保护：若 `len(result.output) > MAX_OUTPUT_CHARS`，截断为前 `MAX_OUTPUT_CHARS` 字符并追加 `\n... [truncated, total {total} chars]`。
2. **工厂函数**：`create_default_registry(work_dir: str | Path | None = None) -> ToolRegistry`
   - 注册全部 6 个核心工具；`work_dir`（默认当前目录）传给各工具用于解析相对路径和命令工作目录。

---

### 4.4 六个核心工具规格（`assistant/core/tools/`）

> **统一路径解析辅助规则**：所有接受路径参数的工具在初始化时接收 `work_dir: Path | None = None`（默认 `Path.cwd()`）。若传入相对路径，则基于 `work_dir` 解析（`(self.work_dir / path).resolve()`），绝对路径直接 `.resolve()`。

1. **`read_file`（`read_file.py`）**
   - `name = "read_file"`，`category = "read"`，`is_concurrency_safe = True`
   - 参数：`file_path: str`，`start_line: int = Field(default=1, ge=1)`（1-based 起始行），`limit: int = Field(default=200, ge=1, le=2000)`
   - 行为：
     - 文件不存在或不是普通文件 → `ToolResult(..., is_error=True)`；
     - UTF-8 读取（`errors="replace"` 防编码崩）；
     - 切片 `lines[start_line - 1 : start_line - 1 + limit]`，按 `f"{line_no}\t{line}"` 格式化；
     - 若文件为空返回 `"(empty file)"`；若后面还有未读行，末尾附注提示 `[showing lines X-Y of Z]`。

2. **`write_file`（`write_file.py`）**
   - `name = "write_file"`，`category = "write"`，`is_concurrency_safe = False`
   - 参数：`file_path: str`，`content: str`
   - 行为：自动 `parent.mkdir(parents=True, exist_ok=True)`，以 UTF-8 写入内容，返回 `f"Successfully wrote {len(content)} chars to {params.file_path}"`。

3. **`edit_file`（`edit_file.py`）**
   - `name = "edit_file"`，`category = "write"`，`is_concurrency_safe = False`
   - 参数：`file_path: str`，`old_string: str`（非空），`new_string: str`
   - 行为：
     - 文件不存在 → `ToolResult(output=f"Error: file not found: {params.file_path}", is_error=True)`；
     - `old_string == ""` → `ToolResult(output="Error: old_string must not be empty", is_error=True)`；
     - `old_string == new_string` → `ToolResult(output="Error: new_string is identical to old_string", is_error=True)`；
     - `count = content.count(params.old_string)`：
       - `count == 0` → `ToolResult(output="Error: old_string not found in file. Please read the file and verify exact text/whitespace.", is_error=True)`；
       - `count > 1` → `ToolResult(output=f"Error: old_string found {count} times in file, must be unique. Include more surrounding context.", is_error=True)`；
     - 唯一匹配时执行 `content.replace(params.old_string, params.new_string, 1)` 并写回 UTF-8；
     - 使用标准库 `difflib.unified_diff` 生成简明 diff 摘要返回给模型。

4. **`run_shell`（`run_shell.py`）**
   - `name = "run_shell"`，`category = "command"`，`is_concurrency_safe = False`
   - 参数：`command: str`，`timeout: int = Field(default=30, ge=1, le=300)`
   - 行为：
     - **跨平台执行**：
       - Windows（`sys.platform == "win32"`）：使用 `asyncio.create_subprocess_exec("powershell.exe", "-NoProfile", "-NonInteractive", "-Command", f"[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; {params.command}", ...)`；
       - Linux / macOS：使用 `asyncio.create_subprocess_exec("bash", "-lc", params.command, ...)`；
     - 合并 `stderr=asyncio.subprocess.STDOUT`，`cwd=str(self.work_dir)`；
     - 使用 `asyncio.wait_for(proc.communicate(), timeout=timeout)`；超时时先 `proc.kill()` + `await proc.wait()`，返回 `ToolResult(output=f"Error: command timed out after {timeout}s", is_error=True)`；
     - 解码 `stdout.decode("utf-8", errors="replace")`；
     - 退出码非 0 时，在输出末尾附加 `\n\nExit code: {exit_code}`（仍保留完整输出给模型诊断；注意：只有超时/启动异常将 `is_error` 设为 `True`，普通非零退出码如测试失败可设为 `is_error=False` 并在输出明确标出 `Exit code`，与 `mewcode` 一致，防止模型误以为工具坏了）；输出为空时返回 `"(no output)"`。

5. **`glob`（`glob_tool.py`）**
   - `name = "glob"`，`category = "read"`，`is_concurrency_safe = True`
   - 参数：`pattern: str`，`path: str = "."`，`max_results: int = Field(default=200, ge=1, le=1000)`
   - 行为：
     - 路径不存在或不是目录 → `ToolResult(..., is_error=True)`；
     - 使用 `base.glob(params.pattern)`，过滤非文件与路径中包含 `SKIP_DIRS` 的条目；
     - 按 `mtime` 倒序排列，格式化为 `p.relative_to(base).as_posix()`；
     - 超过 `max_results` 时截断并在末尾提示总命中数；无匹配返回 `"No files matched the pattern."`。

6. **`grep`（`grep_tool.py`）**
   - `name = "grep"`，`category = "read"`，`is_concurrency_safe = True`
   - 参数：`pattern: str`，`path: str = "."`，`include: str = ""`（文件名 glob 过滤，如 `"*.py"`），`max_results: int = Field(default=200, ge=1, le=1000)`
   - 行为：
     - 校验正则表达式，非法正则返回 `ToolResult(output=f"Error: invalid regex: {exc}", is_error=True)`；
     - **同时支持 `path` 为单个文件或目录**：
       - 单文件：直接搜索该文件；
       - 目录：按 `include`（默认 `"**/*"`，若不含 `"**/"` 自动补前缀 `"**/"`）遍历，跳过 `SKIP_DIRS`；
     - 跳过体积 > 2MB 的文件以及包含 `\x00` 字节的二进制文件；
     - 每条命中格式化为 `f"{display_path}:{line_num}:{line}"`（统一 POSIX 路径），达到 `max_results` 即停止遍历并附注截断提示；无匹配返回 `"No matches found."`。

---

### 4.5 `assistant/core/conversation.py` 与 `assistant/core/serialization.py`

1. **`assistant/core/conversation.py`（升级结构化消息）**：
   - 新增数据类（`@dataclass(frozen=True)`）：
     - `ToolUseBlock(tool_use_id: str, tool_name: str, arguments: dict[str, Any])`
     - `ToolResultBlock(tool_use_id: str, tool_name: str, content: str, is_error: bool = False)`
     - `ThinkingBlock(thinking: str, signature: str = "")`
   - `Message` 升级为：
     ```python
     @dataclass(frozen=True)
     class Message:
         role: Literal["user", "assistant"]
         content: str = ""
         thinking: str | None = None
         thinking_blocks: tuple[ThinkingBlock, ...] = ()
         tool_uses: tuple[ToolUseBlock, ...] = ()
         tool_results: tuple[ToolResultBlock, ...] = ()
     ```
   - `ConversationManager` 新增/保持兼容方法：
     - `add_user_message(self, content: str) -> Message`（保持兼容 Step 1）
     - `add_assistant_message(self, content: str, thinking: str | None = None, tool_uses: list[ToolUseBlock] | None = None, thinking_blocks: list[ThinkingBlock] | None = None) -> Message`（向后兼容 Step 1 调用签名！）
     - `add_tool_results_message(self, tool_results: list[ToolResultBlock]) -> Message`（写入一条 `role="user"` 且含 `tool_results` 的消息）
     - `pop_last_if_user(self) -> Message | None`（仅当末尾是普通文本 user 消息、无 `tool_results` 时弹出）
     - `rollback_to(self, count: int) -> None`（将 `self._messages` 截断回 `count`，便于单轮中途失败时完整回滚本轮未完成的 user + tool_use 消息）
     - `to_api_messages(self, protocol: Literal["openai", "anthropic"] = "openai") -> list[dict[str, Any]]`（委托给 `serialization.build_messages(self.get_messages(), protocol)`；保持无参调用兼容 Step 1 测试！）
     - `to_public_history(self) -> list[dict[str, Any]]`：返回给前端渲染，扩展包含可选的 `tool_uses` 和 `tool_results` 列表，**普通纯文本消息仍保留原有 `role` / `content` / `thinking` 字段**（不破坏已有测试断言，或明确：当无工具块时返回 `{"role", "content", "thinking"}`，有工具块时额外附带 `tool_uses` / `tool_results` 字段！）。

2. **`assistant/core/serialization.py`（新建）**：
   - `ensure_tool_pairing(messages: list[Message]) -> list[Message]`：
     - 扫描所有带 `tool_uses` 的 `assistant` 消息，若紧随其后的消息未覆盖其全部 `tool_use_id`，则自动补一条合成的错误 `ToolResultBlock(content="[Tool call interrupted before completion]", is_error=True)`，防止向 API 发送悬空 `tool_use` 导致 400 错误。
   - `build_openai_messages(messages: list[Message]) -> list[dict[str, Any]]`（Chat Completions 格式）：
     - 普通 user / assistant：`{"role": ..., "content": ...}`（若 assistant 带 `thinking_blocks` 或 `thinking`，可按需附带 `reasoning_content`；特别地，**带 `tool_uses` 的 assistant 消息若存在思考内容，必须带上 `reasoning_content` 字段**以兼容 DeepSeek Reasoner 要求！）；
     - 带 `tool_uses` 的 assistant：
       ```python
       {
           "role": "assistant",
           "content": m.content or None,
           "tool_calls": [
               {
                   "id": tu.tool_use_id,
                   "type": "function",
                   "function": {
                       "name": tu.tool_name,
                       "arguments": json.dumps(tu.arguments, ensure_ascii=False),
                   },
               }
               for tu in m.tool_uses
           ],
           # 若有 reasoning_content 则附加
       }
       ```
     - 带 `tool_results` 的 user 消息：展开为一条或多条 `{"role": "tool", "tool_call_id": tr.tool_use_id, "content": tr.content}`。
   - `build_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]`：
     - 带 `tool_uses` 或 `thinking_blocks` 的 assistant：构造 `content` 块数组（依次 `thinking` 块（仅在 `signature` 非空时作为 `{"type": "thinking", "thinking": ..., "signature": ...}`）、非空 `{"type": "text", "text": m.content}`、`{"type": "tool_use", "id": ..., "name": ..., "input": ...}`）；
     - 带 `tool_results` 的 user：构造 `{"role": "user", "content": [{"type": "tool_result", "tool_use_id": ..., "content": ..., "is_error": ...}, ...]}`；
     - 纯文本消息保持 `{"role": m.role, "content": m.content}`。
   - `build_messages(messages: list[Message], protocol: Literal["openai", "anthropic"] = "openai") -> list[dict[str, Any]]`：先经 `ensure_tool_pairing` 再分发。

---

### 4.6 `assistant/core/client.py`（扩展）

1. **`LLMClient.stream_chat` 签名扩展（向后兼容 Step 1）**：
   ```python
   async def stream_chat(
       self,
       messages: list[dict[str, Any]],
       system_prompt: str = "",
       tools: list[dict[str, Any]] | None = None,
   ) -> AsyncIterator[StreamEvent]:
   ```
2. **`OpenAIClient` 升级**：
   - 若 `tools` 非空，在 `chat.completions.create(...)` 中传入 `tools=tools`；
   - 按 `tc.index` 追踪 `active_calls: dict[int, dict[str, str]]`（存 `id`, `name`, `args`, `started`）：
     - 首次见到 `tc.function.name` 且未发过 `ToolCallStart` → `yield ToolCallStart(tool_id=call["id"], tool_name=call["name"])`；
     - 收到 `tc.function.arguments` 碎片 → 拼接并 `yield ToolCallDelta(tool_id=call["id"], text=...)`；
   - 累积 `reasoning_accum`，在流结束或收到 `finish_reason` 时若 `reasoning_accum` 非空则 `yield ThinkingComplete(thinking=reasoning_accum, signature="")`；
   - 在 `finish_reason == "tool_calls"` 或流循环结束后（若 `active_calls` 非空，兼容部分省略 `finish_reason` 的第三方端点），按 `index` 排序依次解析 JSON 并 `yield ToolCallComplete(...)`（若 `json.loads` 失败，不崩溃，`arguments={}` 且填入 `parse_error`）；
   - 最后 `yield StreamEnd(...)`。
3. **`AnthropicClient` 升级**：
   - 若 `tools` 非空，设置 `kwargs["tools"] = tools`；
   - 处理 `content_block_start`：
     - `block.type == "thinking"` → 重置 `thinking_accum`, `thinking_signature`；
     - `block.type == "tool_use"` → 记录 `current_tool_id`, `current_tool_name`, 清空 `json_accum`，`yield ToolCallStart(...)`；
   - 处理 `content_block_delta`：
     - `thinking_delta` → 拼接并 `yield ThinkingDelta`；
     - `signature_delta` → 记录 `thinking_signature`；
     - `text_delta` → `yield TextDelta`；
     - `input_json_delta` → 拼接 `partial_json` 并 `yield ToolCallDelta`；
   - 处理 `content_block_stop`：
     - 若刚结束 thinking 块 → `yield ThinkingComplete(thinking=thinking_accum, signature=thinking_signature)`；
     - 若刚结束 tool_use 块 → 解析 `json_accum`（空串视为 `{}`，解析失败填 `parse_error`）并 `yield ToolCallComplete(...)`；
   - 结束后仍通过 `get_final_message()` 产出 `StreamEnd(...)`。

---

### 4.7 `assistant/server/app.py` 与 `assistant/web/index.html`（单步工具调用）

1. **`create_app` 签名扩展（向后兼容 Step 1）**：
   ```python
   def create_app(
       config: AppConfig | None = None,
       client_factory: Callable[[ProviderConfig], LLMClient] = create_client,
       tool_registry: ToolRegistry | None = None,
   ) -> FastAPI:
   ```
   - `tool_registry` 默认调用 `create_default_registry()`，挂载在 `app.state.tool_registry`。
   - 新增 `GET /api/tools`：返回已注册工具摘要列表 `{"tools": [{"name", "description", "category", "is_read_only"}]}`（便于调试与前端展示）。
2. **`_stream_reply` 升级为单步工具闭环（严格最多 1 轮工具调用，不做多轮循环）**：
   - 记录回合开始前的 `checkpoint = conversation.message_count`；
   - **第一轮调用**：加入 `user` 消息，使用 `conversation.to_api_messages(protocol)` 与 `tools=registry.get_schemas(protocol)` 调用 `llm_client.stream_chat(...)`；
     - 推送 `thinking_delta`、`text_delta`；收到 `ToolCallStart` 推送 `{"type": "tool_call_start", "tool_id": ..., "tool_name": ...}`；收集 `ToolCallComplete` 列表与 `ThinkingComplete` 列表；
   - 若本轮**无工具调用**：行为与 Step 1 完全一致（保存 assistant 消息，发 `done`）；
   - 若本轮**有工具调用**：
     1. 将本轮 assistant 消息（含 `text_buf`、`tool_uses`、`thinking_blocks`）存入 `conversation`；
     2. 依次执行每个工具调用：
        - 先推送 `{"type": "tool_use", "tool_id": ..., "tool_name": ..., "arguments": ...}`；
        - 若 `call.parse_error` 非空，直接构造 `ToolResult(output=f"Error: invalid tool arguments JSON: {call.parse_error}", is_error=True)`；否则 `await registry.execute_tool(call.tool_name, call.arguments)`；
        - 推送 `{"type": "tool_result", "tool_id": ..., "tool_name": ..., "output": result.output, "is_error": result.is_error}`；
     3. 调用 `conversation.add_tool_results_message(result_blocks)` 将结果回灌进对话历史；
     4. **发起第二轮（终结轮）调用**：调用 `llm_client.stream_chat(conversation.to_api_messages(protocol), tools=None)`（显式不传 `tools`，确保模型汇总结果后即停下，不进入连环循环）；
     5. 推送第二轮的 `thinking_delta` / `text_delta`，保存最终 assistant 消息，累加两轮 usage 后发送 `{"type": "done", "usage": ..., "cancelled": false}`；
   - **错误/取消回滚保障**：若中途取消或报错导致历史末尾残留未配对的 `tool_use` 或空回复，若完全未产生有效最终正文且未形成合法配对，安全回滚到 `checkpoint`（或通过 `ensure_tool_pairing` 保证下次对话不崩溃）。
3. **`assistant/web/index.html` 轻量升级**：
   - 监听 `tool_call_start`、`tool_use`、`tool_result` 三类 WebSocket 事件；
   - 在助手消息气泡中渲染紧凑、可折叠的 `<details class="tool-card">` 工具调用卡片：
     - 标题显示工具名 + 状态徽标（执行中 / 成功绿色 / 失败红色）；
     - 展开后显示格式化的 JSON 参数和等宽字体的工具输出结果（带最大高度滚动条，避免刷屏手机屏幕）；
   - `renderHistory()` 刷新页面时也能还原历史中的 `tool_uses` 与 `tool_results` 卡片。

---

## 5. 单元测试与验收标准

全部测试必须通过 `uv run python -m pytest -v`（零警告、无需真实 API Key）：

1. **`tests/test_tools.py`**（覆盖全部 6 个工具 + `ToolRegistry`）：
   - `read_file`：正常读取带行号、`start_line`/`limit` 切片、空文件、文件不存在报错；
   - `write_file`：新建含嵌套父目录的文件、覆写已有文件；
   - `edit_file`：唯一匹配替换成功并返回 diff、0 匹配报错、多次匹配报错、文件不存在报错；
   - `run_shell`：正常命令返回输出（含中文 UTF-8）、非零退出码附带 `Exit code`、超时强制终止并返回 `is_error=True`；
   - `glob`：按模式查找、自动忽略 `.git`/`.venv`、按修改时间倒序、无匹配提示；
   - `grep`：目录正则搜索、单文件搜索、`include` 过滤、自动跳过二进制文件、非法正则报错、`max_results` 截断；
   - `ToolRegistry`：导出 OpenAI 与 Anthropic 两种格式 Schema、未知工具报错、Pydantic 参数校验失败返回结构化错误而非抛异常、超长输出自动截断。
2. **`tests/test_serialization.py`**：
   - OpenAI Chat Completions 序列化（普通对话、带 `tool_calls` + `reasoning_content`、`role: "tool"` 结果）；
   - Anthropic Messages 序列化（`thinking`+`signature`、`tool_use`、`tool_result`）；
   - `ensure_tool_pairing()` 自动补齐悬空 `tool_use` 的中断结果。
3. **`tests/test_client.py`（补充）**：
   - `OpenAIClient` 解析流式多碎片 `delta.tool_calls`（含多个并发 index 的工具调用碎片交错拼接）+ `ThinkingComplete` + JSON 损坏容错；
   - `AnthropicClient` 解析 `content_block_start(tool_use)` + `input_json_delta` 碎片拼接 + `signature_delta` + `content_block_stop`。
4. **`tests/test_server.py`（补充）**：
   - 保持 Step 1 全部测试通过；
   - `GET /api/tools` 返回 6 个内置工具；
   - `WS /ws` 完整单步工具流：FakeLLM 第一轮产出 `ToolCallComplete(read_file)` → 后端真实执行工具（操作 `tmp_path`）→ 推送 `tool_use` & `tool_result` → FakeLLM 第二轮读取到历史中的工具结果并输出最终文本 → `done`，且 `GET /api/history` 可见完整工具记录；
   - 工具执行失败（如读不存在的文件）时，错误结果正常回灌给第二轮 LLM 而不中断 WebSocket。

### 人工联调验收
1. 启动 `uv run python -m assistant.server.app`；
2. 在网页里提问：“帮我列出当前项目根目录有哪些文件，或者读一下 `AGENTS.md` 的前 10 行”；
3. 观察页面出现折叠的 `glob` / `read_file` 工具卡片，执行后模型结合真实文件内容回答并停止（不会无限循环）。

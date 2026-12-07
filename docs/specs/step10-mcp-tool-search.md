# Step 10 Spec：MCP 客户端（stdio + Streamable HTTP）与工具延迟加载（Tool Search）

> 对应蓝图：Phase 2 / Step 10（融合 `docs/references/mewcode-prompts.md` ch07 与 `D:\Coding\mewcode-python` 的 `mcp/`、`tools/impl/tool_search.py` 实现，采用**零新增第三方依赖的原生 JSON-RPC 2.0 异步传输**，并系统修复原版 9 处生产级隐患：`ToolSearch` 在 OpenAI/DeepSeek 协议下因顶层无 `"name"` 键永远不触发 `mark_discovered`、`ToolSearch` 静态写死 `protocol` 无法随 Provider 热切换、`MCPToolWrapper` 单下划线命名与 `/mcp` 双下划线查询不匹配且未清洗非法工具名字符、动态 `create_model` 压扁复杂 JSON Schema 导致参数误杀、所有 MCP 工具硬编码 `category="command"` 忽略 `readOnlyHint`、`ToolRegistry._discovered` 跨会话污染、stdio 吞掉 `stderr` 导致启动报错无诊断信息、缺少 Streamable HTTP SSE/Session-ID 与超时控制、`plan` 模式下已发现的只读延迟工具仍被 `not tool.should_defer` 误滤）
> 内部包名：`assistant`
> 前置文档：`AGENTS.md`、`docs/specs/00-overview.md`、`docs/specs/step02-tools.md`、`docs/specs/step09-commands-skills-hooks.md`

---

## 1. 本步目标与严格边界

### 核心设计理念
1. **原生异步 JSON-RPC 2.0 双传输 MCP 客户端（零新依赖）**：
   - 基于标准库 `asyncio.create_subprocess_exec` 实现 **stdio 传输**（换行分隔 JSON-RPC 2.0 + 异步 `id → Future` 配对 + `stderr` 环形诊断缓冲 + 优雅关闭防僵尸进程）；
   - 基于项目已有 `httpx.AsyncClient` 实现 **Streamable HTTP 传输**（兼容 `application/json` 与 `text/event-stream` SSE 双响应体、`Mcp-Session-Id` 会话头、自定义认证 Header `${VAR}` 展开与超时控制）；
   - 完整执行 MCP 工具协议三步握手：`initialize`（提取服务器 `instructions`）→ `notifications/initialized` → `tools/list`（支持 `nextCursor` 分页）→ `tools/call`。
2. **百级工具延迟加载（Deferred Tool Search，Token 降耗 >= 85%）**：
   - 外部 MCP 工具默认标记 `should_defer = True`，初始请求**绝不**把上百个冗长 JSON Schema 塞进 `tools` 参数；
   - 在动态 `<system-reminder>` 中仅注入极简延迟工具名索引（不破坏 System Prompt 缓存），配合常驻系统只读工具 `tool_search`（支持 `select:<name1>,<name2>` 精确加载与关键词相关度检索），命中后按工具名调用 `registry.mark_discovered(tool.name)`；
   - 下一轮 ReAct 循环 `Agent._active_schemas()` 自动携带新发现工具的完整原始 JSON Schema，实现「索引感知 → 按需搜索 → 动态装载 → 无感调用」闭环，并在会话清空/切换时重置 `_discovered` 避免跨会话泄漏。
3. **容错隔离与最小权限**：
   - 单个 MCP Server 配置错误、进程崩溃或超时**绝不**影响其他 Server 与 Web 服务启动；
   - `MCPToolAdapter` 保留原始 `inputSchema`，遵循 MCP `annotations.readOnlyHint` 谨慎映射 `category`（显式声明只读且非破坏性映射为 `"read"`，否则保守默认 `"command"`，自动接受五层防御权限体系管控）；
   - 任何 API 与 `/mcp` 命令输出**严禁泄露** `env` 环境变量值或 HTTP `headers` 认证凭据。

### In Scope（本步必须实现）
1. **三层 MCP 配置加载与校验（`assistant/core/mcp/config.py`）**：
   - 支持用户级（`~/.assistant/mcp.yaml`）→ 项目级（`.assistant/mcp.yaml`）→ 本地级（`.assistant/mcp.local.yaml`）三层合并，同名 Server 高优先覆盖低优先；
   - 支持 `mcp_servers:` 或 `servers:` 顶层映射；每个 Server 支持 `stdio`（`command` / `args` / `env` / `cwd`）或 `http`（`url` / `headers`）二选一，公共可选字段 `timeout: float = 30.0`、`enabled: bool = True`、`defer_tools: bool = True`；
   - `env` 与 `headers` 的字符串值支持 `${VAR}` 环境变量展开；配置非法时抛 `MCPConfigError`（单 Server 展开缺失或单文件错误不影响服务启动）。
2. **JSON-RPC 2.0 协议与双传输层（`assistant/core/mcp/protocol.py` + `transports.py` + `client.py`）**：
   - `JsonRpcError` / `MCPConnectionError` / `MCPTimeoutError` / `MCPToolDef` / `MCPCallResult` / `MCPServerInfo` 数据模型；
   - `StdioTransport`（跨平台支持 Windows `shutil.which` 解析命令、异步读循环按 `id` 路由响应、保存末尾 20 行 `stderr` 用于报错诊断、关闭时终止并回收子进程）；
   - `StreamableHttpTransport`（`POST` 带 `Accept: application/json, text/event-stream`、`Mcp-Session-Id` 透传、解析 JSON 与 SSE `data:` 帧、支持注入 `httpx.AsyncBaseTransport` 供无网单测、关闭时最佳努力发 `DELETE` 并关闭客户端）；
   - `MCPClient`：封装 `connect()`（`initialize` + `notifications/initialized`）、`list_tools()`（支持 `nextCursor` 分页）、`call_tool(name, arguments)`、`close()`、`is_alive`、`instructions`。
3. **工具适配器与连接管理器（`assistant/core/mcp/adapter.py` + `manager.py`）**：
   - 统一安全命名函数 `make_mcp_tool_name(server_name, tool_name) -> str`（格式 `mcp__{safe_server}__{safe_tool}`，非法字符清洗为 `_`，超 64 字符时截断并附 6 位 SHA-256 短哈希防碰撞）；
   - `MCPToolAdapter(Tool)`：原样透传 `inputSchema`（不压扁嵌套 Schema），宽松接收任意合法 JSON 参数 dict 并校验顶层 `required` 字段，支持解析 `text` / `image` / `resource` 内容块；根据 `annotations.readOnlyHint` 判定 `category`；
   - `MCPManager`：多 Server 生命周期管理、单点失败隔离、`connect_all()`、`register_all_tools(registry)`、`reload(registry)`（卸载旧 `mcp__*` 工具并重连）、`list_server_statuses()`（脱敏状态摘要）、`get_server_instructions()`、`shutdown()`。
4. **ToolRegistry 延迟加载与 `ToolSearchTool`（`assistant/core/tools/registry.py` + `tool_search.py`）**：
   - `ToolRegistry` 新增：`unregister(name)`、`unregister_prefix(prefix)`、`mark_discovered(name)`、`is_discovered(name)`、`reset_discovered()`、`get_deferred_tool_names()`、`find_deferred_tools_by_names(names)`、`search_deferred_tools(query, max_results)`、`format_schema(tool, protocol)`；
   - `get_schemas(protocol)`：当 `tool.should_defer` 为真且**未**在 `_discovered` 中时跳过；一旦 `mark_discovered(tool.name)` 立即包含完整 Schema（同时兼容 OpenAI 与 Anthropic）；
   - `ToolSearchTool`（`name = "tool_search"`，`category = "read"`，`is_concurrency_safe = True`，`should_defer = False`）：
     - 支持 `select:<name1>,<name2>` 精确加载与关键词相关度打分检索（匹配工具名、Server 名、描述与参数名）；
     - 接收 `protocol_getter` 动态按当前 Provider 协议格式化返回 Schema；先按 `tool.name` 标记 `mark_discovered`，彻底修复原版 OpenAI 不生效 Bug；
     - 将 `"tool_search"` 加入 `SYSTEM_EXEMPT_TOOLS`（与 `"load_skill"` 同等系统级只读豁免）。
5. **提示词、Agent、斜杠命令与 FastAPI 集成**：
   - `prompts.py`：`build_runtime_context` 新增可选 `deferred_tools: list[str] | None = None` 与 `mcp_instructions: list[tuple[str, str]] | None = None`（仅非空时渲染极简段落，零破坏既有单测）；
   - `agent.py`：
     - 新增可选 `mcp_instructions: list[tuple[str, str]] | None = None`；
     - `_build_dynamic_reminder` 动态注入尚未发现的延迟工具名列表（`registry.get_deferred_tool_names()`，按字母序紧凑呈现，不放描述与 Schema）；
     - 修复 `plan` 模式过滤逻辑：允许 `tool.is_read_only and (not tool.should_defer or self.registry.is_discovered(tool.name))`；
   - `commands/`：新增内置 `/mcp` 命令（无参查看脱敏 Server 状态与工具清单；`/mcp reload` 重新加载配置并重连；生成中无参放行、`reload` 返回 `409`）；
   - `server/app.py`：
     - `create_app` 新增可选 `mcp_manager: MCPManager | None = None` 与 `mcp_config_path: str | Path | None = None`（默认隔离在 `user_root / "mcp.yaml"`，测试传入 `user_data_dir` 时绝不触碰宿主机 `~/.assistant`）；
     - 自动注册 `ToolSearchTool`；`lifespan` 启动时连接已配置 MCP Server 并注册工具，关闭时 `await mcp_manager.shutdown()`；
     - 会话清空/新建/切换时同步调用 `tool_registry.reset_discovered()`；
     - 新增 `GET /api/mcp`、`POST /api/mcp/reload`；扩展 `GET /api/tools` 补充 `deferred` / `discovered` 字段。
6. **完整单元测试 + 百级工具 Token 降耗量化验证（`tests/test_mcp.py` + 补充 `test_tools.py` / `test_agent.py` / `test_commands.py` / `test_server.py`）**：
   - 真实本地 Python 子进程 stdio MCP Mock Server 端到端测试 + `httpx.MockTransport` Streamable HTTP（JSON + SSE + `Mcp-Session-Id`）测试 + 100 工具延迟加载 Token 降耗 `>= 85%` 自动化验证测试。

### Out of Scope（本步严禁提前实现）
- ❌ MCP Resources / Prompts / Sampling / Roots 等非工具能力（按 ch07 明确不做）
- ❌ MCP Server 后台定时心跳健康检查与自动后台重连守护进程
- ❌ SubAgent 委派、Worktree 隔离与 Deeper Research（留给 **Step 11**）
- ❌ `smail` / `ehall` 接入与 Lab 3 评测闭环（留给 **Phase 3**）
- ❌ 前端新增复杂 MCP 管理弹窗（复用 Step 9 已有的 `/mcp` 斜杠命令补全与系统卡片即可）

---

## 2. 本步允许新建 / 修改的文件清单

### 新建文件
```text
assistant/core/mcp/__init__.py
assistant/core/mcp/config.py
assistant/core/mcp/protocol.py
assistant/core/mcp/transports.py
assistant/core/mcp/client.py
assistant/core/mcp/adapter.py
assistant/core/mcp/manager.py
assistant/core/tools/tool_search.py
tests/test_mcp.py
```

### 修改文件
```text
pyproject.toml
assistant/core/tools/registry.py
assistant/core/skills/parser.py
assistant/core/prompts.py
assistant/core/agent.py
assistant/core/commands/registry.py
assistant/core/commands/builtins.py
assistant/server/app.py
tests/test_tools.py
tests/test_agent.py
tests/test_commands.py
tests/test_server.py
```

*(注：`pyproject.toml` 仅把已在 `dev` 组中的 `httpx>=0.27.0` 提升至 `dependencies`（本地 `.venv` 已安装，无需联网下载新包）；`create_default_registry()` 保持只注册 6 个核心代码工具，确保既有 `test_tools.py`、`test_agent.py` 原有用例零破坏。)*

### 推荐分两批实施（同一份 Spec，保持单批改动清晰可控）
- **Batch 10A（MCP 内核 + 延迟加载 + ToolSearch，16 文件）**：`pyproject.toml`、`assistant/core/mcp/*`、`assistant/core/tools/{registry.py,tool_search.py}`、`assistant/core/skills/parser.py`、`assistant/core/prompts.py`、`assistant/core/agent.py` 及 `tests/{test_mcp.py,test_tools.py,test_agent.py}`；
- **Batch 10B（`/mcp` 命令 + FastAPI 集成，5 文件）**：`assistant/core/commands/{registry.py,builtins.py}`、`assistant/server/app.py` 及 `tests/{test_commands.py,test_server.py}`。

---

## 3. 模块详细设计与接口契约

### 3.1 MCP 配置加载与校验（`assistant/core/mcp/config.py`）

1. **YAML 格式示例（`~/.assistant/mcp.yaml` / `.assistant/mcp.yaml` / `.assistant/mcp.local.yaml`）**：
   ```yaml
   mcp_servers:
     filesystem:
       command: npx
       args: ["-y", "@modelcontextprotocol/server-filesystem", "."]
       env:
         NODE_ENV: production
       timeout: 30
       defer_tools: true
     context7:
       url: "https://mcp.context7.com/mcp"
       headers:
         Authorization: "Bearer ${CONTEXT7_API_KEY}"
       timeout: 30
   ```
   *(顶层键同时兼容 `mcp_servers` 与 `servers`；文件不存在或为空时返回空列表。)*

2. **数据模型与异常**：
   ```python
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
   ```

3. **校验与展开规则**：
   - `command` 与 `url` 必须**互斥且二选一**；同时指定或都未指定抛 `MCPConfigError`；
   - `timeout` 必须是正数（显式排除 `bool`）；
   - `args` 必须是字符串列表；`env` / `headers` 必须是 `str -> str` 映射；
   - 环境变量展开函数 `resolve_env_template(value: str) -> str`：复用 `${VAR_NAME}` 语法（缺省或为空时抛 `MCPConfigError`），**延迟到实际建立连接前展开**（这样单个 Server 缺环境变量只导致该 Server 连接报错，不会把其他合法 Server 一锅端！）；
   - `load_mcp_configs_from_files(user_path, project_path=None, local_path=None) -> list[MCPServerConfig]`：按 `user → project → local` 顺序合并，同名 Server 高优先覆盖低优先。

---

### 3.2 JSON-RPC 2.0 协议与双传输层（`protocol.py` + `transports.py` + `client.py`）

#### 3.2.1 `assistant/core/mcp/protocol.py`
- 常量：`MCP_PROTOCOL_VERSION = "2025-03-26"`、`CLIENT_INFO = {"name": "assistant", "version": "0.1.0"}`；
- 异常层级：
  - `MCPError(Exception)`
  - `MCPConnectionError(MCPError)`
  - `MCPTimeoutError(MCPError)`
  - `JsonRpcError(MCPError)`（含 `code: int`、`message: str`、`data: Any = None`）
- 数据类：
  ```python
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
  ```
- 辅助函数：
  - `build_request(request_id: int, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]`
  - `build_notification(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]`
  - `extract_tool_result_text(result: dict[str, Any]) -> MCPCallResult`：解析 MCP `content` 数组，支持 `type == "text"`（`block["text"]`）、`type == "image"`（`[image: <mimeType>]`）、`type == "resource"`（`resource.text` 或 `[binary resource: <uri>]`），无内容回退 `"(no output)"`，同时尊重 `result.get("isError", False)`。

#### 3.2.2 `assistant/core/mcp/transports.py`
1. **抽象接口 `MCPTransport(ABC)`**：
   - `async def start(self) -> None`
   - `async def send_request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float | None = None) -> Any`
   - `async def send_notification(self, method: str, params: dict[str, Any] | None = None) -> None`
   - `async def close(self) -> None`
   - `@property def is_alive(self) -> bool`
2. **`StdioTransport(MCPTransport)`**：
   - `start()`：
     - 用 `shutil.which(command)` 兼容解析 Windows `.cmd`/`.exe`（找不到则原样传给 `create_subprocess_exec`，失败转为 `MCPConnectionError`）；
     - 合并 `os.environ` 与展开后的 `config.env`；启动 `asyncio.create_subprocess_exec(..., stdin=PIPE, stdout=PIPE, stderr=PIPE, cwd=config.cwd)`；
     - 启动两个受托管后台任务：`_stdout_loop()`（按行解码 UTF-8 JSON，若含 `id` 路由到 `_pending[req_id]` 并按 `error`/`result` 解决 Future；忽略非 JSON 噪声行或服务端通知）与 `_stderr_loop()`（保留最后 20 行到 `collections.deque(maxlen=20)`）；
     - 若 stdout EOF（进程退出），将所有未完成 `_pending` Future 标记为 `MCPConnectionError` 并附带 `stderr` 尾部摘要！
   - `send_request()`：原子递增 `_next_id`，写入单行 `json.dumps(payload) + "\n"` 并 `await stdin.drain()`，用 `asyncio.wait_for(future, timeout=effective_timeout)` 等待，超时移除 `_pending[req_id]` 并抛 `MCPTimeoutError`；
   - `close()`：取消读写任务、关闭 `stdin`、等待进程最多 2 秒后强杀回收、清理 `_pending`。
3. **`StreamableHttpTransport(MCPTransport)`**：
   - 构造支持注入 `http_transport: httpx.AsyncBaseTransport | None = None`（零网络单测关键！）；
   - `start()`：展开 `config.headers` 中的 `${VAR}`，构造 `httpx.AsyncClient(headers=..., timeout=config.timeout, follow_redirects=True, transport=http_transport)`；
   - `send_request()` / `send_notification()`：
     - `POST config.url`，请求头带 `Content-Type: application/json`、`Accept: application/json, text/event-stream`，若已拿到 `_session_id` 则附加 `Mcp-Session-Id: <_session_id>`；
     - 捕获响应头 `Mcp-Session-Id`（不区分大小写）保存供后续请求复用；
     - `send_notification` 收到 `200`/`202`/`204` 均视为成功；
     - `send_request` 根据响应 `Content-Type` 自动分流：
       - `application/json`：解析 JSON，检查 `error`（抛 `JsonRpcError`）或返回 `result`；
       - `text/event-stream`：按 SSE 帧解析 `data:` 行（支持多行 `data:` 拼接），定位匹配 `request_id` 的 JSON-RPC 响应对象并返回其 `result`（或抛 `JsonRpcError`）；
     - `httpx.TimeoutException` 转为 `MCPTimeoutError`，其他网络/非 2xx 错误转为 `MCPConnectionError`；
   - `close()`：若有 `_session_id`，最佳努力发送 `DELETE config.url`（忽略异常），然后 `await client.aclose()`。

#### 3.2.3 `assistant/core/mcp/client.py`
- `MCPClient(config: MCPServerConfig, *, transport: MCPTransport | None = None)`：
  - `async def connect(self) -> MCPServerInfo`：
    1. 启动传输层 `await transport.start()`；
    2. 发送 `initialize`（`protocolVersion: MCP_PROTOCOL_VERSION`, `capabilities: {}`, `clientInfo: CLIENT_INFO`），解析 `serverInfo` 与 `instructions`；
    3. 发送 `notifications/initialized`；
    4. 任一步失败均自动 `await self.close()` 再抛出异常。
  - `async def list_tools(self) -> list[MCPToolDef]`：
    - 循环调用 `tools/list`，若响应包含非空 `nextCursor` 则自动翻页（上限 50 页防死循环）；
    - 解析每个工具的 `name`、`description`、`inputSchema` 以及 `annotations.readOnlyHint` / `annotations.destructiveHint`。
  - `async def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPCallResult`：
    - 调用 `tools/call`，通过 `extract_tool_result_text` 返回结构化结果。
  - `async def close(self) -> None`、属性 `is_alive`、`instructions`、`server_info`。

---

### 3.3 工具适配器与连接管理器（`adapter.py` + `manager.py`）

#### 3.3.1 `assistant/core/mcp/adapter.py`
1. **统一命名规范（`make_mcp_tool_name`）**：
   ```python
   MAX_TOOL_NAME_LEN = 64

   def make_mcp_tool_name(server_name: str, tool_name: str) -> str:
       """生成符合 OpenAI/Anthropic 规范且无碰撞的 MCP 工具名：mcp__<server>__<tool>。"""
   ```
   - 将非 `[A-Za-z0-9_-]` 字符替换为 `_`，首尾清洗；
   - 拼接为 `f"mcp__{safe_server}__{safe_tool}"`；
   - 若长度超过 64，保留前 57 字符 + `"_"` + 6 位 `sha256(f"{server_name}:{tool_name}")[:6]`，保证合法且唯一。
2. **宽松透传参数模型**：
   - `class _MCPPassThroughParams(BaseModel): model_config = ConfigDict(extra="allow")`；
   - 避免动态 `create_model` 压扁嵌套 Schema 导致的误报！
3. **`MCPToolAdapter(Tool)`**：
   - `self.server_name = server_name`、`self.remote_name = tool_def.name`、`self.name = make_mcp_tool_name(server_name, tool_def.name)`；
   - `self.description = f"[MCP:{server_name}] {tool_def.description or tool_def.name}"`；
   - `self.should_defer = defer`（默认 `True`）；
   - `self.category = "read"` 当且仅当 `tool_def.read_only_hint and not tool_def.destructive_hint`，否则 `"command"`；
   - `self.is_concurrency_safe = (self.category == "read")`；
   - `get_input_schema()`：深拷贝返回 `tool_def.input_schema`（若缺少 `"type"`，补 `"type": "object"` 与 `"properties": {}`），完整保留嵌套属性、`enum`、`items`、`required`；
   - `execute(params)`：提取完整 `arguments = params.model_dump()`，校验 `input_schema.get("required", [])` 必填键存在性（缺失返回清晰错误）；调用 `await self._client.call_tool(self.remote_name, arguments)`；若捕获 `MCPError` 返回 `ToolResult(output=f"Error calling MCP tool '{self.name}': {exc}", is_error=True)`，绝不崩掉 Agent Loop。

#### 3.3.2 `assistant/core/mcp/manager.py`
- 数据类：
  - `ServerStatus(name, transport, status: Literal["connected", "error", "disabled"], tool_names: tuple[str, ...], instructions: str = "", error: str = "")`
  - `ConnectResult(tools: list[MCPToolAdapter], servers: list[ServerStatus], errors: list[str])`
- `MCPManager(configs=None, *, client_factory=None)`（`client_factory` 可注入，便于单测 mock）：
  - `load_configs(configs)`；
  - `async def connect_all() -> ConnectResult`：跳过 `enabled=False`（记录 `status="disabled"`），对其余 Server 逐一连接并拉取工具列表；**单个 Server 异常记入 `errors` 与 `status="error"`，绝不中断其他 Server**；
  - `async def register_all_tools(registry: ToolRegistry) -> ConnectResult`：连接后逐一 `registry.register(tool)`；
  - `async def reload(registry: ToolRegistry, configs: Sequence[MCPServerConfig]) -> ConnectResult`：先 `await self.shutdown()`、卸载 `registry.unregister_prefix("mcp__")` 并 `registry.reset_discovered()`，再加载新配置并重新连接注册；
  - `list_server_statuses() -> list[ServerStatus]`（**严格脱敏，不含 `env` / `headers`**）；
  - `get_server_instructions() -> list[tuple[str, str]]`（仅返回非空 `instructions` 的 `(server_name, instructions)`）；
  - `async def shutdown() -> None`：逐一关闭全部客户端并清空连接表。

---

### 3.4 `ToolRegistry` 延迟加载与 `ToolSearchTool`

#### 3.4.1 `assistant/core/tools/registry.py`（向后兼容扩展）
- 新增内部状态 `self._discovered: set[str] = set()`；
- 新增方法：
  - `unregister(name: str) -> bool`：同时从 `_tools` 与 `_discovered` 移除；
  - `unregister_prefix(prefix: str) -> int`：按前缀批量卸载（如 `"mcp__"`），同步清理 `_discovered`；
  - `mark_discovered(name: str) -> None`（仅当 `name in self._tools` 时加入 `_discovered`）；
  - `is_discovered(name: str) -> bool`；
  - `reset_discovered() -> None`：清空 `_discovered`（会话清空/切换时调用）；
  - `get_deferred_tool_names(*, include_discovered: bool = False) -> list[str]`：返回按字母排序的延迟工具名列表（默认仅返回尚未发现的）；
  - `format_schema(tool: Tool, protocol: Literal["openai", "anthropic"]) -> dict[str, Any]`：统一 OpenAI/Anthropic Schema 构造逻辑（复用至 `get_schemas` 与 `ToolSearchTool`）；
  - `find_deferred_tools_by_names(names: Sequence[str]) -> list[Tool]`：精确匹配已注册的延迟工具（同时支持完整名 `mcp__server__tool` 与无歧义短名，按入参去重保序）；
  - `search_deferred_tools(query: str, max_results: int = 5) -> list[Tool]`：
    - 大小写不敏感打分检索：完整子串命中工具名 `+10`、命中描述 `+5`；按空白/下划线/连字符分词，每个词命中工具名 `+3`、命中描述 `+2`、命中参数名 `+1`；
    - 仅返回 `score > 0` 的结果，按 `(score 降序, name 升序)` 截取前 `max_results` 个；
- `get_schemas(protocol)` 更新：
  - `if tool.should_defer and tool.name not in self._discovered: continue`；
  - 其余行为 100% 保持不变（`test_tools.py::test_deferred_tools_are_omitted_from_schemas` 原样通过！）。

#### 3.4.2 `assistant/core/tools/tool_search.py`
```python
class ToolSearchParams(BaseModel):
    query: str = Field(
        description=(
            "Search keywords for deferred tools, or 'select:<name1>[,<name2>...]' "
            "to load specific deferred tools by exact name."
        )
    )
    max_results: int = Field(default=5, ge=1, le=20)


class ToolSearchTool(Tool):
    name = "tool_search"
    description = (
        "Search and load deferred external (MCP) tools on demand. "
        "Use 'select:<tool_name>[,<tool_name>...]' to load known deferred tools directly, "
        "or pass keywords to find relevant tools. Loaded tools become callable on the next turn."
    )
    params_model = ToolSearchParams
    category = "read"
    is_concurrency_safe = True
    should_defer = False
```
- 构造：`ToolSearchTool(registry: ToolRegistry, protocol_getter: Callable[[], Literal["openai", "anthropic"]] | None = None, work_dir=None)`；
- `execute(params)`：
  - 若 `params.query.strip().startswith("select:")`：拆分逗号名列表调用 `registry.find_deferred_tools_by_names(names)`；
  - 否则调用 `registry.search_deferred_tools(params.query, params.max_results)`；
  - 未命中时返回友好提示与当前剩余未发现工具名清单（最多列 30 个，超出附 `... and N more`）；
  - 命中后：
    1. **先遍历 `matched_tools` 逐个调用 `registry.mark_discovered(tool.name)`**（彻底解耦协议结构，修复 OpenAI 不生效 Bug！）；
    2. 调用 `protocol = self.protocol_getter()`（默认 `"openai"`）并格式化 `schemas = [registry.format_schema(t, protocol) for t in matched_tools]`；
    3. 返回 JSON Schema 文本，提示模型下一轮即可直接调用这些工具。

---

### 3.5 `prompts.py`、`agent.py`、`commands/` 与 `server/app.py` 集成

1. **`assistant/core/skills/parser.py`**：
   - `SYSTEM_EXEMPT_TOOLS = frozenset({"load_skill", "tool_search"})`（确保系统级 `tool_search` 不被 inline Skill 白名单误锁）。

2. **`assistant/core/prompts.py`**：
   - `USING_TOOLS_SECTION` 追加一条简洁规则：`- 若任务需要 Deferred Tools 列表中的外部（MCP）工具，先调用 tool_search 按名称或关键词加载，再调用该工具。`；
   - `build_runtime_context(...)` 新增可选关键字参数（默认 `None`，向后兼容）：
     - `mcp_instructions: list[tuple[str, str]] | None = None`（渲染 `## MCP Server Instructions`）；
     - `deferred_tools: list[str] | None = None`（仅列出工具名，每行或逗号紧凑排布，如 `## Deferred Tools (use tool_search to load)`，不含任何描述和参数 Schema！）。

3. **`assistant/core/agent.py`**：
   - `__init__` 新增可选参数 `mcp_instructions: list[tuple[str, str]] | None = None`；
   - `_build_stable_reminder` 传入 `mcp_instructions=self.mcp_instructions`；
   - `_build_dynamic_reminder`：获取 `deferred = self.registry.get_deferred_tool_names()`，若非空则附加极简名称目录 `## Deferred Tools (use tool_search to load)\n` + `", ".join(deferred)`（每轮随 `mark_discovered` 自动收缩，已加载工具自动从待发现清单移除！）；
   - `_active_schemas(mode)` 修复 `plan` 模式过滤条件：
     ```python
     allowed_names = {
         tool.name
         for tool in self.registry.list_tools()
         if tool.is_read_only
         and (not tool.should_defer or self.registry.is_discovered(tool.name))
     }
     ```
   - `_execute_one()` 保持已有安全检查：若工具为延迟工具但尚未 `is_discovered` 就被模型盲猜调用，仍可正常校验或要求先加载——建议允许模型直接调用已注册工具（经过权限系统检查）或在 `plan` 模式严格拦截非只读 MCP 工具。

4. **`assistant/core/commands/`（新增 `/mcp` 命令）**：
   - `CommandController` 协议新增两个异步方法：
     - `async def get_mcp_text(self) -> str: ...`
     - `async def reload_mcp(self) -> str: ...`
   - `BUILTIN_COMMANDS` 新增 `/mcp`（`type=CommandType.LOCAL`、`usage="/mcp [reload]"`）：
     - 无参：调用 `await ctx.controller.get_mcp_text()` 展示各 Server 脱敏状态、工具数与已发现数；
     - `reload`：调用 `await ctx.controller.reload_mcp()` 并 `mark_state_changed()`；
     - 其他参数抛 `CommandError("用法: /mcp [reload]")`。

5. **`assistant/server/app.py`**：
   - `create_app` 新增可选依赖注入参数（默认 `None`，完全向后兼容）：
     - `mcp_manager: MCPManager | None = None`
     - `mcp_config_path: str | Path | None = None`
   - 工具注册：在 `create_app` 中注册 `ToolSearchTool(registry, protocol_getter=_current_protocol, work_dir=project_root)`（若尚未注册）；
   - MCP 配置路径（测试传 `user_data_dir` 时自动隔离宿主机）：
     - `mcp_config_path` 若显式传入则作为用户级配置路径，否则 `user_root / "mcp.yaml"`；
     - 项目级：`project_root / ".assistant" / "mcp.yaml"`；
     - 本地级：`project_root / ".assistant" / "mcp.local.yaml"`；
   - `lifespan` 启动时：
     - 加载三层 MCP 配置（配置错误记入 `app.state.mcp_load_error` 不阻断启动）；
     - 调用 `await app.state.mcp_manager.register_all_tools(app.state.tool_registry)`；
     - 关闭时调用 `await app.state.mcp_manager.shutdown()`；
   - `_reset_runtime_state`（清空/新建/切换会话）增加 `app.state.tool_registry.reset_discovered()`；
   - `_command_allowed_while_generating`：`/mcp` 无参放行，`/mcp reload` 返回 `409`；
   - `_run_agent_turn` 构造 `Agent` 时传入 `mcp_instructions=app.state.mcp_manager.get_server_instructions()`；
   - 新增与扩展 REST 接口：
     - `GET /api/mcp`：返回脱敏 Server 状态列表、`deferred_count`、`discovered_count`、`load_error`；
     - `POST /api/mcp/reload`：生成中返回 `409`，否则重连所有 MCP Server 并返回最新状态与错误汇总；
     - `GET /api/tools`：保留原有字段，补充 `"deferred": tool.should_defer` 与 `"discovered": registry.is_discovered(tool.name)`。

---

## 4. 单元测试与量化验收标准

全部测试必须通过 `uv run python -m pytest -v`（零警告、无需真实 API Key、无需外网、严格隔离在 `tmp_path` 不触碰宿主机 `~/.assistant`）：

1. **`tests/test_mcp.py`**：
   - **配置加载与安全校验**：
     - `user → project → local` 三层合并同 Server 名覆盖；
     - `command` 与 `url` 同时提供或均缺失、非正/布尔 `timeout`、环境变量缺失均抛 `MCPConfigError`；
     - `env` 与 `headers` 中的 `${VAR}` 正确展开，且状态接口绝不泄露密钥；
   - **真实本地子进程 `StdioTransport` + `MCPClient` 端到端测试**：
     - 在 `tmp_path` 写入一个最小 Python JSON-RPC 2.0 MCP Mock Server 脚本（实现 `initialize`、`notifications/initialized`、`tools/list` 含翻页与 `annotations.readOnlyHint`、`tools/call` 含正常与 `isError=True`、并输出 `instructions`）；
     - 用 `sys.executable` 启动真实子进程完成握手、列出工具、调用工具、正常关闭（验证进程彻底退出无残留）；
     - 验证异常退出时报错包含 `stderr` 诊断信息、超时抛 `MCPTimeoutError`；
   - **`StreamableHttpTransport` + `MCPClient` 测试（`httpx.MockTransport`）**：
     - 验证 `application/json` 响应、`text/event-stream` SSE 响应、`Mcp-Session-Id` 会话头捕获与后续透传、自定义 Header `${VAR}` 展开、`DELETE` 关闭与超时转为 `MCPTimeoutError`；
   - **`MCPToolAdapter` 与 `MCPManager`**：
     - `make_mcp_tool_name` 清洗非法字符与超 64 字符短哈希防碰撞；
     - `get_input_schema()` 完整保留嵌套 `properties` / `enum` / `items`；`execute()` 透传嵌套参数并校验必填项；
     - `readOnlyHint: true` 映射为 `category="read"`，默认保守映射为 `category="command"`；
     - `MCPManager` 单个 Server 失败不影响其他 Server 注册，`reload()` 卸载旧 `mcp__*` 工具并重置 `_discovered`；
   - **百级工具延迟加载 Token 降耗量化验证（Resume / 比赛核心指标）**：
     - 注册 100 个逼真参数的延迟 MCP 工具 + 6 个核心工具 + `tool_search`；
     - 对比全量加载（100 工具完整 JSON Schema 估算 Token）与延迟加载（仅 `tool_search` Schema + 动态延迟名称索引 + 按需加载 2 个目标工具 Schema 的估算 Token），**断言 Token 占用降低 `>= 85%`**！
2. **`tests/test_tools.py`（补充）**：
   - `ToolRegistry`：`mark_discovered` / `is_discovered` / `reset_discovered` / `unregister_prefix`、`search_deferred_tools` 打分排序、`find_deferred_tools_by_names`、`get_schemas` 在 OpenAI 与 Anthropic 协议下对已发现延迟工具均生效；
   - `ToolSearchTool`：验证 `select:...` 与关键词检索在 **OpenAI** 与 **Anthropic** 两种协议下均正确调用 `mark_discovered`，且支持 `protocol_getter` 动态切换协议。
3. **`tests/test_agent.py`（补充）**：
   - 端到端两轮 ReAct 闭环：Turn 1 仅暴露核心工具 + `tool_search`（且 `<system-reminder>` 含延迟工具名列表，不含完整 Schema），模型调用 `tool_search(query="select:mcp__demo__ping")` → Turn 2 自动带上 `mcp__demo__ping` 的完整 Schema 并成功调用；
   - `plan` 模式下，通过 `tool_search` 发现的**只读** MCP 工具（`category="read"`）可正常暴露与调用，而写/命令类 MCP 工具仍被拦截。
4. **`tests/test_commands.py` 与 `tests/test_server.py`（补充与适配）**：
   - `test_commands.py`：`/mcp`、`/mcp reload` 及非法参数提示；
   - `test_server.py`：
     - 适配 `test_tools_endpoint_lists_builtin_tools` 与 `test_mode_switch_plan_limits_tools` 包含 `tool_search`；
     - 新增 `GET /api/mcp`、`POST /api/mcp/reload`、`/mcp` 命令与生成中 `/mcp reload` 返回 `409`、清空/切换会话自动重置 `tool_registry.reset_discovered()`、以及注入本地 stdio Mock MCP Server 的端到端 WebSocket 延迟搜索与调用测试。

### 人工联调验收
1. 在项目 `.assistant/mcp.local.yaml` 中配置一个真实 MCP Server（例如本地文件系统 MCP 或远端 Streamable HTTP MCP）；
2. 启动 `uv run python -m assistant.server.app`，在输入框输入 `/mcp` 查看已连接服务器与延迟加载工具数量（确认无密钥泄露）；
3. 向助手提出需要该 MCP 工具的任务，观察助手先调用 `tool_search` 按需加载目标工具，再在下一轮直接调用该 MCP 工具完成任务；
4. 点击「+ 新会话」或输入 `/clear`，确认旧会话已发现的延迟工具自动重置，新会话重新保持轻量化上下文。

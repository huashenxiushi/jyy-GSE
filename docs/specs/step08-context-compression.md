# Step 8 Spec：两层上下文压缩、用量锚定、失败熔断与信息保留

> 对应蓝图：Phase 2 / Step 8（参考 `docs/references/mewcode-prompts.md` ch08 与 `D:\Coding\mewcode-python\mewcode\context\manager.py`，并系统修复了原版 7 处生产级隐患：OpenAI/DeepSeek 缓存 token 双重计数、摘要请求携带工具 schema 与连续 user 消息 400、压缩后 `user-user` 连续、JSONL 重放未跳过 `compact_boundary` 之前记录、回读检测 `startswith` 前缀漏洞、OpenAI schema 恢复附件缺名称、以及不可变 `ToolResultBlock` 就地赋值问题）
> 内部包名：`assistant`
> 前置文档：`AGENTS.md`、`docs/specs/00-overview.md`、`docs/specs/step05a-context-memory-skill.md`

---

## 1. 本步目标与严格边界

### 核心设计理念
1. **Token 大头是工具结果，用户原始消息尽量保留**：压缩优先从大型工具输出下手，绝不在单次工具调用撑爆上下文后束手无策；摘要时保留近期尾部原文，让模型继续看到精确的近期上下文。
2. **两层压缩分工明确**：
   - **Layer 1（轻量预防，无 LLM 调用）**：工具结果写入对话历史**之前**完成单条大结果落盘（`> MAX_OUTPUT_CHARS`）与单批并行结果聚合预算（`> AGGREGATE_CHAR_LIMIT`），替换为 `<persisted-output>` 2KB 预览与文件路径。消息一进入历史即为终态，**保护 Prompt Cache 前缀不反复失效**。
   - **Layer 2（重量兜底，LLM 结构化摘要）**：每次发请求前基于「真实 API 用量锚点 + 增量字符估算」判断是否触达上下文阈值（软阈值留 13K 安全余量走熔断保护，硬阈值留 3K 绕过熔断，支持手动触发）；调 LLM（禁工具）生成带 `<analysis>` 草稿（剥离丢弃）与 9 段固定结构的 `<summary>`，保留近期尾部原文与最近读过的文件/已激活 Skill 快照，并向 JSONL 会话追加一条 `compact_boundary` 记录。
3. **协议严格合规**：摘要请求与压缩后重建的历史都必须严格遵守 **Anthropic 与 DeepSeek/OpenAI 交替角色约束**（绝不产生连续两条 `role: "user"` 消息，也绝不拆散 `tool_use` / `tool_result` 配对）。

### In Scope（本步必须实现）
1. **用量估算与真实 API 锚点（`assistant/core/conversation.py` + `assistant/core/config.py`）**：
   - `estimate_tokens(messages)`（统一字符/token 比率 `3.5`）；
   - `ConversationManager` 增加 `record_usage_anchor(input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens, protocol)`、`current_tokens()`、`replace_history(new_messages)`；
   - **区分协议防双重计数**：`anthropic` 基准为 `input + cache_read + cache_creation + output`；`openai`（含 DeepSeek）的 `prompt_tokens` 已包含 `cached_tokens`，基准为 `input + output`；
   - `ProviderConfig` 新增可选 `context_window: int = 128_000`（`ge=8000`，完全兼容既有 6 字段 `config.yaml`）。
2. **两层上下文压缩引擎（`assistant/core/context/`）**：
   - **Layer 1**：会话级溢写目录 `.assistant/sessions/<session_id>/tool-results/`、安全 `tool_use_id` 文件名清洗、`persist_tool_result`、`make_persisted_preview`（`<persisted-output>` 前 2KB 预览 + 文件路径）、`is_spill_readback`（用 `Path.resolve().relative_to()` 精确防回读死循环）、`apply_tool_result_budget`（返回新 `list[ToolResultBlock]`，兼容 frozen dataclass）；
   - **Layer 2**：`compute_compact_threshold`、`CompactCircuitBreaker`（连续失败 3 次熔断，成功后清零）、`_compute_keep_start_index` + `_align_keep_start_to_tool_pair`（保留约 10K token 或至少 5 条消息，上限 40K，绝不拆散工具调用对）、9 段结构化 `SUMMARY_PROMPT` + `extract_summary`（剥离 `<analysis>` 草稿）、提示过长时按轮次丢弃最旧 20% 最多重试 3 次、`RecoveryState`（最近 5 个读过的文件与已激活 Skill 快照，兼容 OpenAI/Anthropic 两种 tool schema，正文用波浪线围栏防嵌套冲突）、`build_compact_messages`（尾部若以 `user` 开头自动插入简短 `assistant` 衔接消息防连续 `user`）与 `auto_compact`。
3. **工具注册表与 Agent / Session 集成**：
   - `ToolRegistry.execute_tool(..., truncate: bool = True)`：保持默认 `True` 不破坏已有 `test_tools.py`；`Agent` 开启上下文管理时传 `truncate=False`，交由 Layer 1 落盘留全文（落盘失败时回退截断）；
   - `events.py` 新增 `AgentCompactNotification(before_tokens, after_tokens, message, boundary_summary="")`；
   - `session.py` 支持追加与解析 `type: "compact_boundary"` 记录；`Session.load_messages()` 自动定位**最后一条** `compact_boundary`，丢弃其之前的旧记录，展开为 `[摘要消息, (衔接消息), *keep_messages]` 再接续后续新消息（磁盘保留完整原始记录用于审计与回溯）；
   - `agent.py` 接入 `context_window`、`session_dir`、`transcript_path`、`recovery_state`、`compact_breaker`、`enable_context_compression: bool = False`（默认 `False` 兼容旧单测，`create_app` 显式启用），新增 `agent.manual_compact(conversation, focus="")`。
4. **FastAPI 与轻量 Web UI 集成（`assistant/server/app.py` + `assistant/web/index.html`）**：
   - 新增 `POST /api/compact`（可选 `{"focus": "..."}`，支持手动压缩并持久化 `compact_boundary`，生成中返回 `409`）；
   - `GET /api/state` 增加 `context_tokens` 与 `context_window` 字段；
   - WebSocket 透传 `compact` 通知事件；顶栏增加轻量的「压缩上下文」按钮与当前上下文占用展示（如 `12.4K / 128K`）。
5. **完整单元测试与信息保留测试（`tests/test_context.py` + 适配现有测试）**：
   - 覆盖 Layer 1 单条/聚合溢写与回读豁免、UsageAnchor 双协议防重算、Layer 2 双阈值与 3 次熔断、尾部对齐防拆散工具对、`<analysis>` 剥离、提示过长降级重试、JSONL `compact_boundary` 持久化与重启恢复、以及**端到端信息保留测试**（关键文件路径、报错信息、用户纠正偏好在压缩后仍保留在重建上下文中）。

### Out of Scope（本步严禁提前实现）
- ❌ 精确 tokenizer（如 `tiktoken`）；保持零新第三方依赖的字符近似估算 + API 用量锚定
- ❌ 斜杠命令注册中心（`/compact` 命令将在 **Step 9** 直接复用本步的 `manual_compact` 与 `/api/compact`）
- ❌ Hook 生命周期自动化与完整 Skill 执行模式（留给 Step 9）
- ❌ MCP 客户端与 ToolSearch 延迟加载（留给 Step 10）
- ❌ SubAgent / Deeper Research（留给 Step 11）

---

## 2. 本步允许新建 / 修改的文件清单

### 新建文件
```text
assistant/core/context/__init__.py
assistant/core/context/manager.py
tests/test_context.py
```

### 修改文件
```text
assistant/core/config.py
assistant/core/conversation.py
assistant/core/events.py
assistant/core/session.py
assistant/core/tools/registry.py
assistant/core/agent.py
assistant/server/app.py
assistant/web/index.html
tests/test_server.py
```

*(注：无需新增第三方依赖；`tests/test_tools.py`、`tests/test_config.py`、`tests/test_agent.py` 原有用例必须保持零破坏全绿。)*

---

## 3. 模块详细设计与接口契约

### 3.1 `assistant/core/config.py` 与 `assistant/core/conversation.py`

1. **`ProviderConfig` 扩展（`config.py`）**：
   - 新增可选字段：`context_window: int = Field(default=128_000, ge=8000)`；
   - `public_providers()` 透出 `"context_window": provider.context_window`，不暴露任何密钥；
   - 既有 6 字段 `config.yaml` 无需任何修改即可加载。

2. **Token 估算与用量锚点（`conversation.py`）**：
   - 常量：`CHARS_PER_TOKEN = 3.5`；
   - 函数 `estimate_tokens(messages: Sequence[Message]) -> int`：统计 `content`、`thinking`、`thinking_blocks`、`tool_uses`（名称与 JSON 参数）、`tool_results`（内容）总字符数除以 `CHARS_PER_TOKEN` 取整；
   - `ConversationManager` 新增内部锚点字段与方法：
     - `baseline_tokens: int = 0`、`anchor_count: int = 0`；
     - `record_usage_anchor(self, input_tokens: int, output_tokens: int = 0, cache_read_tokens: int = 0, cache_creation_tokens: int = 0, protocol: Literal["openai", "anthropic"] = "openai") -> None`：
       - 若 `protocol == "anthropic"`：`prompt_tokens = input_tokens + cache_read_tokens + cache_creation_tokens`；
       - 若 `protocol == "openai"`：`prompt_tokens = input_tokens`（OpenAI / DeepSeek 的 `prompt_tokens` 已含 `cached_tokens`，避免双重计数）；
       - `self.baseline_tokens = max(0, prompt_tokens + output_tokens)`，`self.anchor_count = len(self._messages)`；
     - `current_tokens(self) -> int`：若 `baseline_tokens <= 0` 或 `anchor_count > len(self._messages)`，退化返回 `estimate_tokens(self._messages)`；否则返回 `baseline_tokens + estimate_tokens(self._messages[anchor_count:])`；
     - `replace_history(self, new_messages: Sequence[Message]) -> None`：替换为新消息列表并重置 `baseline_tokens = 0`、`anchor_count = 0`；
     - `clear()`、`pop_last_if_user()`、`rollback_to()` 时若 `len(self._messages) < anchor_count`，自动重置锚点防错位。

---

### 3.2 两层上下文压缩引擎（`assistant/core/context/manager.py`）

1. **核心常量**：
   ```python
   SINGLE_RESULT_SPILL_CHARS = 50_000       # 单条工具结果落盘阈值（与 MAX_OUTPUT_CHARS 一致）
   AGGREGATE_CHAR_LIMIT = 200_000           # 单轮工具结果聚合字符上限
   PREVIEW_CHARS = 2_000                    # 落盘后留在对话里的预览长度
   SUMMARY_OUTPUT_RESERVE = 20_000          # 为摘要输出预留的 token 空间
   AUTO_COMPACT_SAFETY_MARGIN = 13_000      # 自动软触发安全余量（走熔断）
   MANUAL_COMPACT_SAFETY_MARGIN = 3_000     # 硬触发/手动安全余量（绕过熔断）
   KEEP_RECENT_TOKENS = 10_000              # Layer 2 尾部保留 token 下限
   MIN_KEEP_MESSAGES = 5                    # Layer 2 尾部保留消息条数保底
   KEEP_MAX_TOKENS = 40_000                 # Layer 2 尾部保留硬上限
   MIN_SUMMARIZE_PREFIX_TOKENS = 2_000      # 自动压缩时前缀低于此值不压缩
   RECOVERY_FILE_LIMIT = 5
   RECOVERY_TOKENS_PER_FILE = 5_000
   RECOVERY_SKILLS_BUDGET = 25_000
   RECOVERY_TOKENS_PER_SKILL = 5_000
   PERSISTED_TAG = "<persisted-output>"
   COMPACT_BRIDGE_ACK = "收到，我已了解以上早期对话摘要，将继续基于后续记录协助你。"
   ```

2. **数据结构**：
   ```python
   @dataclass(frozen=True)
   class CompactBoundary:
       summary: str
       keep: tuple[Message, ...]
       summary_content: str   # 实际写入重建历史首条 user 消息的完整正文（含边界提示与恢复附件）

   @dataclass(frozen=True)
   class CompactEvent:
       before_tokens: int
       after_tokens: int
       boundary: CompactBoundary
   ```

3. **Layer 1：大结果落盘与聚合预算**：
   - `spill_dir(sessions_dir: Path, session_id: str = "") -> Path`：返回 `sessions_dir / (safe_sid or "default") / "tool-results"`；
   - `persist_tool_result(tool_use_id: str, content: str, session_dir: Path) -> Path`：
     - 清洗 `tool_use_id`（仅保留 `[A-Za-z0-9_-]`，空时回退 `"tool"`），防止外部 ID 路径穿越；
     - 原子创建 `<safe_id>.txt` 写入 UTF-8 原文（已存在则直接复用路径）；
   - `make_persisted_preview(content: str, file_path: Path) -> str`：生成 `<persisted-output>` 包装的前 `PREVIEW_CHARS` 预览、大小（KB）与完整文件路径，提示可用 `read_file` 分页读取；
   - `is_spill_readback(tool_name: str, arguments: Mapping[str, Any], session_dir: Path, work_dir: Path | None = None) -> bool`：
     - 仅对 `tool_name == "read_file"` 检查 `file_path`；
     - 相对路径按 `work_dir` 解析后再 `.resolve()`，通过 `target.relative_to(session_dir.resolve())` 精确判断是否在溢写目录内（修复 `startswith` 前缀误判）；
   - `spill_single_tool_result(tool_use_id: str, content: str, session_dir: Path, *, exempt: bool = False, threshold: int = SINGLE_RESULT_SPILL_CHARS) -> tuple[str, bool]`：
     - 豁免或未超阈值直接返回 `(content, False)`；
     - 超阈值尝试落盘并返回 `(preview, True)`；若 `OSError` 写盘失败，安全降级截断到 `threshold` 并标注 `[truncated]`，返回 `(truncated, True)`；
   - `apply_tool_result_budget(tool_results: Sequence[ToolResultBlock], session_dir: Path, exempt_ids: set[str] | None = None, *, aggregate_limit: int = AGGREGATE_CHAR_LIMIT) -> list[ToolResultBlock]`：
     - 若总字符数 `<= aggregate_limit`，直接返回 `list(tool_results)`；
     - 否则按 `len(tr.content)` 降序挑选非豁免且 `len > PREVIEW_CHARS` 的结果落盘，并用 `dataclasses.replace(tr, content=preview)` 返回新列表，绝不修改 frozen dataclass。

4. **Layer 2：阈值计算、熔断器、尾部保留、恢复状态与摘要编排**：
   - `compute_compact_threshold(context_window: int, manual: bool = False) -> int`：
     - `effective = max(0, context_window - SUMMARY_OUTPUT_RESERVE)`，减去 `3_000`（`manual=True`）或 `13_000`（`manual=False`）；
   - `CompactCircuitBreaker(max_failures: int = 3)`：`record_failure()`、`record_success()`、`is_open() -> bool`；
   - `RecoveryState`（线程安全 `threading.Lock`）：
     - `record_file_read(path: str, content: str)`、`record_skill_invocation(name: str, body: str)`、`clear()`；
     - `snapshot_files(limit)`、`snapshot_skills()`；
   - `build_recovery_attachment(state: RecoveryState | None, tool_schemas: Sequence[Mapping[str, Any]] | None) -> str`：
     - 渲染最近读过的文件（最多 5 个，每个上限 5K tokens，使用自适应波浪线围栏 `~~~~` 防代码反引号嵌套）、已激活 Skill（总预算 25K / 单个 5K）、当前可用工具清单（**同时兼容 OpenAI `schema["function"]["name"]` 与 Anthropic `schema["name"]`**）；
     - 末尾附明确边界提示：“以上恢复上下文是重建的；需要原文代码、报错或用户原话时，请使用 `read_file` 重新读取，切勿凭摘要猜测细节。”
   - `_compute_keep_start_index(messages: Sequence[Message]) -> int` + `_align_keep_start_to_tool_pair(messages, keep_start) -> int`：
     - 尾部回溯保留至少 `MIN_KEEP_MESSAGES` 条或达到 `KEEP_RECENT_TOKENS`，且不突破 `KEEP_MAX_TOKENS`（但至少保留最后 1 条）；
     - 若 `keep_start` 落在带 `tool_results` 的 `user` 消息上，继续往前退到发起 `tool_uses` 的 `assistant` 消息，绝不产生悬空 `tool_result`。
   - **安全摘要生成（修复 MewCode 连续 user 与携带 tools 隐患）**：
     - `SUMMARY_PROMPT`：明确禁工具、要求先输出 `<analysis>...</analysis>` 思考草稿（解析时剥离丢弃），再输出 `<summary>...</summary>` 包含 9 个固定章节（Primary Request and Intent / Key Technical Concepts / Files and Code Sections / Errors and Fixes / Problem Solving / All User Messages / Pending Tasks / Current Work / Next Step）；若用户手动压缩传了 `focus`，追加优先保留重点指令；
     - `format_messages_for_summary(messages: Sequence[Message]) -> str`：将 `to_summarize` 序列化为清晰的时间序纯文本对话记录（含角色、用户原文、工具名/参数摘要、工具结果节选），作为**单条 `user` 消息**发给 `client.stream_chat([{"role": "user", "content": ...}], system_prompt=SUMMARY_PROMPT, tools=None)`；
     - 捕获 prompt-too-long / context-length 类异常时，按对话轮次组丢弃最旧 20% 消息，最多重试 3 次；其他异常直接计入 `breaker.record_failure()` 并返回错误信息字符串。
   - **协议合规重建（`build_compact_messages`）**：
     - 首条消息：`Message(role="user", content=summary_content)`（含早期摘要、保留近期原文提示、完整 JSONL `transcript_path` 提示与 `recovery` 附件）；
     - 若 `keep_tail` 非空且 `keep_tail[0].role == "user"`，在首条摘要 `user` 消息与 `keep_tail[0]` 之间插入 `Message(role="assistant", content=COMPACT_BRIDGE_ACK)`，确保重建后的历史严格交替 `user → assistant`，同时兼容 DeepSeek Reasoner 与 Anthropic；
   - **`auto_compact(...) -> CompactEvent | str | None`**：
     - 自动模式（`manual=False`）：
       - `current < soft_threshold` → 返回 `None`；
       - `soft_threshold <= current < hard_threshold` 且 `breaker.is_open()` → 返回熔断提示字符串；
       - `current >= hard_threshold` → 绕过熔断强制压缩；
       - 若 `keep_start <= 0` 或前缀估算 `< MIN_SUMMARIZE_PREFIX_TOKENS` → 返回 `None`；
     - 手动模式（`manual=True`）：
       - 绕过阈值与熔断器；
       - 若对话为空或无可摘要前缀（例如仅有 1–2 条极短消息导致 `keep_start == 0`），返回可读提示字符串（如 `"当前对话较短，暂无可压缩的早期历史"`），不视为熔断失败；
     - 压缩成功后调用 `conversation.replace_history(new_messages)`、清理已归档溢写目录 `cleanup_tool_results(session_dir)`、调用 `breaker.record_success()`，返回 `CompactEvent(before_tokens, after_tokens, boundary)`。

---

### 3.3 `ToolRegistry`、`events.py`、`session.py` 与 `Agent` 集成

1. **`assistant/core/tools/registry.py`**：
   - `execute_tool(..., truncate: bool = True)`：仅当 `truncate=True` 时执行原有的 `MAX_OUTPUT_CHARS` 截断；默认 `True` 保持 100% 向后兼容。

2. **`assistant/core/events.py`**：
   - 新增事件类：
     ```python
     @dataclass(frozen=True)
     class AgentCompactNotification:
         before_tokens: int
         after_tokens: int
         message: str
         boundary: Any = None   # CompactBoundary | None
     ```
   - 将其加入 `AgentEvent` 联合类型。

3. **`assistant/core/session.py`**：
   - 支持写入与解析 `type: "compact_boundary"` 记录：
     - `Session.append_compact_boundary(summary: str, keep: Sequence[Message], summary_content: str = "") -> None`：向 JSONL 追加 `{"type": "compact_boundary", "role": "system", "content": {"summary": ..., "summary_content": ..., "keep": [...]}, "ts": ...}`（不删改磁盘上先前的完整日志）；
     - `Session.load_messages()`：顺序读取 JSONL，记录**最后一条** `compact_boundary` 出现的位置：
       - 若存在 `compact_boundary`：跳过该行之前的所有历史记录，将该边界展开为 `[Message(role="user", content=summary_content or fallback), (若 keep[0].role == "user" 则插入 COMPACT_BRIDGE_ACK), *keep]`，再追加该边界之后的新普通消息；
       - 若不存在：与现有行为完全一致；
     - `SessionManager.list_sessions()` 兼容忽略 `compact_boundary` 行，仍正常取首条用户消息作标题（即使首条用户消息已被压缩，它依然保留在 JSONL 开头！）。

4. **`assistant/core/agent.py`**：
   - `__init__` 新增可选参数（全部带默认，向后兼容）：
     - `context_window: int = 128_000`
     - `sessions_dir: str | Path | None = None`
     - `session_id: str = ""`
     - `transcript_path: str = ""`
     - `enable_context_compression: bool = False`
     - `compact_breaker: CompactCircuitBreaker | None = None`
     - `recovery_state: RecoveryState | None = None`
   - 当 `enable_context_compression=True` 时：
     - 工具执行阶段：`execute_tool(..., truncate=False)`；成功执行 `read_file` 后记录到 `recovery_state`（按 `work_dir` 解析路径，跳过 >2MB 或越界文件）；记录激活的 Skill 到 `recovery_state`；
     - 每批工具结果进入 `conversation` 之前：先计算 `exempt_ids`（`is_spill_readback`），再逐条执行 `spill_single_tool_result`，最后整批执行 `apply_tool_result_budget`；
     - 每轮 LLM 响应写入历史后：调用 `conversation.record_usage_anchor(..., protocol=self.protocol)`；
     - 每轮发起 LLM 请求之前：调用 `auto_compact(...)`，若返回 `CompactEvent`，yield `AgentCompactNotification`（上层 `app.py` 负责落盘 `compact_boundary` 并向前端广播），若返回错误/熔断字符串，yield `AgentError`（熔断后不阻断正常对话继续执行！）；
   - 新增公开方法 `async def manual_compact(self, conversation: ConversationManager, *, focus: str = "") -> AgentCompactNotification | AgentError`。

---

### 3.4 FastAPI 与轻量 Web UI 集成

1. **`assistant/server/app.py`**：
   - 维护会话级 `app.state.compact_breaker`、`app.state.recovery_state`（在 `clear()`、`create_session()`、`load_session()` 时重置）；
   - `Agent` 构造时启用 `enable_context_compression=True`，传入 `context_window=provider.context_window`、`sessions_dir=session_manager.sessions_dir`、`session_id=session.session_id`、`transcript_path=str(session.path)`、`compact_breaker`、`recovery_state`；
   - `_run_agent_turn` 处理 `AgentCompactNotification`：落盘 `session.append_compact_boundary(...)`，广播 `{"type": "compact", "before_tokens": ..., "after_tokens": ..., "message": ...}`；
   - `GET /api/state` 增加 `context_tokens: conversation.current_tokens()` 与 `context_window: current_provider.context_window`；
   - 新增 `POST /api/compact`（请求体可选 `{"focus": ""}`）：
     - 若正在生成返回 `409`；
     - 调临时 `Agent.manual_compact(conversation, focus=...)`；
     - 成功时持久化 `compact_boundary`，广播 `compact` 事件，返回 `{"status": "compacted", "before_tokens": ..., "after_tokens": ..., "message": ..., "messages": conversation.to_public_history()}`；
     - 无需压缩或失败时返回 `{"status": "skipped", "message": ...}`（HTTP 200，前端以友好提示展示）。

2. **`assistant/web/index.html`**：
   - 顶栏增加轻量上下文胶囊（如 `1.2K / 128K`）与「压缩」按钮（点击调用 `POST /api/compact`，成功则刷新消息视图并弹出简短状态提示）；
   - WebSocket 收到 `type === "compact"` 时在聊天流插入一条淡灰色系统分割提示条（如 `已压缩上下文：118,200 → 14,500 tokens`）。

---

## 4. 单元测试与信息保留测试（验收标准）

全部测试必须通过 `uv run python -m pytest -v`（零警告、无需真实 API Key）：

1. **`tests/test_context.py`**：
   - **Layer 1 落盘与聚合预算**：
     - 单条超阈值（如测试用 `threshold=500`）落盘至 `tool-results/<safe_id>.txt`，正文变为 `<persisted-output>` 预览且磁盘内容完整；`tool_use_id` 含 `../` 被清洗不逃逸；
     - 批量并行工具结果单条未超但合计超 `aggregate_limit`，优先溢写最大条直至回落限额内，不修改原 frozen dataclass；
     - `is_spill_readback` 正确豁免溢写目录内 `read_file`，且拒绝 `tool-results-evil` 前缀误判；
   - **用量锚点双协议防重算**：
     - `anthropic` 计 `input + cache_read + cache_creation + output`；
     - `openai` 计 `input + output`（绝不重复叠加 `cache_read_tokens`）；
     - 锚定后新增消息按增量估算，`replace_history` 后正确清零；
   - **Layer 2 压缩、熔断与协议合规**：
     - 软触发（13K margin）在连续 3 次摘要失败后熔断；硬触发（3K margin）绕过熔断强制执行；成功后熔断计数归零；
     - `_compute_keep_start_index` + `_align_keep_start_to_tool_pair` 绝不拆散 `tool_use` / `tool_result` 配对；
     - `extract_summary` 正确剥离 `<analysis>` 草稿仅保留 `<summary>`；
     - 摘要调用 `tools=None` 且仅发单条 `user` 消息；遇到 `prompt is too long` 自动丢弃最旧 20% 轮次并重试成功；
     - 压缩后若 `keep_tail[0]` 为 `user`，自动插入 `COMPACT_BRIDGE_ACK`，确保 `build_messages` 对 OpenAI 与 Anthropic 均无连续 `user` 消息；
   - **JSONL `compact_boundary` 持久化与恢复**：
     - 追加 `compact_boundary` 后再追加新消息，`Session.load_messages()` 只重放最后一个 `compact_boundary` 及之后的消息，但原始 JSONL 文件保留全部历史且 `list_sessions()` 仍保留原始首问标题；
   - **信息保留测试（Information Retention Test）**：
     - 构造包含多个关键事实（精确文件路径、报错码 `ERR_4551`、用户纠正偏好“回复不要用感叹号”、以及已读文件内容与激活 Skill）的长对话，触发 `auto_compact` 后，断言重建后的上下文仍完整保留：关键事实摘要、最近读取文件快照、已激活 Skill SOP、以及近期尾部原文。
2. **`tests/test_server.py`（补充）**：
   - `GET /api/state` 包含 `context_tokens` / `context_window`；
   - `POST /api/compact` 端到端触发手动压缩、持久化 `compact_boundary`、返回压缩后历史，且重新 `load_session` 能正确恢复压缩态；
   - 自动压缩触发后 WebSocket 广播 `compact` 事件。

### 人工联调验收
1. 启动 `uv run python -m assistant.server.app`；
2. 进行几轮对话并让助手读取几个文件，观察顶栏实时显示当前上下文 token 用量（如 `3.8K / 128K`）；
3. 点击顶栏 **「压缩」** 按钮，观察聊天流出现压缩分割提示且对话仍记得刚才读过的文件与你的偏好；刷新页面或切换会话再切回，压缩状态完整恢复。

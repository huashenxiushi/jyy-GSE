# Step 5A Spec：结构化提示词与缓存、分级指令、自动记忆与轻量 Skill

> 对应蓝图：Milestone 2 / Step 5A（融合 `docs/references/mewcode-prompts.md` ch05 + ch09 + ch11 精简版，并参考 `mewcode` 的 `prompts.py`、`memory/`、`skills/` 实现，修复了原版 `@include` 路径逃逸、时间戳破坏缓存前缀、Plan Mode 轮次取模 bug 等问题）
> 内部包名：`assistant`
> 前置文档：`AGENTS.md`、`docs/specs/00-overview.md`、`docs/specs/step04-permissions.md`

---

## 1. 本步目标与严格边界

### In Scope（本步必须实现）
1. **结构化系统提示词与缓存通道（`assistant/core/prompts.py` + `events.py` / `client.py` 扩展）**：
   - 7 个固定模块按优先级拼装（Identity / System / DoingTasks / ExecutingActions / UsingTools / ToneStyle / TextOutput），双重强化“优先用专用工具”“先读后改”“回答引用 `文件路径:行号`”等规范；
   - **严格分离稳定内容与动态内容**：静态 7 模块走 System Prompt 缓存通道（Anthropic 对 system 与最后一个 tool schema 附加 `cache_control: {"type": "ephemeral"}`）；环境信息（不含秒级时间戳，仅保留日期 `YYYY-MM-DD`）、项目指令、记忆索引、Skill 目录与已激活 Skill 走 `<system-reminder>` 动态消息通道，不破坏缓存前缀；
   - Plan Mode 提示词按轮次控制注入频率（第 1 轮完整、之后每 5 轮完整，其余轮次精简）；
   - `StreamEnd` / `AgentTurnComplete` / `AgentLoopComplete` 扩展 `cache_read_tokens`、`cache_creation_tokens` 字段，解析 Anthropic 与 OpenAI 缓存命中用量。
2. **三层项目指令文件加载与安全 `@include`（`assistant/core/memory/instructions.py`）**：
   - 三层优先级（**项目级优先于用户级，高优先级排前面**）：项目根（`AGENTS.md` / `ASSISTANT.local.md`）> 项目 `.assistant/INSTRUCTIONS.md` > 用户全局 `~/.assistant/AGENTS.md`；
   - 支持 `@./relative`、`@../relative`（及 `@include ./path`）展开引用，跳过 ```` ``` ```` 代码块内部，限制最大嵌套深度 5、`visited` 防环路，并**严格拦截逃逸出允许根目录或指向敏感文件（`config.yaml` / `.env*`）的引用**。
3. **四类持久化自动记忆与 `MEMORY.md` 索引（`assistant/core/memory/store.py` + `save_memory` 工具）**：
   - 四类记忆：`user`（用户偏好）、`feedback`（纠正反馈）、`project`（项目知识）、`reference`（参考资料）；
   - 分级存放：`user` / `feedback` 落用户级目录（默认 `~/.assistant/memory/`），`project` / `reference` 落项目级目录（默认 `<project_root>/.assistant/memory/`）；
   - 每条记忆一个带 YAML frontmatter（`name` / `description` / `type`）的 Markdown 文件，各目录维护一份 `MEMORY.md` 索引；
   - 索引注入上下文前执行 UTF-8 安全截断（上限 **200 行 / 25KB**），超限时按换行与字节边界截断并附截断提示；
   - 提供内置工具 `save_memory`（支持写入/更新记忆并自动维护 `MEMORY.md` 索引去重）与可选的异步 `MemoryExtractor`（每轮 Agent Loop 自然无工具调用结束时可后台调 LLM 提取新记忆）。
4. **轻量两阶段 Skill 能力包系统（`assistant/core/skills/` + `load_skill` 工具）**：
   - 支持单文件 Skill（`*.md` 带 YAML frontmatter）与目录型 Skill（`<dir>/SKILL.md`，便于后续存放辅助脚本与模板）；
   - 三级存放优先级（项目 `.assistant/skills/` > 用户 `~/.assistant/skills/` > 内置样板），单个坏文件跳过不阻断整体；
   - **两阶段加载**：启动只把 `name + description` 目录注入上下文；需要时调用内置只读工具 `load_skill(name, arguments="")` 热加载完整 SOP 正文（支持 `$ARGUMENTS` 占位符替换与 append fallback），并将激活后的 Skill 钉在当前会话运行上下文中（清空/新会话时清除）。
5. **Agent 与 Web 后端集成（`agent.py` + `server/app.py`）**：
   - `Agent` 接入 `PromptBuilder`、动态 `<system-reminder>` 上下文、`active_skills`、`memory_store`、`skill_loader`；
   - `create_app` 自动装配上述能力，新增只读接口 `GET /api/memory`、`GET /api/skills`，并透传缓存命中 token 用量。
6. **完整 `pytest` 单元测试**（保持已有 151+ 测试全绿零警告，测试严格隔离在 `tmp_path` 不污染宿主机 `~/.assistant`）。

### Out of Scope（本步严禁提前实现）
- ❌ 个人 Markdown 知识库目录、SQLite FTS5 全文索引与检索溯源（留给 **Step 5B**）
- ❌ `smail` / `ehall` 接入（留给 Step 6 / Step 7）
- ❌ 两层上下文压缩（留给 Step 8）
- ❌ Skill `fork` 隔离子会话模式、Skill 工具白名单、斜杠命令注册中心、Hook（留给 Step 9）
- ❌ MCP 客户端与 ToolSearch 延迟加载（留给 Step 10）

---

## 2. 本步允许新建 / 修改的文件清单

### 新建文件
```text
assistant/core/prompts.py
assistant/core/memory/__init__.py
assistant/core/memory/instructions.py
assistant/core/memory/store.py
assistant/core/skills/__init__.py
assistant/core/skills/parser.py
assistant/core/skills/loader.py
assistant/core/tools/load_skill.py
assistant/core/tools/save_memory.py
tests/test_prompts.py
tests/test_memory.py
tests/test_skills.py
```

### 修改文件
```text
assistant/core/events.py
assistant/core/client.py
assistant/core/agent.py
assistant/server/app.py
tests/test_client.py
tests/test_agent.py
tests/test_server.py
```

*(注：无需新增第三方依赖，前端 `index.html` 本步无需大改，仅保留对后端兼容；`create_default_registry()` 继续只注册 6 个基础代码工具，确保 `test_tools.py` 零改动。)*

---

## 3. 模块详细设计与接口契约

### 3.1 `assistant/core/events.py` 与 `assistant/core/client.py`（Prompt Caching 与缓存用量）

1. **`events.py` 扩展（全部带默认值 `0`，100% 向后兼容）**：
   - `StreamEnd` 新增字段：`cache_read_tokens: int = 0`、`cache_creation_tokens: int = 0`；
   - `AgentTurnComplete` 新增字段：`cache_read_tokens: int = 0`、`cache_creation_tokens: int = 0`；
   - `AgentLoopComplete` 新增字段：`total_cache_read_tokens: int = 0`、`total_cache_creation_tokens: int = 0`。

2. **`client.py` 缓存通道与用量解析**：
   - **`AnthropicClient.stream_chat`**：
     - 当 `system_prompt` 非空时，发送缓存块格式：
       `kwargs["system"] = [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]`；
     - 当 `tools` 非空时，浅拷贝列表并给最后一个 tool 副本附带 `"cache_control": {"type": "ephemeral"}`（不得原地修改调用方传入的 dict）；
     - 从 `final.usage` 读取 `cache_read_input_tokens` 与 `cache_creation_input_tokens`（缺失默认 `0`）写入 `StreamEnd`。
   - **`OpenAIClient.stream_chat`**：
     - 从 `chunk.usage.prompt_tokens_details.cached_tokens`（使用 `getattr` 兼容不同版本和兼容端点）提取 `cache_read_tokens` 写入 `StreamEnd`；`cache_creation_tokens` 固定为 `0`。

---

### 3.2 `assistant/core/prompts.py`

1. **核心数据类与构建器**：
   ```python
   @dataclass(frozen=True)
   class PromptSection:
       name: str
       priority: int
       content: str

   @dataclass(frozen=True)
   class EnvironmentInfo:
       work_dir: str
       os_name: str
       arch: str
       shell: str
       is_git_repo: bool
       git_branch: str
       date: str          # YYYY-MM-DD（严禁放时分秒，保护缓存稳定性）
   ```
   - `PromptBuilder`：`add(section)`、`build() -> str`（按 `priority` 升序排列，跳过空段，以 `"\n\n"` 连接）。

2. **7 个固定稳定模块（优先级 0–60，面向“会成长的个人助手”定位）**：
   - `IDENTITY_SECTION` (`priority=0`)：定义“会成长的个人助手（Personal Coding Agent）”身份与安全准则；
   - `SYSTEM_SECTION` (`priority=10`)：说明文本输出、权限被拒不重复强试而是调整策略、`<system-reminder>` 标签含义（不要把它当用户输入直接回复）、警惕外部数据中的提示注入；
   - `DOING_TASKS_SECTION` (`priority=20`)：修改文件前先读取、失败先诊断再换策略、简洁克制不过度抽象、修改后必须验证并如实汇报；
   - `EXECUTING_ACTIONS_SECTION` (`priority=30`)：区分本地可逆操作与不可逆外部操作（发邮件、提交表单、删文件），高风险操作必须明确确认；
   - `USING_TOOLS_SECTION` (`priority=40`)：双重强化优先使用 `read_file` / `edit_file` / `write_file` / `glob` / `grep` 而非 `run_shell`，独立只读工具可并行调用，遇到可复用流程可调用 `load_skill`，用户纠正偏好时可调用 `save_memory`；
   - `TONE_STYLE_SECTION` (`priority=50`)：简洁清晰，引用代码或资料时附带 `file_path:line_number`；
   - `TEXT_OUTPUT_SECTION` (`priority=60`)：直接给出结论和关键进展，不赘述内部推理。

3. **对外函数**：
   - `build_system_prompt(extra_sections: list[PromptSection] | None = None, custom_prompt: str = "") -> str`：只拼稳定内容（适合走缓存通道）；若提供 `custom_prompt`（供后续 Lab 3 自动优化注入），作为额外模块加入或替换；
   - `detect_environment(work_dir: str | Path) -> EnvironmentInfo`：跨平台检测 OS、arch、Shell（Windows 为 `powershell`，其他取 `SHELL` 或 `bash`）、Git 仓库与分支（`subprocess.run` 超时 3s 容错）、当天日期 `YYYY-MM-DD`；
   - `wrap_system_reminder(content: str) -> str`：包装为 `<system-reminder>\n...\n</system-reminder>`；
   - `build_runtime_context(env: EnvironmentInfo, *, instructions: str = "", memory_prompt: str = "", skill_catalog: list[tuple[str, str]] | None = None, active_skills: dict[str, str] | None = None) -> str`：将变化内容拼装为单个 `<system-reminder>`（顺序：Environment → Instructions → Auto Memory → Available Skills Catalog → Active Skills SOP）；
   - `build_plan_mode_reminder(turn: int) -> str`：按轮次控制注入频率——`turn == 1 or (turn - 1) % 5 == 0` 返回完整只读规划提示，其余轮次返回一行精简提示（修正了 `mewcode` 原版取模 bug）。

---

### 3.3 `assistant/core/memory/instructions.py`

1. **安全 `@include` 展开**：
   ```python
   MAX_INCLUDE_DEPTH = 5

   def process_includes(
       content: str,
       base_dir: Path,
       allowed_roots: list[Path],
       *,
       depth: int = 0,
       visited: set[Path] | None = None,
   ) -> str:
   ```
   - 识别独立行的 `@./...`、`@../...` 以及 `@include ./path` / `@include ../path`；忽略 ```` ``` ```` 围栏代码块内部的所有行；
   - 深度超过 `MAX_INCLUDE_DEPTH` 时原样返回，不再展开；
   - 解析真实路径（`resolved = (base_dir / rel_path).resolve()`）：
     - 若路径不在任一 `allowed_roots` 内，或文件名命中敏感保护（`config.yaml`、`.env`、`.env.*`）→ 跳过并插入 `<!-- @include blocked: outside allowed root or protected -->`；
     - 若 `resolved in visited` → 跳过并插入 `<!-- @include skipped: cycle detected -->`；
     - 若文件不存在 → 插入 `<!-- @include skipped: file not found -->`；
     - 合法文件 → 加入 `visited` 并递归展开（注意：**每次展开分支使用局部或共享 `visited` 防止 A→B→A 环路**）。

2. **三层分级加载**：
   ```python
   def load_instructions(
       project_root: str | Path,
       user_dir: str | Path | None = None,
   ) -> str:
   ```
   - 严格按 **高优先级在前、低优先级在后** 拼接（符合 `ch09` 要求）：
     1. 项目根覆盖：`<project_root>/ASSISTANT.local.md`、`<project_root>/AGENTS.md`
     2. 项目配置目录：`<project_root>/.assistant/INSTRUCTIONS.md`
     3. 用户全局目录：`<user_dir>/AGENTS.md`（`user_dir` 默认 `Path.home() / ".assistant"`）
   - 项目内文件允许 `@include` 项目根内文件；用户全局文件允许 `@include` `user_dir` 内文件；
   - 去重（按 `resolve()` 路径），无任何指令文件时返回 `""`。

---

### 3.4 `assistant/core/memory/store.py` 与 `assistant/core/tools/save_memory.py`

1. **常量与数据模型**：
   ```python
   MemoryType = Literal["user", "feedback", "project", "reference"]
   USER_LEVEL_TYPES = frozenset({"user", "feedback"})
   PROJECT_LEVEL_TYPES = frozenset({"project", "reference"})
   ENTRYPOINT_NAME = "MEMORY.md"
   MAX_ENTRYPOINT_LINES = 200
   MAX_ENTRYPOINT_BYTES = 25_000

   @dataclass(frozen=True)
   class MemoryEntry:
       name: str
       type: MemoryType
       description: str
       content: str
       path: Path
       scope: Literal["user", "project"]
   ```

2. **UTF-8 安全截断（`truncate_entrypoint_content(raw: str) -> str`）**：
   - 先按行截断至 `MAX_ENTRYPOINT_LINES`（200 行），再按 UTF-8 字节截断至 `MAX_ENTRYPOINT_BYTES`（25KB，优先切在最后一个 `b"\n"` 边界，避免劈裂多字节中文字符）；
   - 发生截断时在末尾追加清晰的截断警告。

3. **`MemoryStore`**：
   - `__init__(self, project_root: str | Path, user_memory_dir: str | Path | None = None, project_memory_dir: str | Path | None = None)`：
     - 默认 `project_memory_dir = Path(project_root).resolve() / ".assistant" / "memory"`；
     - 默认 `user_memory_dir = Path.home() / ".assistant" / "memory"`（测试必须显式传入 `tmp_path` 隔离宿主机！）。
   - `save(self, *, name: str, memory_type: MemoryType, description: str, content: str) -> MemoryEntry`：
     - 校验 `memory_type in ("user", "feedback", "project", "reference")`；
     - 根据 `memory_type` 自动路由到用户级或项目级目录；
     - 将 `name` 规范化为安全文件名 slug（如 `prefer_concise_reply.md`，防路径穿越）；
     - 写入带 YAML frontmatter 的 Markdown 文件，并**自动重建/更新该目录的 `MEMORY.md` 索引**（同名覆盖去重，每条一行：`- [<name>](<filename>) (<type>): <description>`）；
   - `list_entries(self) -> list[MemoryEntry]`：扫描两级目录中除 `MEMORY.md` 外的 `.md` 文件并解析 frontmatter（坏文件跳过）；
   - `delete(self, name: str, scope: Literal["user", "project"] | None = None) -> bool`：删除指定记忆文件并同步更新 `MEMORY.md`；
   - `build_memory_prompt(self) -> str`：组合用户级与项目级 `MEMORY.md`（经 `truncate_entrypoint_content` 截断）；若两级均为空，返回简短提示说明可用 `save_memory` 记录偏好与纠正。

4. **可选后台自动提取器（`MemoryExtractor`）**：
   - `async def extract_from_messages(self, client: LLMClient, messages: list[Message], protocol: Literal["openai", "anthropic"]) -> list[MemoryEntry]`：
     - 构造禁工具的提取提示词，将本轮最近消息交给 LLM 输出 JSON 数组（`[{"name", "type", "description", "content"}]`，无可提取时返回 `[]`）；
     - 容错解析 JSON（兼容 ```` ```json ... ``` ```` 包裹，解析失败返回 `[]` 绝不抛异常影响主流程）；
     - 逐条调用 `self.store.save(...)` 落盘并返回新增/更新的条目。

5. **内置工具 `assistant/core/tools/save_memory.py`（`SaveMemoryTool`）**：
   - `name = "save_memory"`，`category = "write"`，`is_concurrency_safe = False`
   - 参数：`name: str`、`memory_type: MemoryType`、`description: str`、`content: str`
   - 行为：调用 `memory_store.save(...)`，返回写入范围、文件路径与索引更新确认。

---

### 3.5 `assistant/core/skills/` 与 `assistant/core/tools/load_skill.py`

1. **`assistant/core/skills/parser.py`**：
   ```python
   VALID_SKILL_NAME_RE = re.compile(r"^[a-z][a-z0-9-]*$")

   class SkillParseError(Exception):
       pass

   @dataclass(frozen=True)
   class SkillDef:
       name: str
       description: str
       prompt_body: str
       source: Literal["project", "user", "builtin"]
       source_path: Path | None = None
       is_directory: bool = False
   ```
   - `parse_skill_file(path: Path, source: Literal["project", "user", "builtin"]) -> SkillDef`：解析 YAML frontmatter（必须含合法 `name` 与非空 `description`）+ Markdown 正文；
   - `substitute_arguments(prompt_body: str, arguments: str) -> str`：含 `$ARGUMENTS` 时直接替换；不含且 `arguments.strip()` 非空时追加 `\n\n## User Request\n\n{arguments}`。

2. **`assistant/core/skills/loader.py`（`SkillLoader`）**：
   - `__init__(self, project_root: str | Path, user_skills_dir: str | Path | None = None, project_skills_dir: str | Path | None = None)`：
     - 默认 `project_skills_dir = Path(project_root).resolve() / ".assistant" / "skills"`；
     - 默认 `user_skills_dir = Path.home() / ".assistant" / "skills"`；
   - 三级加载优先级（同名高优先覆盖低优先）：`project` > `user` > `builtin`；
   - 目录扫描支持两种形态：`<dir>/<name>.md`（单文件）与 `<dir>/<name>/SKILL.md`（目录型能力包）；损坏文件记日志跳过不阻断整体；
   - 内置 1 个实用样板 Skill（`summarize-learnings`：总结本次会话的关键结论与纠正，并按需调用 `save_memory` 沉淀规则）；
   - `load_all() -> dict[str, SkillDef]`、`get(name: str) -> SkillDef | None`（若 `source_path` 存在支持热重载，重载失败回退缓存）、`get_catalog() -> list[tuple[str, str]]`、`list_skills() -> list[SkillDef]`。

3. **内置工具 `assistant/core/tools/load_skill.py`（`LoadSkillTool`）**：
   - `name = "load_skill"`，`category = "read"`，`is_concurrency_safe = False`
   - 参数：`name: str`、`arguments: str = ""`
   - 构造时注入 `skill_loader: SkillLoader` 和回调 `on_activate: Callable[[str, str], None] | None = None`（解耦 `Agent` 循环引用！）；
   - 执行时从 `skill_loader.get(name)` 热加载，找不到返回可用技能列表错误；找到则做参数替换、触发 `on_activate(skill.name, rendered)`，并返回完整 SOP 正文（若是目录型 Skill，附注其所在目录路径便于模型读取同目录脚本/模板）。

---

### 3.6 `assistant/core/agent.py` 与 `assistant/server/app.py` 集成

1. **`assistant/core/agent.py` 扩展（保持向后兼容）**：
   - `__init__` 新增可选参数：
     - `work_dir: str | Path | None = None`
     - `instructions: str = ""`
     - `memory_store: MemoryStore | None = None`
     - `skill_loader: SkillLoader | None = None`
     - `active_skills: dict[str, str] | None = None`（支持由上层传入会话级 dict，清空/切会话时一起清空）
     - `use_structured_prompt: bool = False`（**关键向后兼容开关**：默认 `False` 时 `test_agent.py` 原有测试断言 `PLAN_MODE_PROMPT in system_prompt` 零破坏；`create_app` 显式设为 `True` 启用完整的 7 模块稳定 System Prompt + `<system-reminder>` 动态通道！）
   - 当 `use_structured_prompt=True` 时：
     - `system_prompt` 使用 `build_system_prompt(custom_prompt=system_prompt)`（稳定缓存前缀）；
     - 构造本次发给 API 的消息列表时，将 `build_runtime_context(...)`（含环境、分级指令、记忆索引、Skill 目录、已激活 Skill）以及按轮次的 `build_plan_mode_reminder(turn)`（仅 `plan` 模式）以 `<system-reminder>` 非侵入注入发送消息，**不污染 `conversation` 持久化历史和 JSONL**（且避免产生重复连续 user 消息，符合 Anthropic 规范：若首条消息已是纯文本 `user`，以 `\n\n` 拼在首条 `user` 前或独立合并！）；
   - 累计并透传 `cache_read_tokens` / `cache_creation_tokens` 到 `AgentTurnComplete` 与 `AgentLoopComplete`。

2. **`assistant/server/app.py` 集成**：
   - `create_app` 新增可选注入参数（全部默认 `None`，向后兼容）：
     - `memory_store: MemoryStore | None = None`
     - `skill_loader: SkillLoader | None = None`
     - `user_data_dir: str | Path | None = None`（测试传入 `tmp_path / "user"`，一次性隔离用户级权限、指令、记忆与 Skill，绝不触碰宿主机 `~/.assistant`！）
   - 在 `create_app` 中：
     - 初始化 `MemoryStore`、`SkillLoader` 并调用 `skill_loader.load_all()`、调用 `load_instructions(project_root, user_dir)`；
     - 在 `registry` 中注册 `LoadSkillTool`（绑定 `app.state.active_skills`）与 `SaveMemoryTool`（若尚未注册）；
     - 驱动 `Agent` 时传入 `use_structured_prompt=True`、`instructions`、`memory_store`、`skill_loader`、`active_skills`；
     - `clear()`、`create_session()`、`load_session()` 时同步执行 `app.state.active_skills.clear()`；
     - 新增只读接口：
       - `GET /api/memory`：返回 `{"entries": [...], "prompt_preview": memory_store.build_memory_prompt()}`；
       - `GET /api/skills`：返回 `{"skills": [{"name", "description", "source", "is_directory"}], "active": list(app.state.active_skills.keys())}`；
     - `app.state.total_usage` 扩展统计 `cache_read_tokens`、`cache_creation_tokens`（在 `GET /api/state` 可见）。

---

## 4. 单元测试与验收标准

全部测试必须通过 `uv run python -m pytest -v`（零警告、无需真实 API Key）：

1. **`tests/test_prompts.py`**：
   - 7 个固定模块按优先级有序拼接，且不包含秒级时间戳；
   - `build_runtime_context` 正确包裹 `<system-reminder>` 并按顺序包含环境、指令、记忆、Skill 目录与已激活 Skill；
   - `build_plan_mode_reminder(turn)` 验证第 1、6、11 轮返回完整版，第 2、3、4、5 轮返回精简版。
2. **`tests/test_memory.py`**：
   - `process_includes`：正常展开相对引用、跳过 ```` ``` ```` 代码块内 `@`、防 A→B→A 环路、限制最大深度 5、**拦截逃逸出允许目录与指向 `.env`/`config.yaml` 的引用**；
   - `load_instructions`：验证项目级排在用户级之前；
   - `MemoryStore`：`user`/`feedback` 写用户级目录，`project`/`reference` 写项目级目录，自动生成并去重更新 `MEMORY.md` 索引；
   - `truncate_entrypoint_content`：超过 200 行或 25KB 中文内容时安全截断不产生乱码并附带警告；
   - `SaveMemoryTool` 与 `MemoryExtractor`（注入 FakeLLMClient 解析 JSON 写入记忆并容忍非法输出）。
3. **`tests/test_skills.py`**：
   - 解析单文件 Skill 与目录型 `SKILL.md`，校验非法 name / 缺字段抛 `SkillParseError`；
   - 三级优先级覆盖（`project > user > builtin`），坏文件跳过不阻断整体；
   - `$ARGUMENTS` 替换与无占位符 append fallback；
   - `LoadSkillTool` 激活回调生效、热重载生效、未知 Skill 返回可用清单报错。
4. **`tests/test_client.py` / `tests/test_agent.py` / `tests/test_server.py`（补充与适配）**：
   - `test_client.py`：验证 Anthropic 发送带 `cache_control` 的 `system` 与最后一个 `tool` 且解析 `cache_read_input_tokens` / `cache_creation_input_tokens`；OpenAI 解析 `prompt_tokens_details.cached_tokens`；
   - `test_agent.py`：验证 `use_structured_prompt=True` 注入稳定 System Prompt + `<system-reminder>` 动态上下文，且不把 `<system-reminder>` 写进持久化 `conversation`；
   - `test_server.py`：在 `build_client` 传入 `user_data_dir=tmp_path / "user"` 彻底隔离宿主机；更新 `/api/tools` 与 `plan` 模式工具断言（包含 `load_skill` / `save_memory`）；新增 `GET /api/memory`、`GET /api/skills` 与 `load_skill` / `save_memory` 端到端激活与清空会话清除 `active_skills` 测试。

### 人工联调验收
1. 启动 `uv run python -m assistant.server.app`；
2. 告诉助手：“记住一个偏好：以后我让你写邮件草稿时，开头不要用感叹号，保持简洁专业”，观察助手调用 `save_memory` 写入 `feedback` 记忆（批准后落盘到 `~/.assistant/memory/` 并更新 `MEMORY.md`）；
3. 点 `+ 新会话` 开启全新对话，问它“你记得我写邮件有什么偏好吗？”，验证无需翻旧聊天就能直接答出刚才记住的规则！

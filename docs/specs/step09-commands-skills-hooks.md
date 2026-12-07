# Step 9 Spec：斜杠命令注册与分发、完整 Skill 执行模式与 Hook 生命周期自动化

> 对应蓝图：Phase 2 / Step 9（融合 `docs/references/mewcode-prompts.md` ch10 + ch11 + ch12 与 `D:\Coding\mewcode-python` 的 `commands/`、`skills/`、`hooks/` 实现，并系统修复原版 9 处生产级隐患：Skill 快捷命令模块级全局状态污染、Rich 富文本转义泄漏、Skill 缺少 `allowed_tools` 白名单校验与动态收窄、`fork` 模式传 `permission_checker=None` 绕过五层安全防线、`fork` 上下文构造产生连续 `user` 消息导致 400、`fork` 递归自调用死循环、Hook 条件解析遇到值内运算符错乱、Hook 命令在 Windows 走 `cmd.exe`/GBK 乱码、Hook HTTP 动作阻塞 `urllib` 且忽略超时及后台任务未托管泄漏）
> 内部包名：`assistant`
> 前置文档：`AGENTS.md`、`docs/specs/00-overview.md`、`docs/specs/step05a-context-memory-skill.md`、`docs/specs/step08-context-compression.md`

---

## 1. 本步目标与严格边界

### 核心设计理念
1. **确定性操作绕过 LLM（Slash Commands）**：以 `/` 开头的指令在用户输入入口分流，本地/状态类操作直接确定性执行（零 Token 消耗、毫秒级响应），提示词类与 Skill 快捷命令统一收敛到标准分发链路；核心引擎层不绑定任何具体 UI 框架，通过 `CommandController` 协议与 FastAPI/Web 层解耦。
2. **完整 Skill 能力包与最小权限执行（Full Skills）**：在 Step 5A 两阶段热加载的基础上，补齐 `mode: inline | fork` 双执行模式、`context: full | recent | none` 上下文策略、`allowed_tools` 工具白名单（启动强校验 + 运行期交集收窄 + 系统级 `load_skill` 豁免）、可选 `model` 覆盖、内置样板（`summarize-learnings` / `commit` / `review` / `test`），以及自动注册为 `/skill-name` 斜杠短命令。
3. **声明式生命周期自动化（Hooks）**：用 `event + if + action` 三要素在会话、轮次、消息、工具与系统级生命周期节点挂载自动化动作；`pre_tool_use` 支持参数级拦截并把拒绝原因作为工具错误反馈给模型调整策略；Hook 自身失败仅记日志与轻提示，绝不中断 Agent 主循环。

### In Scope（本步必须实现）
1. **斜杠命令系统（`assistant/core/commands/`）**：
   - `CommandRegistry`：管理 `Command(name, description, type, handler, aliases, usage, arg_prompt, hidden, source)`，统一小写化，**注册期立即检测名称与别名冲突并抛 `ValueError`**；提供 `unregister()`、`replace_by_source()` 支持 Skill/自定义命令安全热更新（零模块级全局变量）；
   - `parse_command(text)`：识别 `/` 前缀、大小写不敏感、拆分命令名与参数、空输入早返回；
   - `complete_commands(registry, prefix, limit=8)`：按名称与别名匹配非隐藏命令，返回纯文本结构化 `CommandSuggestion`（不含任何终端 Rich 标记）；
   - `load_user_commands(project_root, user_dir)`：从 `~/.assistant/commands/` 与 `<project_root>/.assistant/commands/` 加载自定义 Markdown 命令（项目覆盖用户；支持可选 frontmatter `description` / `aliases` / `argument-hint`；子目录映射为冒号命名空间如 `git/log.md → git:log`）；
   - `CommandController` 异步协议 + 内置 11 个核心命令：`/help`、`/compact`、`/clear`、`/plan`、`/do`、`/session`、`/memory`、`/permission`、`/status`、`/skills`、`/hooks`；同时由内置 Skill 自动注册 `/summarize-learnings`、`/commit`、`/review`、`/test` 等短命令；
   - 未命中命令返回可读提示并引导输入 `/help`。
2. **完整 Skill 执行模式与工具白名单（`assistant/core/skills/` + `load_skill.py`）**：
   - `SkillDef` 向后兼容扩展：`mode: Literal["inline", "fork"] = "inline"`、`context: Literal["full", "recent", "none"] = "full"`（同时兼容外部生态 `context: fork` 自动归一化为 `mode="fork", context="full"`）、`allowed_tools: tuple[str, ...] = ()`（兼容 YAML `allowed_tools` 与 `allowed-tools`）、`model: str | None = None`；
   - `SkillValidationError` + `validate_skill_tools(skills, registry)`：校验所有 Skill 声明的 `allowed_tools` 均存在于 `ToolRegistry`，**不存在时立刻报错**；
   - `SkillLoader`：新增 `needs_reload()`（目录 mtime 检测）、`reload()`、内置 `commit` / `review`（默认 `mode="fork"` + 只读白名单）/ `test` 三个样板 Skill（保留既有 `summarize-learnings`），且不破坏 Step 5A 既有单测；
   - `SkillExecutor`（`assistant/core/skills/executor.py`）：
     - `execute_inline(skill, args)`：替换参数、写入 `active_skills`、记录 `recovery_state`；
     - `execute_fork(skill, args, conversation, ...)`：在隔离 `ConversationManager` 与受控子 `Agent` 中执行并返回 `SkillForkResult`——严格遵守**无连续 `user` 消息**、**剔除 `load_skill` 防递归死循环**、**强制保留五层安全防线（绝不传 `permission_checker=None`，命中 `ask` 时自动拒绝并说明原因）**、支持 `allowed_tools` 白名单收窄与可选 `model`（Provider 名）切换及连接回收；
   - `LoadSkillTool`：注入可选 `skill_executor` 与 `conversation_getter` 后，模型调用 `load_skill` 加载 `mode: fork` 的 Skill 时直接走 `execute_fork` 并只把最终摘要回流给主对话（不污染 `active_skills`）；未注入时回退 `inline` 保持向后兼容；
   - `Agent`：每轮循环动态计算 `active_schemas`（修复原循环外一次性计算的限制），当存在带 `allowed_tools` 的已激活 Skill 时取交集收窄可用工具，**系统级 `load_skill` 永远豁免保留**，并在 `_execute_one` 执行期同步兜底校验白名单。
3. **Hook 生命周期自动化引擎（`assistant/core/hooks/`）**：
   - `LifecycleEvent` 枚举：覆盖会话级（`session_start`、`session_end`）、轮次级（`turn_start`、`turn_end`）、消息级（`pre_send`、`post_receive`）、工具级（`pre_tool_use`、`post_tool_use`）、系统级（`startup`、`shutdown`、`error`、`compact`、`permission_request`）；
   - `conditions.py`：复用权限规则 `fnmatch.fnmatchcase` glob 语法与 `extract_target`，支持 `==`、`!=`、`=~`（正则）、`~=`（glob）四种运算符及 `&&` / `||` 二选一逻辑组合（混用报 `ConditionParseError`）；采用正则先锚定字段再匹配运算符，修复值内含运算符的解析错乱；
   - `models.py` + `executors.py`：支持四种动作 `command`（跨平台 PowerShell/bash + UTF-8 输出 + `cwd` + `ASSISTANT_HOOK_*` 环境变量 + 超时强杀）、`prompt`（注入动态 `<system-reminder>`）、`http`（原生异步 `httpx.AsyncClient` + 尊重 `action.timeout`）、`agent`（占位 stub，等 Step 11 SubAgent 对接）；
   - `loader.py`：从三层 YAML（用户级 `~/.assistant/hooks.yaml` → 项目级 `.assistant/hooks.yaml` → 本地级 `.assistant/hooks.local.yaml`）合并加载（同 `id` 高优先覆盖低优先），集中强校验（`reject=True` 仅允许 `pre_tool_use`、`async=True` 禁止 `pre_tool_use`、非法事件/动作/缺必填字段/非法条件/非正超时均抛 `HookConfigError`）；
   - `engine.py`：`HookEngine` 负责条件匹配、`once` 内存去重、同步/受托管后台异步执行（追踪 `_background_tasks` 并在 `aclose()` 清理）、`run_pre_tool_hooks` 拦截返回 `ToolRejectedError`、队列收集 `prompt` 注入消息与 `HookNotification`，且任何 Hook 自身异常只记日志绝不崩溃主流程。
4. **Agent、FastAPI 与轻量 Web UI 集成**：
   - `events.py` 新增 `AgentHookNotification` 事件并加入 `AgentEvent`；
   - `agent.py` 接入可选 `hook_engine`、每轮动态计算白名单工具与注入 Hook `prompt` 提醒、在工具执行前后触发 `pre_tool_use` / `post_tool_use`（含并发只读批次全覆盖）；
   - `server/app.py`：
     - 装配 `CommandRegistry`（内置 + 用户自定义 + Skill 短命令）、`SkillExecutor`、`HookEngine`（全部支持 `create_app` 可选注入，且自动隔离在 `user_data_dir` 内）；
     - 新增 `GET /api/commands`、`POST /api/command`、`GET /api/hooks`；扩展 `GET /api/skills` 返回 `mode`、`context`、`allowed_tools`、`model`；
     - WebSocket `chat` 入口自动分流 `/` 斜杠命令，并广播 `command_result` 与 `hook_notification` 事件；
   - `web/index.html`：
     - 输入框输入 `/` 时弹出轻量斜杠命令补全浮层（支持键盘上下/Tab/Enter 与点击选择，展示名称、说明与来源徽章）；
     - 聊天流支持渲染系统命令输出卡片（不污染 LLM 对话历史）与紧凑 Hook 通知条；命令触发模式/会话/清空/压缩变化时自动同步顶栏状态。
5. **完整单元测试（`tests/test_commands.py`、`tests/test_hooks.py` + 补充 `test_skills.py` / `test_agent.py` / `test_server.py`）**：
   - 无需真实 API Key、全隔离于 `tmp_path`，既有全部单测保持零破坏全绿。

### Out of Scope（本步严禁提前实现）
- ❌ MCP 客户端、`/mcp` 命令与 Tool Search 延迟加载（留给 **Step 10**）
- ❌ SubAgent 委派、Worktree 隔离、`/worktree` 命令、Deeper Research，以及 Hook `agent` 动作的真实子 Agent 执行（留给 **Step 11**）
- ❌ Skill 市场远程安装（`install_skill`）、版本管理或团队同步
- ❌ Hook `once` 状态的跨进程持久化、Hook 显式优先级字段
- ❌ `smail` / `ehall` 业务集成（留给 **Step 6 / Step 7**）

---

## 2. 本步允许新建 / 修改的文件清单

### 新建文件
```text
assistant/core/commands/__init__.py
assistant/core/commands/registry.py
assistant/core/commands/parser.py
assistant/core/commands/loader.py
assistant/core/commands/builtins.py
assistant/core/skills/executor.py
assistant/core/hooks/__init__.py
assistant/core/hooks/events.py
assistant/core/hooks/conditions.py
assistant/core/hooks/models.py
assistant/core/hooks/executors.py
assistant/core/hooks/loader.py
assistant/core/hooks/engine.py
tests/test_commands.py
tests/test_hooks.py
```

### 修改文件
```text
assistant/core/events.py
assistant/core/skills/__init__.py
assistant/core/skills/parser.py
assistant/core/skills/loader.py
assistant/core/tools/load_skill.py
assistant/core/agent.py
assistant/server/app.py
assistant/web/index.html
tests/test_skills.py
tests/test_agent.py
tests/test_server.py
```

*(注：无需新增任何第三方依赖，`httpx`、`pyyaml`、`pydantic`、`fastapi` 均已在 `pyproject.toml` 中；严禁改动无关模块，且 `test_tools.py`、`test_config.py`、`test_context.py`、`test_knowledge.py`、`test_permissions.py` 等既有测试必须零改动全绿。)*

### 推荐分两批实施（同一份 Spec，降低单次改动风险）
- **Batch 9A（核心引擎层，17 文件）**：`assistant/core/hooks/*`、`assistant/core/skills/{__init__,parser,loader,executor}.py`、`assistant/core/tools/load_skill.py`、`assistant/core/events.py`、`assistant/core/agent.py` 及 `tests/{test_hooks,test_skills,test_agent}.py`；
- **Batch 9B（命令分发与 Web 层，9 文件）**：`assistant/core/commands/*`、`assistant/server/app.py`、`assistant/web/index.html` 及 `tests/{test_commands,test_server}.py`。

---

## 3. 模块详细设计与接口契约

### 3.1 斜杠命令系统（`assistant/core/commands/`）

#### 3.1.1 `assistant/core/commands/registry.py`
1. **数据模型与协议**：
   ```python
   class CommandType(str, Enum):
       LOCAL = "local"         # 纯本地查询/操作，不影响对话或 UI 状态
       LOCAL_UI = "local_ui"   # 影响前端状态（切模式、清屏、换会话、手动压缩）
       PROMPT = "prompt"       # 展开预设提示词或激活 Skill 并送入 Agent 执行

   CommandSource = Literal["builtin", "user", "skill"]

   @dataclass(frozen=True)
   class CommandSuggestion:
       name: str
       description: str
       usage: str
       arg_prompt: str
       type: CommandType
       source: CommandSource
       aliases: tuple[str, ...] = ()

   @dataclass
   class CommandResult:
       handled: bool = True
       command_id: str = field(default_factory=lambda: uuid.uuid4().hex)
       command_name: str = ""
       system_messages: list[str] = field(default_factory=list)
       state_changed: bool = False
       prompt_started: bool = False
       dispatched_prompt: str = ""
       fork_result: str | None = None
       is_error: bool = False
   ```
2. **UI 无关控制协议（`CommandController`）**：
   - `assistant/core/commands/` 禁止依赖 FastAPI 或 WebSocket，所有操作通过异步 `CommandController` 协议完成：
     ```python
     class CommandController(Protocol):
         async def emit_system_message(self, text: str) -> None: ...
         async def send_user_message(self, text: str) -> None: ...
         async def set_mode(self, mode: AgentMode) -> None: ...
         async def clear_session(self) -> None: ...
         async def compact_context(self, focus: str = "") -> str: ...
         async def list_sessions_text(self) -> str: ...
         async def create_new_session(self) -> str: ...
         async def load_session_by_id(self, session_id: str) -> str: ...
         async def get_status_text(self) -> str: ...
         async def get_memory_text(self) -> str: ...
         async def get_permissions_text(self) -> str: ...
         async def reload_skills(self) -> str: ...
         async def reload_hooks(self) -> str: ...
         async def run_fork_skill(self, skill: SkillDef, args: str) -> str: ...
         def mark_state_changed(self) -> None: ...
     ```
   - `CommandContext` 包含：`args: str`、`registry: CommandRegistry`、`controller: CommandController`、`skill_loader: SkillLoader | None = None`、`skill_executor: SkillExecutor | None = None`、`hook_engine: HookEngine | None = None`。
   - `CommandHandler = Callable[[CommandContext], Awaitable[None]]`。
3. **`CommandRegistry`**：
   - `register(command: Command) -> None`：将 `command.name` 与所有 `command.aliases` 统一 `.strip().lower()`；校验非空且不与现有命令名/别名冲突，**冲突直接抛 `ValueError`**（启动阶段 fail-fast）；
   - `unregister(name: str) -> bool`：按主名移除命令及其所有别名；
   - `replace_by_source(source: CommandSource, commands: Sequence[Command]) -> list[str]`：原子清理指定 `source` 的旧命令，再逐条尝试注册新命令；若与高优先级来源（如 `builtin`）撞名，跳过该条并记录 warning（返回跳过列表），**绝不破坏已有核心内置命令**；
   - `find(name: str) -> Command | None`：自动 `.strip().lower()`，支持主名与别名查找；
   - `list_commands(*, include_hidden: bool = False) -> list[Command]`：默认排除 `hidden=True`，按名称排序返回。

#### 3.1.2 `assistant/core/commands/parser.py`
1. `parse_command(text: str) -> tuple[str, str, bool]`：
   - 去除首尾空白；若为空或不以 `/` 开头，返回 `("", "", False)`；
   - 仅输入 `/` 或 `/   `（空命令名），返回 `("", "", True)`；
   - 否则按第一个空白字符拆分：`name = parts[0].lower()`，`args = parts[1].strip() if len(parts) > 1 else ""`，返回 `(name, args, True)`。
2. `complete_commands(registry: CommandRegistry, prefix: str, limit: int = 8) -> list[CommandSuggestion]`：
   - 去掉前导 `/` 并转小写；
   - 过滤掉 `hidden=True` 的命令；
   - 匹配 `cmd.name.startswith(prefix)` 或任一 `alias.startswith(prefix)`；
   - 排序规则：名称前缀精确匹配优先于别名匹配，再按字典序升序，截断至 `limit` 条。

#### 3.1.3 `assistant/core/commands/loader.py`
- `load_user_commands(project_root: str | Path, user_dir: str | Path | None = None) -> list[Command]`：
  - 搜索顺序（项目覆盖用户）：
    1. `(user_dir or Path.home() / ".assistant") / "commands"`
    2. `Path(project_root).resolve() / ".assistant" / "commands"`
  - 递归扫描 `.md` 文件（仅允许目录内常规文件，跳过损坏/无法读取文件）；
  - 命令名规则：相对路径去 `.md` 后缀，各段小写且空格转 `-`，子目录以 `:` 连接（如 `git/log.md` → `git:log`）；
  - 可选 YAML frontmatter：`description`、`aliases`（字符串列表）、`argument-hint`；缺少 `description` 时回退正文首个非空非 `#` 标题行；
  - 生成 `Command(type=CommandType.PROMPT, source="user", ...)`，执行时复用 `substitute_arguments(body, ctx.args)` 并调用 `await ctx.controller.send_user_message(rendered)`。

#### 3.1.4 `assistant/core/commands/builtins.py`
1. **11 个核心内置命令（`register_builtin_commands(registry)`）**：
   | 命令 | 别名 | 类型 | 行为说明 |
   |---|---|---|---|
   | `/help` | `?`, `h` | `LOCAL` | 无参：分组列出所有非隐藏命令（内置 / Skill / 自定义）；带参 `/help <cmd>`：显示该命令详细用法与别名 |
   | `/plan` | — | `LOCAL_UI` | 切换到 `plan` 只读规划模式；若附带参数（如 `/plan 重构认证模块`），切换后直接将参数送给 AI |
   | `/do` | `default` | `LOCAL_UI` | 切回 `default` 执行模式；若附带参数，切换后直接将参数送给 AI |
   | `/compact` | — | `LOCAL_UI` | 调用 `controller.compact_context(focus=ctx.args)` 手动触发 Step 8 Layer 2 压缩 |
   | `/clear` | — | `LOCAL_UI` | 清空当前会话历史、已激活 Skill、会话放行规则与压缩状态 |
   | `/session` | `sessions` | `LOCAL_UI` | 无参或 `list`：列出历史会话；`new`：新建会话；`load <id>`：切换到指定会话 |
   | `/memory` | `mem` | `LOCAL` | 展示当前自动记忆条目列表与 `MEMORY.md` 索引摘要 |
   | `/permission` | `perm`, `mode` | `LOCAL_UI` | 无参：展示当前权限模式、规则列表与会话放行；带参 `plan|default|accept_edits|bypass`：切换对应模式；非法参数提示可用档位 |
   | `/status` | — | `LOCAL` | 展示当前会话 ID、Provider/Model、权限模式、上下文 token 占比、累计 Token 与缓存命中、已激活 Skill、已加载 Hook 数 |
   | `/skills` | `skill` | `LOCAL` | 无参：列出全部可用 Skill（名称、模式、白名单、来源）与已激活列表；`reload`：热重载 Skill 及对应短命令 |
   | `/hooks` | `hook` | `LOCAL` | 无参：列出当前已加载 Hook（id、event、条件、动作、控制标记）；`reload`：重新加载三层 Hook YAML |
2. **Skill 自动注册为斜杠短命令（`register_skill_commands(registry, skill_loader)`）**：
   - 遍历 `skill_loader.list_skills()`，为每个 Skill 生成 `Command(name=skill.name, description=skill.description, usage=f"/{skill.name} [args]", type=CommandType.PROMPT, source="skill", ...)`，调用 `registry.replace_by_source("skill", commands)`；
   - 执行逻辑：
     - 每次调用从 `skill_loader.get(name)` 热加载最新定义；
     - 若 `skill.mode == "fork"`：调用 `await ctx.controller.run_fork_skill(skill, ctx.args)`，隔离执行并把结果以系统卡片呈现（不污染主对话历史）；
     - 若 `skill.mode == "inline"`：调用 `skill_executor.execute_inline(skill, ctx.args)` 激活 Skill，再以 `ctx.args or f"请按已激活的 Skill `{skill.name}` 的 SOP 执行。"` 调用 `await ctx.controller.send_user_message(...)` 驱动主 Agent 执行。
3. **统一分发入口（`dispatch_command`）**：
   - `async def dispatch_command(text: str, registry: CommandRegistry, controller: CommandController, *, skill_loader=None, skill_executor=None, hook_engine=None) -> CommandResult`：
     - 非 `/` 开头 → 返回 `CommandResult(handled=False)`；
     - 空命令名 `/` → 提示输入 `/help` 查看命令列表；
     - 未找到命令 → 提示 `未知命令: /<name>，输入 /help 查看所有可用命令`（`is_error=True`）；
     - 找到命令 → 执行 `await cmd.handler(ctx)`，将结果汇总返回 `CommandResult`。

---

### 3.2 完整 Skill 执行模式与工具白名单（`assistant/core/skills/` + `load_skill.py`）

#### 3.2.1 `assistant/core/skills/parser.py`（向后兼容扩展）
1. **数据结构与异常**：
   ```python
   SkillMode = Literal["inline", "fork"]
   SkillContextMode = Literal["full", "recent", "none"]
   SYSTEM_EXEMPT_TOOLS = frozenset({"load_skill"})

   class SkillValidationError(ValueError):
       """Skill 工具白名单等语义校验失败。"""

   @dataclass(frozen=True)
   class SkillDef:
       name: str
       description: str
       prompt_body: str
       source: SkillSource
       source_path: Path | None = None
       is_directory: bool = False
       mode: SkillMode = "inline"
       context: SkillContextMode = "full"
       allowed_tools: tuple[str, ...] = ()
       model: str | None = None
   ```
2. **Frontmatter 规范化与校验**：
   - `resolve_mode_and_context(meta)`：
     - 支持 `mode: inline | fork`（默认 `"inline"`）与 `context: full | recent | none`（默认 `"full"`）；
     - 兼容外部生态写法 `context: fork`：若 `context == "fork"`，未显式设置 `mode` 时归一为 `mode = "fork"`，`context = "full"`；
     - 非法 `mode` 或 `context` 抛 `SkillParseError`。
   - `allowed_tools` 解析：兼容 YAML 字段 `allowed_tools` 与 `allowed-tools`；必须是字符串列表（或省略/`None`），清洗空项后去重保序转为 `tuple[str, ...]`；非列表或含非字符串项抛 `SkillParseError`。
   - `model` 解析：可选非空字符串（否则 `None`）。
3. **启动期工具白名单强校验**：
   - `validate_skill_tools(skills: Iterable[SkillDef], registry: ToolRegistry) -> None`：
     - 收集 `registered = {tool.name for tool in registry.list_tools()}`；
     - 检查每个 Skill 的 `allowed_tools`，若存在任何 `tool_name not in registered`，立即抛出 `SkillValidationError(f"Skill '{skill.name}' references unknown tool(s): ...")`。

#### 3.2.2 `assistant/core/skills/loader.py`（扩展内置样板与热重载）
1. **4 个开箱即用内置 Skill（全部使用本项目真实注册的工具名）**：
   - `summarize-learnings`（保留 Step 5A 既有定义，`mode="inline"`，无白名单限制）；
   - `commit`（`mode="inline"`，`allowed_tools=("read_file", "glob", "grep", "run_shell")`）：引导检查 `git status` / `git diff`、审查变更安全性（严禁提交 `config.yaml` / `.env` / 密钥）、生成规范 Conventional Commits 信息；
   - `review`（`mode="fork"`，`context="recent"`，`allowed_tools=("read_file", "glob", "grep", "run_shell")`）：只读隔离代码/文档审查，只把结构化问题清单与修复建议回流主会话，不污染主上下文；
   - `test`（`mode="inline"`，`allowed_tools=("read_file", "write_file", "edit_file", "glob", "grep", "run_shell")`）：定位相关测试、运行 `uv run python -m pytest`（跨平台兼容 Windows/Linux）、诊断失败原因并提出或实施修复。
2. **热加载与目录变更感知**：
   - 保留 `load_all()`、`get(name)`（修复热重载后保留 `is_directory` 标记）、`get_catalog()`、`list_skills()`；
   - 新增 `needs_reload() -> bool`（对比用户级与项目级 Skill 目录及子目录 mtime 快照，发现新增/删除/修改目录时返回 `True`）与 `reload(registry: ToolRegistry | None = None) -> dict[str, SkillDef]`（先加载候选集合，若传入 `registry` 则先执行 `validate_skill_tools`，校验失败时保留旧 `_cache` 不变并抛出 `SkillValidationError`）；
   - 新增 `validate_tools(registry: ToolRegistry) -> None` 委托 `validate_skill_tools(self.list_skills(), registry)`。

#### 3.2.3 `assistant/core/skills/executor.py`（双执行模式引擎）
1. **返回结构**：
   ```python
   FORK_RECENT_COUNT = 5
   FORK_DEFAULT_MAX_ITERATIONS = 15
   FORK_SUMMARY_SNIPPET_CHARS = 300
   FORK_SUMMARY_MAX_CHARS = 6_000
   FORK_BRIDGE_ACK = "收到，请继续说明具体任务。"

   @dataclass(frozen=True)
   class SkillForkResult:
       skill_name: str
       output: str
       total_turns: int = 0
       input_tokens: int = 0
       output_tokens: int = 0
       is_error: bool = False
   ```
2. **构造接口**：
   - `SkillExecutor` 接受：
     - `client_getter: Callable[[], LLMClient]`
     - `protocol_getter: Callable[[], Literal["openai", "anthropic"]]`
     - `registry: ToolRegistry`
     - `work_dir: Path`
     - `active_skills: dict[str, str]`
     - `active_skill_tools: dict[str, tuple[str, ...]] | None = None`
     - `permission_checker: PermissionChecker | None = None`
     - `recovery_state_getter: Callable[[], RecoveryState | None] | None = None`
     - `hook_engine: HookEngine | None = None`
     - `client_resolver: Callable[[str], tuple[LLMClient, Literal["openai", "anthropic"], bool] | None] | None = None`（第三个 bool 表示是否临时创建、用完需 `aclose()`）
     - `context_window_getter: Callable[[], int] | None = None`
3. **`execute_inline(skill: SkillDef, args: str) -> str`**：
   - 渲染 `rendered = substitute_arguments(skill.prompt_body, args)`；
   - 写入 `active_skills[skill.name] = rendered`；若提供 `active_skill_tools`，写入 `active_skill_tools[skill.name] = skill.allowed_tools`；
   - 若存在 `recovery_state`，调用 `record_skill_invocation(skill.name, rendered)`；
   - 返回 `rendered`。
4. **`async def execute_fork(skill: SkillDef, args: str, conversation: ConversationManager | None = None, *, cancel_event: asyncio.Event | None = None) -> SkillForkResult`**：
   - **协议合规构造隔离历史（修复连续 `user` 400 Bug）**：
     - `rendered = substitute_arguments(skill.prompt_body, args)`；
     - `skill.context == "none"`：仅 1 条 `user` 消息 `rendered`；
     - `skill.context == "full"`：从主 `conversation.history` 提取非工具结果文本消息摘要（单条截断 300 字、总长上限 6000 字），以 `## Previous Conversation Summary\n...\n\n---\n\n{rendered}` 合并为**单条 `user` 消息**；
     - `skill.context == "recent"`：取主会话末尾最多 `FORK_RECENT_COUNT` 条非工具结果文本消息，丢弃前导 `assistant` 消息、合并同角色相邻消息确保严格交替；若尾部为 `user`，先插入 `assistant` 衔接消息 `FORK_BRIDGE_ACK`，再追加 `user` 消息 `rendered`。
   - **隔离工具注册表（防递归死循环 + 严格白名单）**：
     - 新建 `fork_registry = ToolRegistry()`；
     - 遍历主 `registry.list_tools()`：**永远排除 `load_skill`**（防 Skill A fork 调 Skill A 死循环）；若 `skill.allowed_tools` 非空，仅注册 `tool.name in skill.allowed_tools` 的工具。
   - **安全权限继承（修复 `permission_checker=None` 绕过漏洞）**：
     - 若父级存在 `permission_checker`，无需修改 `checker.py`，直接通过公开接口构造独立副本：`PermissionChecker(sandbox=parent.sandbox, rule_engine=parent.rule_engine, mode=parent.mode, detector=parent.detector)`，并遍历 `parent.session_allows` 调用 `add_session_allow()` 复制会话放行快照（避免子 Agent 反向污染父级状态）；
     - 驱动子 `Agent`（`use_structured_prompt=True`、`max_iterations=FORK_DEFAULT_MAX_ITERATIONS`、`enable_context_compression=False`）：
       - 消费事件流时，若遇到 `AgentPermissionRequest`（说明命中需要审批的操作），立即以 `ApprovalDecision(action="deny", feedback="隔离执行（fork）模式不支持交互审批，请改用只读工具或在结论中建议用户执行")` 解决 `event.future`；
       - 若父级存在 `hook_engine`，调用 `fork_hooks = self.hook_engine.fork_isolated()` 传入子 Agent，并在 `finally` 中 `await fork_hooks.aclose()`（既保证 `pre_tool_use` 安全策略生效，又彻底避免串扰父会话的 `_prompt_messages` 队列、`_notifications` 队列与 `once=True` 标记）；
       - 收集最终助手回复文本（仅保留最后一轮无工具调用的正文，若多轮均有正文则保留最终结论，出错时标注错误信息）；
   - **可选 `model` 解析与资源回收**：
     - 若 `skill.model` 非空且 `client_resolver` 返回有效客户端，使用该客户端运行并在 `finally` 中仅关闭临时创建的客户端；解析失败时记录 warning 回退主客户端。

#### 3.2.4 `assistant/core/tools/load_skill.py`（兼容扩展）
- 构造函数保持 Step 5A 参数完全向后兼容，新增可选参数：
  - `on_activate_skill: Callable[[SkillDef, str], None] | None = None`
  - `skill_executor: SkillExecutor | None = None`
  - `conversation_getter: Callable[[], ConversationManager | None] | None = None`
- 执行规则：
  - 若 `skill.mode == "fork"` 且 `self.skill_executor is not None`：直接 `await self.skill_executor.execute_fork(skill, params.arguments, conversation=...)`，返回 `ToolResult(output=f"[Skill '{skill.name}' fork result]\n\n{res.output}", is_error=res.is_error)`，**不把 SOP 加入主对话 `active_skills`**；
  - 否则按 `inline` 模式执行：调用 `on_activate_skill(skill, rendered)` 与 `on_activate(skill.name, rendered)`（向后兼容旧回调），返回 SOP 正文（目录型 Skill 附带目录路径说明）。

---

### 3.3 Hook 生命周期自动化引擎（`assistant/core/hooks/`）

#### 3.3.1 `assistant/core/hooks/events.py`
```python
class LifecycleEvent(StrEnum):
    # 会话级
    SESSION_START = "session_start"
    SESSION_END = "session_end"
    # 轮次级
    TURN_START = "turn_start"
    TURN_END = "turn_end"
    # 消息级
    PRE_SEND = "pre_send"
    POST_RECEIVE = "post_receive"
    # 工具级
    PRE_TOOL_USE = "pre_tool_use"
    POST_TOOL_USE = "post_tool_use"
    # 系统级
    STARTUP = "startup"
    SHUTDOWN = "shutdown"
    ERROR = "error"
    COMPACT = "compact"
    PERMISSION_REQUEST = "permission_request"
```

#### 3.3.2 `assistant/core/hooks/conditions.py`
1. **语法与语义**：
   - 单条条件正则：`^([A-Za-z_][A-Za-z0-9_.]*)\s*(==|!=|=~|~=)\s*(.+)$`（先精确提取左值字段，修复值内含 `==` / `!=` 导致截断错位的 Bug）；
   - 引号与正则剥离顺序：先剥离外层配对双引号 `"..."` 或单引号 `'...'`，随后对 `=~` 剥离可选配对 `/.../`（长度 `>= 2`），确保 `args.command =~ "/git\\s+push/"` 同样可用；
   - 四种运算符：
     - `==`：精确相等；
     - `!=`：精确不等；
     - `=~`：正则 `re.search`（正则语法错误在解析阶段直接抛 `ConditionParseError`）；
     - `~=`：复用权限规则 `fnmatch.fnmatchcase` glob 匹配；
   - 逻辑组合：使用**引号（`"..."`/`'...'`）与 `/.../` 正则感知的词法切分器**拆分 `&&`（`logic="and"`）与 `||`（`logic="or"`），避免拆断值或正则内部的 `&&` / `||`（如 `args.command =~ /rm\s+-rf.*&&/`）；**顶层同时出现 `&&` 和 `||` 直接抛 `ConditionParseError`**（与 ch12 要求一致：不混用，复杂规则拆成多条 Hook）。

#### 3.3.3 `assistant/core/hooks/models.py`
- `Action`、`ActionResult`、`Hook`（`id`、`event`、`action`、`condition`、`reject`、`once`、`async_exec`、`executed`）、`HookNotification(hook_id, event, output, success, rejected=False)`、`ToolRejectedError(tool, reason, hook_id)`；
- `HookContext`：
  - 字段：`event_name`、`tool_name`、`tool_args`、`file_path`、`message`、`error`、`work_dir`；
  - `get_field(name)`：支持 `event`、`tool`、`target`（优先复用 `assistant.core.permissions.rules.extract_target(tool_name, tool_args)`）、`file_path`、`message`、`error`、`args.<key>`；
  - `expand(template)`：替换 `$EVENT`、`$TOOL_NAME`、`$TARGET`、`$FILE_PATH`、`$MESSAGE`、`$ERROR`、`$TOOL_ARGS.<key>`（按 key 长度降序替换防前缀碰撞）；
  - `to_env() -> dict[str, str]`：生成 `ASSISTANT_HOOK_EVENT`、`ASSISTANT_HOOK_TOOL`、`ASSISTANT_HOOK_TARGET`、`ASSISTANT_HOOK_FILE_PATH`，方便 Windows PowerShell（`$env:ASSISTANT_HOOK_FILE_PATH`）与 Linux bash（`$ASSISTANT_HOOK_FILE_PATH`）安全读取含空格路径。

#### 3.3.4 `assistant/core/hooks/executors.py`
1. **`execute_command(action, ctx)`**：
   - 跨平台执行（与 `RunShellTool` 严格对齐）：Windows 使用 `powershell.exe -NoProfile -NonInteractive -Command` 并附加 UTF-8 输出编码前缀；Linux/macOS 使用 `bash -lc`；
   - 传入 `cwd=str(ctx.work_dir)`（若设置）与合并 `ctx.to_env()` 的环境变量；**安全约定**：Hook 配置编写 shell 命令时应优先使用 `$env:ASSISTANT_HOOK_FILE_PATH`（PowerShell）或 `$ASSISTANT_HOOK_FILE_PATH`（bash）环境变量，避免将外部路径/参数直接拼进 shell 语法导致命令注入；
   - 超时（`action.timeout` 秒）强杀进程并等待回收，返回 `ActionResult(output="Command timed out...", success=False)`；
   - 退出码 `0` 视作 `success=True`，非 `0` 视作 `success=False`。
2. **`execute_prompt(action, ctx)`**：
   - 展开 `action.message` 并返回 `ActionResult(output=expanded, success=True)`。
3. **`execute_http(action, ctx)`**：
   - 使用 `httpx.AsyncClient(timeout=action.timeout)` 原生异步发起请求（支持 `method`、`url`、`headers`、`body` 的变量展开），响应体截断至 500 字符，`200 <= status_code < 300` 视作 `success=True`；任何网络异常转为 `ActionResult(output=..., success=False)`。
4. **`execute_agent(action, ctx)`**：
   - 本步按 ch12 要求占位 stub：记录日志并返回 `ActionResult(output="agent hook action is not yet implemented (planned for Step 11)", success=True)`。

#### 3.3.5 `assistant/core/hooks/loader.py`
1. **YAML 配置格式**：
   ```yaml
   hooks:
     - id: block-force-push
       event: pre_tool_use
       if: 'tool == "run_shell" && args.command =~ /git\s+push\s+.*(--force|-f)/'
       reject: true
       action:
         type: prompt
         message: "禁止执行 git force push，请改用安全推送或先与用户确认。"
   ```
2. **集中校验规则（`load_hooks(raw_hooks)` 抛 `HookConfigError`）**：
   - `event` 必须属于 `LifecycleEvent`；
   - `action.type` 必须属于 `{"command", "prompt", "http", "agent"}` 且必填字段非空（`command→command`、`prompt→message`、`http→url`、`agent→prompt`）；
   - `action.timeout` 必须是正整数（显式排除 `bool`，因为 Python 中 `isinstance(True, int)` 为真！）；
   - `reject: true` **只能**用于 `pre_tool_use`；
   - `async: true` **禁止**用于 `pre_tool_use`；
   - `if` 若存在，调用 `parse_condition()` 校验，失败抛 `HookConfigError`；
   - 同批次内 `id` 重复抛 `HookConfigError`（未指定 `id` 时默认 `f"{event}_{index}"`）。
3. **三层文件合并（`load_hooks_from_files(user_path, project_path, local_path)`）**：
   - 按 `user → project → local` 顺序读取存在的 YAML 文件（接受顶层 `{"hooks": [...]}` 或裸列表 `[...]`）；
   - 后加载层若出现相同 `id` 则覆盖前一层（高优先覆盖低优先），并保留顺序。

#### 3.3.6 `assistant/core/hooks/engine.py`
- `HookEngine(hooks: list[Hook] | None = None, work_dir: Path | None = None)`：
  - `has_pre_tool_hooks() -> bool`：判断是否存在尚未失效的 `pre_tool_use` Hook；
  - `find_matching_hooks(event: str, ctx: HookContext) -> list[Hook]`；
  - `async def run_hooks(event: str, ctx: HookContext) -> list[HookNotification]`：
    - 命中的 Hook 标记 `mark_executed()`；
    - `async_exec=True` 时通过 `asyncio.create_task` 启动并登记到 `self._background_tasks`（完成自动 `discard`），不阻塞主流程；
    - `async_exec=False` 时顺序 `await`，收集 `HookNotification`；`action.type == "prompt"` 且成功时追加到 `self._prompt_messages`；
    - **任何执行异常捕获后记 warning 日志并生成 `success=False` 通知，绝不向外抛出中断主循环**。
  - `async def run_pre_tool_hooks(ctx: HookContext) -> tuple[ToolRejectedError | None, list[HookNotification]]`：
    - 顺序执行命中的 `pre_tool_use` Hook；
    - 拦截语义：
      - 若 `hook.reject=True` 且 `hook.action.type == "prompt"`：无条件拦截，原因取 `result.output`；
      - 若 `hook.reject=True` 且 `hook.action.type == "command"` / `"http"`：命令非零退出或执行失败（`not result.success`）时拦截，原因取 `result.output or f"Hook '{hook.id}' rejected tool execution"`；退出码为 0（校验通过）时放行！（这样既支持 `prompt` 声明式硬拦截，又支持用 `command` 跑 lint/策略脚本按退出码放行或拦截！）
      - 若 `hook.reject=False` 且 `hook.action.type == "prompt"`：把提示放入 `self._prompt_messages`；
    - 首个触发拦截即返回 `(ToolRejectedError(...), notifications)`。
  - `consume_prompt_messages() -> list[str]`：取出并清空待注入的提示词消息；
  - `drain_notifications() -> list[HookNotification]`：取出并清空异步/同步累积的通知；
  - `fork_isolated() -> HookEngine`：为 `fork` 子 Agent 构造隔离副本——逐条浅拷贝 `Hook` 对象（不共享 `executed` 状态，防止误消耗父会话的 `once=True` Hook）并初始化全新的 `_prompt_messages`、`_notifications` 与 `_background_tasks` 队列；
  - `async def aclose() -> None`：取消并等待所有仍在运行的后台 Hook 任务。

---

### 3.4 `events.py`、`agent.py`、`server/app.py` 与 Web UI 集成

#### 3.4.1 `assistant/core/events.py`
- 新增事件类并加入 `AgentEvent` 联合类型：
  ```python
  @dataclass(frozen=True)
  class AgentHookNotification:
      hook_id: str
      event: str
      output: str
      success: bool
      rejected: bool = False
  ```

#### 3.4.2 `assistant/core/agent.py`（向后兼容扩展）
1. **`__init__` 新增可选参数（默认 `None`，零破坏旧单测）**：
   - `active_skill_tools: dict[str, tuple[str, ...]] | None = None`
   - `hook_engine: HookEngine | None = None`
2. **动态工具白名单收窄（每轮重新计算）**：
   - 新增 `_effective_tool_whitelist() -> set[str] | None`：
     - 遍历当前 `self.active_skills` 的每个技能名，读取其 `allowed_tools`（按 `if name in self.active_skill_tools:` 判断缓存命中——避免无白名单 Skill 的空元组 `()` 被判为 falsy 导致每轮重复读盘；仅缺失时回退查询 `self.skill_loader.get(name)`）；
     - 若至少一个已激活 Skill 声明了非空 `allowed_tools`，取它们的交集，并**始终并入 `SYSTEM_EXEMPT_TOOLS`（`{"load_skill"}`）**；
     - 在 `run()` 的 `while True` 每轮顶部调用 `active_schemas = self._active_schemas(effective_mode)`，按 `plan` 模式与有效白名单双重过滤；
     - 在 `_execute_one()` 执行前校验白名单，若模型硬调用被隐藏工具返回结构化错误 `Error: tool '<name>' is not allowed by active skill whitelist`。
3. **Hook 生命周期接入**：
   - 在 `run()` 中分别触发：`turn_start`、`pre_send`（同时消费 `hook_engine.consume_prompt_messages()` 注入动态 `<system-reminder>` 的 `## Hook Reminders` 节）、`post_receive`、`compact`、`error`、`turn_end`；
   - 在每个工具调用执行前触发 `pre_tool_use`（**包含并发只读工具批次**：当 `hook_engine is not None and hook_engine.has_pre_tool_hooks()` 时，`partition_tool_calls` 不将该批视为免检并发，或统一对每条调用先执行 `pre_tool_use` 再分批，保证绝不漏检）；
   - `pre_tool_use` 拦截后返回 `ToolResult(output=f"Hook rejected ({err.hook_id}): {err.reason}", is_error=True)`，**不终止 Agent Loop**，模型可据此调整策略；
   - 工具正常执行完毕后触发 `post_tool_use`（**包括仅配置 `post_tool_use`、未配置 `pre_tool_use` 时的并发只读批次**：`asyncio.gather` 返回后仍按顺序逐条补发 `post_tool_use`）；命中 HITL 审批前触发 `permission_request`；
   - 将所有 `HookNotification` 转为 `AgentHookNotification` 事件向上产出。

#### 3.4.3 `assistant/server/app.py`
1. **`create_app` 新增可选依赖注入参数（默认 `None`，向后兼容）**：
   - `command_registry: CommandRegistry | None = None`
   - `hook_engine: HookEngine | None = None`
   - `hooks_dir: str | Path | None = None`（或自动沿用 `user_root / "hooks.yaml"`、`project_root / ".assistant" / "hooks.yaml"`、`project_root / ".assistant" / "hooks.local.yaml"`，测试传入 `user_data_dir` 时完全隔离宿主机！）
2. **启动装配与清理**：
   - 注册所有工具后，**直接调用 `skill_loader.validate_tools(registry)` 执行启动期严格 fail-fast 校验**（白名单含未注册工具时立即抛出 `SkillValidationError`；内置 Skill 均使用合法工具名必通过）；
   - 初始化 `app.state.active_skill_tools: dict[str, tuple[str, ...]] = {}`（清空/切会话时与 `active_skills` 同步清空）；
   - 初始化 `SkillExecutor` 并注入 `LoadSkillTool`（使模型调 `load_skill` 与用户敲 `/skill` 拥有完全一致的 `inline`/`fork` 语义）；
   - 初始化 `CommandRegistry`：依次注册内置命令、用户自定义命令（`user_root / "commands"` + `project_root / ".assistant" / "commands"`）与 Skill 短命令；
   - 加载三层 `hooks.yaml` 构建 `HookEngine`（配置文件语法/校验错误时记录 `app.state.hook_load_error` 与 warning，不阻断 Web 服务启动，供 `/hooks` 和 `GET /api/hooks` 展示诊断）；
   - 在 `lifespan` 启动时触发 `startup` + `session_start`，关闭时触发 `session_end` + `shutdown` 并 `await hook_engine.aclose()`。
3. **新增与扩展接口**：
   - `GET /api/commands?prefix=`：返回 `{"commands": [{"name", "aliases", "description", "usage", "arg_prompt", "type", "source"}]}`；传入 `prefix` 时调用 `complete_commands` 返回匹配建议；
   - `POST /api/command`（请求体 `{"input": "/status", "effort": "medium"}`）：
     - 通过 `dispatch_command` 执行斜杠命令，为每次执行分配唯一 `command_id`；
     - `app.state` 维护 `running_command: bool = False`，`_is_generating(app)` 同时检查 `active_task` 与 `running_command`；执行 `run_fork_skill` 期间将 `running_command` 置为 `True`（`finally` 恢复），防止 `fork` 执行期间并发发消息或触发 `/clear` / `/compact` 竞态，并在完成时同时广播 `{"type": "command_result", "command_id": ..., ...}`；
     - 当命令通过 `send_user_message(rendered)` 启动 `_run_agent_turn` 时，同步向 WS 广播 `{"type": "user_message", "command_id": ..., "content": rendered}`（并在 `CommandResult` 附带 `dispatched_prompt: str = ""`），确保前端在流式助手回复前先显示用户提示气泡；
     - 若为会改状态的命令（`/clear`、`/compact`、`/plan`、`/do`、`/session new|load`、`/permission <mode>`、`/skills reload`、`/hooks reload` 或 `PROMPT`/`fork` 命令）且当前 `_is_generating(app)` 为 `True`，返回 `409`；仅纯只读无参查询（`/help`、`/status`、`/memory`、`/skills`、`/hooks`、`/permission` 无参、`/session` 无参/`list`）允许在生成中安全执行；
     - `/skills reload` 若触发 `SkillValidationError`，保留旧缓存与旧命令注册状态，返回可读错误提示（`is_error=True`）而非 HTTP 500；
     - 返回 `CommandResult` JSON：`{"handled", "command_id", "command_name", "system_messages", "state_changed", "prompt_started", "dispatched_prompt", "fork_result", "is_error"}`；
   - `GET /api/hooks`：返回 `{"hooks": [{"id", "event", "condition", "action_type", "reject", "once", "async"}], "load_error": ...}`；
   - `GET /api/skills`：在原有字段基础上补充 `mode`、`context`、`allowed_tools`、`model`（100% 兼容旧断言）；
   - WebSocket `chat` 分流器：若 `content.strip().startswith("/")`，走同一个 `dispatch_command` 逻辑，并将系统消息以 `{"type": "command_result", ...}` 广播给前端；若命令触发了 `send_user_message`，再启动 `_run_agent_turn`；
   - `_run_agent_turn` 透传 `AgentHookNotification` 为 `{"type": "hook_notification", "hook_id", "event", "output", "success", "rejected"}`。

#### 3.4.4 `assistant/web/index.html`（轻量高质感交互）
- **斜杠命令补全浮层**：
  - 页面初始化与 `/skills reload` 后拉取 `/api/commands` 缓存列表；
  - 当输入框内容以 `/` 开头且不含空格与换行时，在输入框上方展示紧凑浮层列表（最多 8 项，显示 `/name`、说明、来源小标签 `内置`/`Skill`/`自定义`）；
  - 支持键盘 `ArrowUp` / `ArrowDown` 切换选中、`Tab` 补全命令名加空格、`Enter` 选中执行或补全、`Escape` 关闭，移动端支持直接点击选择。
- **命令提交与系统卡片渲染**：
  - 提交以 `/` 开头的内容时调用 `POST /api/command`（不把 `/help`、`/status` 误渲染成蓝色用户对话气泡）；
  - **幂等去重（防 HTTP + WS 双重渲染）**：前端维护已处理的 `command_id` 集合（如 `handledCommandIds`），`POST /api/command` 响应与 WS `command_result` / `user_message` 事件按 `command_id` 先到先渲染、后到跳过，兼顾多端同步且绝不出现重复用户气泡或重复卡片；
  - **严格渲染顺序**：当 `state_changed === true` 时，**先 `await syncState()`（并按需 `refreshSessions()`）** 刷新顶栏模式、会话列表与上下文占用，**再追加本次的 `system_messages` / `fork_result` 浅灰系统卡片**（避免 `syncState()` 里的 `renderHistory()` 把刚插的系统卡片瞬间刷掉）；
  - 若命令触发了 `prompt_started === true`（或 WS 收到 `user_message`），在聊天流中展示对应的用户消息气泡并无缝承接后续流式回复；
  - WebSocket 收到 `hook_notification` 时在聊天流插入紧凑的系统提示条（成功为浅灰、拦截/失败为浅红标注）。

---

## 4. 单元测试与验收标准

全部测试必须通过 `uv run python -m pytest -v`（零警告、无需真实 API Key、严格隔离在 `tmp_path` 不触碰宿主机 `~/.assistant`）：

1. **`tests/test_commands.py`**：
   - `CommandRegistry` 注册名称/别名大小写规范化、**同名与别名冲突立即抛 `ValueError`**、`unregister` 与 `replace_by_source` 热更新不污染其他实例；
   - `parse_command`：普通消息、`/` 空命令、大小写混合 `/HELP`、带参数 `/compact 保留报错`；
   - `complete_commands`：前缀补全、别名命中、排除 `hidden=True`、不含 Rich 转义字符；
   - `load_user_commands`：用户级与项目级加载、项目覆盖用户、子目录冒号命名空间 `git/log.md → git:log`、`$ARGUMENTS` 替换与 append fallback；
   - 核心内置命令分发测试：`/help`、`/help plan`、`/plan`、`/do`、`/compact`、`/clear`、`/session`、`/memory`、`/permission`、`/status`、`/skills`、`/hooks` 与未知命令提示 `/help`；
   - Skill 自动注册为斜杠短命令及与内置命令撞名时跳过保护。
2. **`tests/test_skills.py`（补充）**：
   - Frontmatter 完整解析：`mode`、`context`、`context: fork` 兼容归一化、`allowed_tools` / `allowed-tools`、`model`、非法值抛 `SkillParseError`；
   - `validate_skill_tools`：白名单含未注册工具时立即抛 `SkillValidationError`；
   - `SkillLoader`：内置 `summarize-learnings` / `commit` / `review` / `test` 均存在且通过 `validate_tools`；`needs_reload()` 检测目录变更并 `reload()`；
   - `SkillExecutor.execute_fork`：
     - `context="none"` / `"full"` / `"recent"` 均严格保证 **无连续 `user` 消息**（校验 `FakeLLMClient.calls[0]` 角色严格交替）；
     - 隔离 `fork` 期间不污染主 `conversation` 与 `active_skills`，且排除 `load_skill` 防递归；
     - `allowed_tools` 生效，且当子 Agent 尝试需要审批的写操作/高危命令时**安全防线依然生效**（自动拒绝不绕过）；
     - `LoadSkillTool` 注入 `skill_executor` 后加载 `mode: fork` Skill 走隔离执行并返回结果摘要。
3. **`tests/test_hooks.py`**：
   - `parse_condition`：`==`、`!=`、`=~`（正则含/不含 `/.../`）、`~=`（glob）、`&&`、`||`、**混用 `&&` 与 `||` 抛 `ConditionParseError`**、**右值包含 `==` / `!=` 时正确解析**、`target` 与 `args.<key>` 字段取值；
   - `load_hooks` 与 `load_hooks_from_files`：三层合并同 `id` 高优先覆盖、`reject=True` 用在非 `pre_tool_use` 报错、`async=True` 用在 `pre_tool_use` 报错、缺必填字段/非法事件/非法动作/`timeout=True` 或 `<=0` 均抛 `HookConfigError`；
   - `HookEngine`：
     - `pre_tool_use` + `reject=True`（`prompt` 与 `command` 非零退出）拦截工具返回 `ToolRejectedError`；`command` 退出码 0 时放行；
     - `command` 动作跨平台执行、传递 `ASSISTANT_HOOK_*` 环境变量与超时强杀；
     - `prompt` 动作进入 `consume_prompt_messages()` 队列；
     - `http` 动作使用 `httpx` MockTransport 验证异步请求与 `timeout` 传递；
     - `agent` 动作返回 stub 结果不报错；
     - `once=True` 仅触发一次、`async=True` 后台执行并由 `aclose()` 干净回收；
     - Hook 自身异常只记通知绝不抛异常中断主流程。
4. **`tests/test_agent.py`（补充）**：
   - 激活带 `allowed_tools` 的 inline Skill 后，**下一轮**发给 LLM 的工具 Schema 立即收窄为白名单交集 + 系统级 `load_skill`，且执行期拦截白名单外工具调用；
   - 挂载 `HookEngine` 时：验证 `turn_start` / `pre_send`（含 `prompt` 动作注入 `<system-reminder>`）/ `post_receive` / `pre_tool_use`（含拦截返回工具错误且循环继续、以及并发只读工具不漏检）/ `post_tool_use` / `turn_end` 完整触发并产出 `AgentHookNotification`。
5. **`tests/test_server.py`（补充）**：
   - `GET /api/commands` 列出内置与 Skill 命令并支持 `prefix` 过滤；
   - `POST /api/command` 端到端验证 `/help`、`/status`、`/plan`、`/do`、`/compact`、`/clear`、`/skills`、`/hooks`、以及 `/review`（fork 隔离执行不污染主历史）；
   - WebSocket 发送 `/plan` / `/status` 正确分流返回 `command_result`；
   - `GET /api/hooks` 与配置了 `pre_tool_use` 拦截 Hook 时的端到端工具拦截与 `hook_notification` 广播。

### 人工联调验收
1. 启动 `uv run python -m assistant.server.app`；
2. 在输入框键入 `/` 观察弹出斜杠命令补全浮层，依次试用 `/help`、`/status`、`/plan`、`/do`、`/skills`、`/hooks`；
3. 输入 `/review 检查一下 assistant/core/commands/`，观察隔离 `fork` Skill 在不污染主对话历史的前提下返回结构化审查报告；
4. 在项目 `.assistant/hooks.local.yaml` 中添加一条 `pre_tool_use` Hook（如拦截含 `git push --force` 的 `run_shell`），运行 `/hooks reload` 后让助手尝试触发该命令，观察聊天流出现 Hook 拦截提示且助手自动调整策略而不崩溃。

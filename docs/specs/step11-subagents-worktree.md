# Step 11 Spec：多 SubAgent 并行委派、Git Worktree 文件级隔离与 Hook Agent 对接

> 对应蓝图：Phase 2 / Step 11（融合 `docs/references/mewcode-prompts.md` ch11–ch12 与 `D:\Coding\mewcode-python` 的 `agents/`、`tools/agent_tool.py`、`worktree/` 实现，**零新增第三方依赖**，并系统修复原版 10 处生产级隐患：`AgentTool` 忽略 `params.isolation="worktree"` 导致入参隔离失效、Worktree 子 Agent 复用父 `Tool` 实例（`work_dir` 仍指向主仓库）导致文件隔离形同虚设且并发 `os.chdir` 冲突、`build_forked_messages` 拼接连续 `user` 消息在 Anthropic/OpenAI 触发 400 错误且含不可达死代码、Fork/Worktree 子 Agent 硬编码 `PermissionMode.BYPASS` + 空 `RuleEngine()` 击穿五层防御、共享可变 `hook_engine` 且未关闭覆写模型 `LLMClient`、`AgentTool.is_concurrency_safe=False` 阻塞多 Agent 并行、`WorktreeManager` 在异步循环中同步阻塞 `subprocess.run` 且可能拷贝 `.env`/`config.yaml` 密钥或在 Windows 无开发模式时因 `os.symlink` `WinError 1314` 崩溃、Worktree 退出与陈旧清理缺少变更保护、后台任务通知循环调用 `add_user_message` 导致连续 `user` 400 污染对话历史、Step 9 的 `execute_agent` Hook 动作尚为占位）
> 内部包名：`assistant`
> 前置文档：`AGENTS.md`、`docs/specs/00-overview.md`、`docs/specs/step05-permissions.md`、`docs/specs/step09-commands-skills-hooks.md`、`docs/specs/step10-mcp-tool-search.md`

---

## 1. 本步目标与严格边界

### 核心设计理念
1. **定义式 + Fork 式双轨 SubAgent 委派与真正并行执行**：
   - 支持**定义式子 Agent**（内置角色 `explore` / `plan` / `general-purpose` / `worker` + 用户级 `~/.assistant/agents/*.md` + 项目级 `.assistant/agents/*.md`，YAML frontmatter 定义工具白/黑名单、权限模式、模型覆盖、最大轮次与默认隔离策略）；
   - 支持**Fork 式子 Agent**（省略 `subagent_type` 时继承主会话对话上下文，通过安全转换函数补齐未决 `tool_result` 并插入 `assistant` 桥接确认，杜绝连续 `user` 400 错误）；
   - `SubAgentTool`（工具名 `agent`）声明 `category = "read"`、`is_concurrency_safe = True`（子 Agent 内部各自执行完整五层权限校验，且严格受父级 `plan` 模式上限约束），当主 Agent 单轮发起多个 `agent(...)` 调用时，原生复用 `Agent.partition_tool_calls` 的 `asyncio.gather` 实现**真正多 Agent 并行执行**（跨文件调研/重构壁钟耗时显著降低）。
2. **文件级 Git Worktree 并发隔离（零 `os.chdir()`，Windows / Linux 跨平台）**：
   - 通过 `WorktreeManager` 在 `<repo_root>/.assistant/worktrees/<slug>`（`.assistant/` 已在 `.gitignore` 中，绝不污染主仓库 `git status`）创建独立工作树与分支 `worktree-<slug>`；
   - 通过 `rebind_registry_work_dir(registry, wt_path)` 为子 Agent 构造绑定到 `wt_path` 的全新核心文件/命令工具实例（`ReadFileTool` / `WriteFileTool` / `EditFileTool` / `RunShellTool` / `GlobTool` / `GrepTool`）与 `PathSandbox(wt_path)`，**全程严禁调用 `os.chdir()`**，保证多个 Worktree 子 Agent 并发修改各自副本零串扰；
   - 所有 `git` 子进程调用经 `asyncio.to_thread` 异步执行（显式 UTF-8 解码防 Windows GBK 乱码），退出时执行**未提交/新提交变更保护**，陈旧 Worktree 清理执行**三层安全过滤**，`.worktreeinclude` 拷贝硬性排除 `.env` / `config.yaml` 等密钥文件。
3. **后台任务管理器、Trace 追踪与 Hook `agent` 动作闭环**：
   - `TaskManager` 支持 `run_in_background=True` 立即返回 `task_id`，后台运行完成后将结构化通知入队，主 Agent 下一轮自动排空并通过动态 `<system-reminder>`（`## Background SubAgent Notifications`）注入上下文并广播 `AgentSubAgentEvent`，不污染主对话历史、不产生连续 `user` 消息；
   - `TraceManager` 为主 Agent 与所有子 Agent 分配关联 `trace_id` / `agent_id` / `parent_agent_id`，记录角色、模式、轮次、Token 用量、耗时、Worktree 路径与状态；
   - 将 Step 9 预留的 Hook `action.type == "agent"` 真实对接为受限只读子 Agent 执行器（`hook_engine=None` 防递归循环、`plan` 只读模式、`max_iterations=5`），未注入 runner 时保留 Step 9 兼容占位行为。

### In Scope（本步必须实现）
1. **Git Worktree 隔离引擎（`assistant/core/worktree/`）**：
   - `models.py`：`WorktreeInfo`、`WorktreeChangeStatus`、`WorktreeExitResult`、`WorktreeError`；
   - `slug.py`：`validate_slug(slug)`（严格校验防路径穿越与 Windows 反斜杠 `\`、`.`/`..` 段、超长 >64 字符）、`generate_ephemeral_slug()`（生成 `agent-a<7位hex>`）、`EPHEMERAL_SLUG_RE`；
   - `changes.py`：异步检测 Worktree 相对基线分支的未提交修改数、未跟踪文件数与领先提交数（`check_worktree_changes`）；
   - `setup.py`：`.worktreeinclude` 有限文件拷贝（**硬性禁止拷贝 `.env`、`.env.*`、`config.yaml`、`config.local.yaml`、`*.pem`、`*.key`、`credentials.json`、`.git`**）与可选目录符号链接（Windows 无开发模式遇 `OSError` / `WinError 1314` 时降级记录日志，绝不崩溃）；
   - `manager.py`：`WorktreeManager`（`is_git_repo`、`get_repo_root`、`create(slug=None, base_ref=None)`、`list_worktrees()`、`exit(slug, action="keep"|"remove", discard_changes=False)`、`remove(slug, force=False)`，含 Windows 文件句柄释放重试）；
   - `cleanup.py`：`cleanup_stale_worktrees(...)` 三层安全过滤（仅匹配 `agent-a[0-9a-f]{7}` 临时命名 + 超龄且非活跃 + 零未提交变更且零领先提交）。
2. **SubAgent 内核（`assistant/core/agents/`）**：
   - `parser.py`：`AgentDefinition`、`AgentParseError`、`normalize_permission_mode()`（支持 `plan`/`default`/`accept_edits`/`bypass` 及 `acceptEdits`/`bypassPermissions` 别名）、`parse_agent_markdown()` / `parse_agent_file()`；
   - `loader.py`：`BUILTIN_AGENTS`（`explore` 只读探索、`plan` 只读规划、`general-purpose` 通用执行、`worker` Worktree 隔离执行，全部使用本仓库真实工具名）+ `AgentLoader`（三层合并：内置 → `~/.assistant/agents/*.md` → `.assistant/agents/*.md`，支持 `reload()`、`get(name)`、`list_agents()`、`get_catalog()`）；
   - `tool_filter.py`：
     - `DEFAULT_BLOCKED_SUBAGENT_TOOLS = frozenset({"agent"})`（永远禁掉 `agent` 防无限递归）；
     - `filter_tools_for_agent(registry, defn, *, work_dir=None)`：按 `tools` 白名单 / `disallowed_tools` 黑名单 / 默认禁表过滤，并在传入 `work_dir` 时自动调用 `rebind_registry_work_dir` 重建绑定目标目录的核心工具实例；
     - `rebind_registry_work_dir(registry, target_dir)`：为 `ReadFileTool`、`WriteFileTool`、`EditFileTool`、`RunShellTool`（保留 `os_sandbox` 与 `sandbox_config`）、`GlobTool`、`GrepTool` 构造绑定到 `target_dir` 的全新实例，其余工具（如 `search_knowledge`、已注册 MCP 工具）原样保留；
   - `fork.py`：`build_forked_messages(parent_messages, task_prompt)`：
     - 安全复制父会话历史；若末条为带 `tool_uses` 的 `assistant` 消息，自动补齐合成 `ToolResultBlock`（`"[SubAgent forked before parent tool completed]"`）；
     - 若补齐后或原历史末条角色为 `user`（含 `tool_results`），插入 `Message(role="assistant", content="收到，我将按隔离任务要求独立执行。")` 桥接消息，再追加 `Message(role="user", content=task_prompt)`，确保 100% 满足 OpenAI 与 Anthropic 交替角色协议；
   - `trace.py`：`AgentTraceRecord`、`TraceManager`（记录 `trace_id`、`agent_id`、`parent_agent_id`、`agent_type`、`mode`、`status`、`turns`、`input_tokens`、`output_tokens`、`elapsed`、`worktree_path`、`error`，支持 `start_record`、`finish_record`、`list_records`、`get_trace_tree`）；
   - `task_manager.py`：`BackgroundTask`、`TaskNotification`、`TaskManager`（`spawn`、`get`、`list_tasks`、`cancel`、`drain_notifications`、`aclose`，记录 `worktree_path`/`worktree_branch` 并在异常/取消时保证不泄漏未回收资源）；
   - `notification.py`：`format_task_notifications(notifications)`、`format_subagent_result(...)`。
3. **SubAgent 工具与核心引擎接入（`assistant/core/tools/agent_tool.py` + `events.py` + `prompts.py` + `hooks/` + `agent.py`）**：
   - `SubAgentTool`（`name = "agent"`，`category = "read"`，`is_concurrency_safe = True`，`should_defer = False`）：
     - 入参 `SubAgentParams`：`prompt: str`、`description: str = ""`、`subagent_type: str = ""`、`model: str = ""`、`isolation: Literal["", "worktree"] = ""`、`run_in_background: bool = False`、`max_turns: int | None = Field(default=None, ge=1, le=50)`、`timeout: int = Field(default=180, ge=1, le=300)`（自动让 `ToolRegistry.execute_tool` 放宽单次同步委派超时至最高 300s）；
     - 完整支持定义式 / Fork 式、同步 / 后台、Worktree 隔离（`effective_isolation = params.isolation or (defn.isolation if defn else "")`）、模型覆写与关闭、`hook_engine.fork_isolated()` 与 `aclose()`、权限上限与非交互审批自动拒绝；
     - 支持同步执行完成回调 `on_event`（可选，供 FastAPI 广播 `subagent_event`）；
   - `events.py`：新增 `AgentSubAgentEvent` 并加入 `AgentEvent` 联合类型；
   - `prompts.py`：`build_runtime_context` 新增可选 `subagent_catalog: list[tuple[str, str]] | None = None`，仅非空时渲染 `## Available SubAgents`；`USING_TOOLS_SECTION` 补充 `agent` 委派指引；
   - `hooks/executors.py` & `hooks/engine.py`：新增 `HookAgentRunner` 协议/类型，为 `HookEngine.__init__` 新增可选 `agent_runner: HookAgentRunner | None = None`；`execute_agent` 在 `agent_runner` 非空时调用真实只读子 Agent，未传时保持 Step 9 占位返回；`fork_isolated()` 将子副本 `agent_runner` 置为 `None` 防递归；
   - `agent.py`：
     - `Agent.__init__` 新增可选 `agent_loader: AgentLoader | None = None`、`task_manager: TaskManager | None = None`、`agent_id: str | None = None`、`trace_id: str | None = None`；
     - `_build_stable_reminder` 传入 `subagent_catalog`；
     - `run()` 每轮开始排空 `task_manager.drain_notifications()`，既向事件流 yield `AgentSubAgentEvent`，又合并进当轮动态 `<system-reminder>`（`## Background SubAgent Notifications`）。
4. **斜杠命令与 FastAPI 集成（`assistant/core/commands/` + `assistant/server/app.py`）**：
   - `commands/`：新增内置 `/tasks`（无参列举后台 SubAgent 任务与 Trace 摘要；`/tasks cancel <task_id>` 取消运行中任务）与 `/worktree`（无参列举活动 Worktree；`/worktree create <slug>` 创建；`/worktree remove <slug> [--force]` 移除）；
   - `server/app.py`：
     - `create_app` 新增可选依赖注入：`agent_loader: AgentLoader | None = None`、`worktree_manager: WorktreeManager | None = None`、`task_manager: TaskManager | None = None`、`trace_manager: TraceManager | None = None`；
     - 自动注册 `SubAgentTool`（`agent`），把只读 `hook_agent_runner` 注入 `HookEngine`，将 `agent_loader` / `task_manager` 传入主 `Agent`；
     - 转发 `AgentSubAgentEvent` 为 WebSocket `{"type": "subagent_event", ...}` 消息；
     - 新增 REST 端点：`GET /api/agents`、`GET /api/tasks`、`POST /api/tasks/{task_id}/cancel`、`GET /api/worktrees`、`POST /api/worktrees/{slug}/remove`；
     - `lifespan` 启动时执行安全陈旧 Worktree 清理（若在 Git 仓库内），关闭时 `await task_manager.aclose()` 取消并回收所有后台子 Agent；会话清空/新建/切换时取消当前会话关联后台任务或清空待消费通知，避免跨会话串台。
5. **完整单元测试 + 并行加速与 Worktree 隔离量化验证（`tests/test_worktree.py`、`tests/test_subagents.py` + 补充 `test_hooks.py`、`test_agent.py`、`test_commands.py`、`test_server.py`）**：
   - 真实临时 Git 仓库（`git init`）验证 Worktree 创建、并发文件写入零互相覆盖、变更保护拒绝误删、`--force` 强删、三层安全陈旧清理、`.worktreeinclude` 绝不拷贝 `.env`/`config.yaml`；
   - 端到端并行 SubAgent 加速比测试（3 个带可控异步延迟的 SubAgent 通过单轮 `agent` 工具并发调用，验证总耗时接近单任务耗时而非 3 倍串行耗时，且各自在独立 Worktree 写入互不冲突）。

### Out of Scope（本步严禁提前实现）
- ❌ **Lab 2 `Deeper Research`（`assistant/research/` 多源深度研究管线）**——明确暂不实现，留待后续独立步骤
- ❌ ch15 外部 tmux / iTerm2 分屏多进程与完整 Team Mailbox / Coordinator 模式
- ❌ 后台任务的跨进程持久化与重启自动恢复
- ❌ `smail` / `ehall` 接入与 Lab 3 评测闭环（留给 Phase 3）
- ❌ 前端复杂的 SubAgent / Worktree 拖拽管理面板（复用已有 WebSocket 事件与 `/tasks`、`/worktree` 斜杠命令即可）

---

## 2. 本步允许新建 / 修改的文件清单

### 新建文件
```text
assistant/core/worktree/__init__.py
assistant/core/worktree/models.py
assistant/core/worktree/slug.py
assistant/core/worktree/changes.py
assistant/core/worktree/setup.py
assistant/core/worktree/manager.py
assistant/core/worktree/cleanup.py
assistant/core/agents/__init__.py
assistant/core/agents/parser.py
assistant/core/agents/loader.py
assistant/core/agents/tool_filter.py
assistant/core/agents/fork.py
assistant/core/agents/trace.py
assistant/core/agents/task_manager.py
assistant/core/agents/notification.py
assistant/core/tools/agent_tool.py
tests/test_worktree.py
tests/test_subagents.py
```

### 修改文件
```text
assistant/core/events.py
assistant/core/prompts.py
assistant/core/hooks/executors.py
assistant/core/hooks/engine.py
assistant/core/agent.py
assistant/core/commands/registry.py
assistant/core/commands/builtins.py
assistant/server/app.py
tests/test_hooks.py
tests/test_agent.py
tests/test_commands.py
tests/test_server.py
```

*(注：`create_default_registry()` 保持只注册 6 个核心代码工具，确保既有 `test_tools.py`、`test_agent.py` 原有用例零破坏；`create_app` 新增注册 `agent` 工具，须同步更新 `tests/test_server.py` 中对内置工具集合/数量的断言。)*

### 推荐分两批实施（同一份 Spec，保持单批改动清晰可控）
- **Batch 11A（Worktree + SubAgent 内核 + Hook Agent 对接 + 并发隔离测试）**：
  - 新建：`assistant/core/worktree/*`、`assistant/core/agents/*`、`assistant/core/tools/agent_tool.py`、`tests/test_worktree.py`、`tests/test_subagents.py`
  - 修改：`assistant/core/events.py`、`assistant/core/prompts.py`、`assistant/core/hooks/{executors.py,engine.py}`、`assistant/core/agent.py`、`tests/test_hooks.py`、`tests/test_agent.py`
- **Batch 11B（`/tasks` & `/worktree` 命令 + FastAPI 集成）**：
  - 修改：`assistant/core/commands/{registry.py,builtins.py}`、`assistant/server/app.py`、`tests/test_commands.py`、`tests/test_server.py`

---

## 3. 模块详细设计与接口契约

### 3.1 Git Worktree 隔离引擎（`assistant/core/worktree/`）

#### 3.1.1 数据模型（`models.py`）
```python
class WorktreeError(Exception):
    """Git Worktree 创建、查询或清理失败。"""


@dataclass(frozen=True)
class WorktreeInfo:
    slug: str
    path: Path
    branch: str
    base_branch: str
    repo_root: Path
    created_at: float
    ephemeral: bool = False


@dataclass(frozen=True)
class WorktreeChangeStatus:
    uncommitted_count: int = 0
    untracked_count: int = 0
    commits_ahead: int = 0

    @property
    def has_changes(self) -> bool:
        return (
            self.uncommitted_count > 0
            or self.untracked_count > 0
            or self.commits_ahead > 0
        )


@dataclass(frozen=True)
class WorktreeExitResult:
    slug: str
    path: Path
    branch: str
    action: Literal["keep", "remove"]
    removed: bool
    changes: WorktreeChangeStatus
    message: str
```

#### 3.1.2 Slug 校验与临时命名（`slug.py`）
- `MAX_SLUG_LENGTH = 64`
- `EPHEMERAL_SLUG_RE = re.compile(r"^agent-a[0-9a-f]{7}$")`
- `VALID_SLUG_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")`
- `validate_slug(slug: str) -> str`：
  - 去首尾空白后不得为空，总长不超过 64；
  - **严禁包含 `\`（Windows 反斜杠）、`..`、以 `/` 开头或结尾、空段 `//`、单个 `.` 段**；
  - 拆分 `/` 后每段匹配 `VALID_SLUG_SEGMENT_RE`（且不等于 `.` 或 `..`）；
  - 非法时抛出 `ValueError`（在 `WorktreeManager` 中转为 `WorktreeError`）。
- `generate_ephemeral_slug() -> str`：返回 `f"agent-a{uuid.uuid4().hex[:7]}"`。
- `is_ephemeral_slug(slug: str) -> bool`：判断是否匹配 `EPHEMERAL_SLUG_RE`。

#### 3.1.3 异步 Git 辅助与变更检测（`changes.py`）
- 提供内部异步函数 `async def run_git(args: Sequence[str], cwd: Path, *, timeout: float = 30.0) -> tuple[int, str, str]`：
  - 使用 `asyncio.to_thread` 调用 `subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)`；
  - 超时或 `OSError` 时返回 `(-1, "", str(exc))`，绝不卡死事件循环。
- `async def check_worktree_changes(worktree_path: Path, base_branch: str) -> WorktreeChangeStatus`：
  1. `git status --porcelain`：逐行解析，`?? ` 计入 `untracked_count`，其余非空行计入 `uncommitted_count`；
  2. 若 `base_branch` 非空，执行 `git rev-list --count {base_branch}..HEAD`：成功解析为整数记为 `commits_ahead`（失败时回退 `0`）。

#### 3.1.4 Worktree 初始化拷贝（`setup.py`）
- `SECRET_EXCLUDE_PATTERNS: tuple[str, ...] = (".env", ".env.*", "config.yaml", "config.local.yaml", "*.pem", "*.key", "credentials.json", ".git")`
- `def is_secret_path(rel_path: str) -> bool`：对 POSIX 相对路径的完整路径及每一路径段检查 `fnmatch.fnmatchcase`，命中任一密钥模式即返回 `True`。
- `async def setup_worktree_files(repo_root: Path, worktree_path: Path, *, symlink_dirs: Sequence[str] = ()) -> list[str]`：
  1. 读取 `repo_root / ".worktreeinclude"`（若存在）：忽略空行与 `#` 注释，使用 `repo_root.glob(pattern)` 查找匹配项；
     - 若相对路径命中 `is_secret_path` 或解析后逃逸 `repo_root`，**直接跳过并 `logger.warning`**；
     - 仅复制未在目标路径存在的普通文件（目录不递归整棵复制除非模式指向文件），采用 `asyncio.to_thread(shutil.copy2, ...)`；
  2. 可选 `symlink_dirs`（如 `node_modules`）：仅在源目录存在且目标不存在时尝试 `os.symlink(..., target_is_directory=True)`；捕获 `OSError`（例如 Windows 未开启开发者模式的 `WinError 1314`）后仅打 warning，**绝不中断 Worktree 创建**；
  3. 返回已复制/链接的相对路径列表。

#### 3.1.5 Worktree 管理器（`manager.py`）
- 存储根目录：`<repo_root>/.assistant/worktrees/`（`.assistant/` 已在 `.gitignore` 中）；
- 分支命名：`worktree-<slug>`（若 `slug` 含 `/`，目录仍保持平铺或按校验后路径，但为避免 Windows 路径过深，建议将分支名保持 `worktree-{slug}`，目录为 `worktrees_dir / slug` 并用 `.resolve().relative_to(worktrees_dir.resolve())` 二次校验防逃逸）。
- 核心方法：
  - `def __init__(self, repo_dir: str | Path, *, worktrees_dir: Path | None = None)`
  - `async def get_repo_root(self) -> Path | None`：运行 `git rev-parse --show-toplevel`，非 Git 仓库返回 `None`。
  - `async def is_git_repo(self) -> bool`
  - `async def get_current_branch(self) -> str`：优先 `git rev-parse --abbrev-ref HEAD`，若为 `HEAD`（detached）则取 `git rev-parse HEAD`。
  - `async def create(self, slug: str | None = None, *, base_ref: str | None = None, ephemeral: bool | None = None) -> WorktreeInfo`：
    1. 校验所在目录是 Git 仓库且至少存在一个有效 `HEAD` 提交（空仓库无提交时抛出清晰 `WorktreeError("Git 仓库尚无提交，无法创建 worktree")`）；
    2. `slug` 为空时调用 `generate_ephemeral_slug()` 且 `ephemeral=True`；否则校验 `validate_slug(slug)`；
    3. 计算目标路径 `wt_path = (worktrees_dir / slug).resolve()` 并校验位于 `worktrees_dir` 内部；若已存在抛出 `WorktreeError`；
    4. 基线引用 `base = base_ref or await self.get_current_branch()`；分支名 `branch = f"worktree-{slug}"`；
    5. 执行 `git worktree add -b {branch} {wt_path} {base}`；若分支已存在但目录不存在，先检查是否冲突并抛出清晰 `WorktreeError`；
    6. 调用 `await setup_worktree_files(repo_root, wt_path)`；
    7. 记录到 `self._active[slug] = info` 并返回 `info`。
  - `async def exit(self, slug: str, *, action: Literal["keep", "remove"] = "remove", discard_changes: bool = False) -> WorktreeExitResult`：
    1. 查出目标 Worktree（优先 `self._active`，否则按 `worktrees_dir / slug` 查找）；不存在抛出 `WorktreeError`；
    2. 调用 `changes = await check_worktree_changes(info.path, info.base_branch)`；
    3. 若 `action == "keep"`：从 `self._active` 移除追踪但保留目录与分支，返回 `WorktreeExitResult(..., removed=False, ...)`；
    4. 若 `action == "remove"` 且 `changes.has_changes` 且 `not discard_changes`：**拒绝删除**，返回 `WorktreeExitResult(..., removed=False, message="Worktree 存在未提交修改或新提交，已保留；如需强删请传 discard_changes=True")`；
    5. 否则执行移除：先 `git worktree remove [--force] {wt_path}`（Windows 文件锁重试最多 3 次，间隔 0.1s），再执行 `git branch -D {branch}`（失败仅 warn），从 `self._active` 剔除，返回 `removed=True`。
  - `async def remove(self, slug: str, *, force: bool = False) -> WorktreeExitResult`：`exit(slug, action="remove", discard_changes=force)` 的便捷别名。
  - `async def list_worktrees(self) -> list[WorktreeInfo]`：扫描 `worktrees_dir` 与 `self._active` 返回当前受管 Worktree 清单（并剔除已被手动删掉的目录）。

#### 3.1.6 陈旧 Worktree 三层安全清理（`cleanup.py`）
```python
async def cleanup_stale_worktrees(
    manager: WorktreeManager,
    *,
    max_age_hours: float = 24.0,
    active_slugs: set[str] | None = None,
) -> list[str]:
```
三层保护缺一不可，全部满足才自动删除：
1. **命名保护**：目录名必须匹配 `EPHEMERAL_SLUG_RE`（`^agent-a[0-9a-f]{7}$`），绝不触碰用户手动 `/worktree create` 创建的目录；
2. **时效与活跃保护**：不在 `active_slugs` 中，且目录 `mtime` 距今超过 `max_age_hours`；
3. **变更保护**：`check_worktree_changes(wt_path, base_branch).has_changes` 必须为 `False`（零未提交修改、零未跟踪文件、零领先提交）。
清理后执行一次 `git worktree prune`，返回已清理的 `slug` 列表。

---

### 3.2 SubAgent 定义、加载、工具过滤与 Fork 上下文（`assistant/core/agents/`）

#### 3.2.1 角色定义与解析（`parser.py`）
```python
AgentSource = Literal["builtin", "user", "project"]
AgentIsolation = Literal["", "worktree"]

@dataclass(frozen=True)
class AgentDefinition:
    name: str
    description: str
    system_prompt: str
    source: AgentSource = "builtin"
    source_path: Path | None = None
    tools: tuple[str, ...] | None = None         # None 表示继承父工具（剔除禁表）；非空表示白名单
    disallowed_tools: tuple[str, ...] = ()       # 黑名单
    model: str | None = None                     # 可选 Provider/模型名
    permission_mode: PermissionMode | None = None
    max_turns: int = 15
    isolation: AgentIsolation = ""
    background: bool = False
```
- `normalize_permission_mode(raw: Any) -> PermissionMode | None`：
  - `None` / `""` → `None`；
  - 支持 `"plan"`、`"default"`、`"accept_edits"` / `"acceptedits"`、`"bypass"` / `"bypasspermissions"`（忽略大小写）；
  - 非法值抛 `AgentParseError`。
- `parse_agent_markdown(text: str, *, source: AgentSource = "project", source_path: Path | None = None) -> AgentDefinition`：
  - 复用 YAML frontmatter 格式（`--- ... ---` + Markdown 正文作为 `system_prompt`）；
  - `name` 校验 `^[a-z][a-z0-9-]*$`；`description` 非空；
  - 支持 `tools` / `allowed_tools`、`disallowed_tools` / `disallowed-tools`、`permission_mode` / `permissionMode`、`max_turns` / `maxTurns`（正整数，范围 `1..50`）、`isolation`（`""` 或 `"worktree"`）、`background`（bool）、`model`（str）。

#### 3.2.2 内置角色与三层加载器（`loader.py`）
**内置 4 个角色（全部使用本仓库真实工具名，禁止沿用 MewCode 的 `Read`/`Bash`/`Glob` 大写名）**：
1. **`explore`**（只读代码库快速探索）：
   - `tools = ("read_file", "glob", "grep", "search_knowledge")`
   - `permission_mode = PermissionMode.PLAN`
   - `max_turns = 12`
   - `description = "只读快速探索代码库、定位文件与分析实现细节，不能修改任何文件。"`
2. **`plan`**（只读架构规划）：
   - `tools = ("read_file", "glob", "grep", "search_knowledge")`
   - `permission_mode = PermissionMode.PLAN`
   - `max_turns = 15`
   - `description = "只读调研现状并输出分步架构与实施计划，不能修改文件或执行命令。"`
3. **`general-purpose`**（通用多步子任务）：
   - `tools = None`（继承父工具，自动剔除 `agent`）
   - `disallowed_tools = ("agent",)`
   - `permission_mode = None`（继承父级权限模式）
   - `max_turns = 20`
   - `description = "通用多步子 Agent，可在当前工作目录或隔离环境中独立完成复杂调研与编辑任务。"`
4. **`worker`**（Worktree 隔离并行修改）：
   - `tools = None`
   - `disallowed_tools = ("agent",)`
   - `isolation = "worktree"`
   - `permission_mode = PermissionMode.ACCEPT_EDITS`（受父级 `PLAN` 上限约束）
   - `max_turns = 20`
   - `description = "在独立 Git Worktree 副本中并行修改文件与运行只读验证命令，互不干扰主工作区。"`

`AgentLoader`：
- `__init__(self, project_root: str | Path, *, user_agents_dir: Path | None = None, project_agents_dir: Path | None = None)`
- 加载优先级：`BUILTIN_AGENTS` → `user_agents_dir`（默认 `~/.assistant/agents/*.md`）→ `project_agents_dir`（默认 `<project_root>/.assistant/agents/*.md`），同名后者覆盖前者；单个文件解析错误打 warning 并跳过，不阻断其他角色加载。
- 方法：`load_all()`、`reload()`、`get(name)`、`list_agents()`、`get_catalog() -> list[tuple[str, str]]`。

#### 3.2.3 工具过滤与 Worktree 目录重绑定（`tool_filter.py`）
```python
DEFAULT_BLOCKED_SUBAGENT_TOOLS = frozenset({"agent"})

def rebind_tool_work_dir(tool: Tool, target_dir: Path) -> Tool:
    """为内置文件/命令工具构造绑定到 target_dir 的新实例，绝不修改原实例。"""
    target = Path(target_dir).resolve()
    if isinstance(tool, ReadFileTool):
        return ReadFileTool(target)
    if isinstance(tool, WriteFileTool):
        return WriteFileTool(target)
    if isinstance(tool, EditFileTool):
        return EditFileTool(target)
    if isinstance(tool, GlobTool):
        return GlobTool(target)
    if isinstance(tool, GrepTool):
        return GrepTool(target)
    if isinstance(tool, RunShellTool):
        return RunShellTool(
            target,
            os_sandbox=tool.os_sandbox,
            sandbox_config=tool.sandbox_config,
        )
    return tool

def filter_tools_for_agent(
    parent_registry: ToolRegistry,
    defn: AgentDefinition | None = None,
    *,
    work_dir: Path | None = None,
    blocked_tools: frozenset[str] = DEFAULT_BLOCKED_SUBAGENT_TOOLS,
) -> ToolRegistry:
```
规则：
1. 始终排除 `blocked_tools`（默认含 `"agent"`，防止递归委派死循环）；
2. 若 `defn` 非空：
   - 排除 `defn.disallowed_tools`；
   - 若 `defn.tools is not None`：仅保留名称在 `defn.tools` 中的工具（白名单）；
3. 若传入 `work_dir`：对通过过滤的每个工具调用 `rebind_tool_work_dir(tool, work_dir)`；
4. 若工具在父 `registry` 中已 `is_discovered`，在新 `ToolRegistry` 中同步 `mark_discovered(tool.name)`。

#### 3.2.4 Fork 历史安全构造（`fork.py`）
```python
FORK_PENDING_TOOL_PLACEHOLDER = "[SubAgent forked before parent tool completed]"
FORK_BRIDGE_ACK = "收到，我将按隔离任务要求独立执行。"

def build_forked_messages(
    parent_messages: Sequence[Message],
    task_prompt: str,
) -> list[Message]:
```
严格不变量（修复 MewCode 连续 `user` 400 Bug）：
1. 空历史直接返回 `[Message(role="user", content=task_prompt)]`；
2. 浅拷贝消息列表；剔除前导 `assistant` 消息（若有）；
3. 若末条消息为 `assistant` 且包含 `tool_uses`：追加一条 `Message(role="user", tool_results=tuple(ToolResultBlock(tool_use_id=u.tool_use_id, tool_name=u.tool_name, content=FORK_PENDING_TOOL_PLACEHOLDER, is_error=False) for u in last.tool_uses))`，保持 `tool_use`/`tool_result` 配对完整；
4. 检查当前末条消息角色：若 `messages[-1].role == "user"`（包括普通 user 消息或刚补齐的 `tool_results` 消息），**必须追加** `Message(role="assistant", content=FORK_BRIDGE_ACK)`；
5. 追加 `Message(role="user", content=task_prompt)`；
6. 最终序列满足：首条必为 `user`，任意相邻两条角色严格交替（无连续 `user` / 无连续 `assistant`），所有 `tool_use` 均被紧邻的 `tool_result` 闭合。

#### 3.2.5 Trace 与后台任务管理器（`trace.py` + `task_manager.py` + `notification.py`）
- `TraceManager`（`trace.py`）：
  - `AgentTraceRecord`：`trace_id`、`agent_id`、`parent_agent_id`、`agent_type`、`description`、`mode`、`status`（`"running" | "completed" | "failed" | "cancelled"`）、`turns`、`input_tokens`、`output_tokens`、`started_at`、`finished_at`、`worktree_path`、`worktree_branch`、`error`；
  - `start_record(...) -> AgentTraceRecord`、`finish_record(agent_id, ...)`、`get_record(agent_id)`、`list_records(trace_id=None)`、`clear()`。
- `TaskManager`（`task_manager.py`）：
  - `BackgroundTask`：`task_id`、`agent_id`、`trace_id`、`agent_type`、`description`、`status`（`"running" | "completed" | "failed" | "cancelled"`）、`started_at`、`finished_at`、`output`、`error`、`worktree_path`、`worktree_branch`、`turns`、`input_tokens`、`output_tokens`、`cancel_event: asyncio.Event`、内部 `_asyncio_task: asyncio.Task[None] | None`；
  - `TaskNotification`：`task_id`、`agent_type`、`description`、`status`、`summary`、`worktree_path`、`worktree_branch`、`elapsed`、`turns`；
  - `spawn(coro_factory, *, agent_id, trace_id, agent_type, description, cancel_event) -> BackgroundTask`：在当前事件循环创建后台 `asyncio.Task`，完成/失败/取消时更新状态、填充 `TaskNotification` 入队，并触发可选 `on_complete(notification)` 回调（供 WebSocket 实时推送）；
  - `cancel(task_id) -> bool`：置位 `cancel_event` 并 cancel 对应 `asyncio.Task`；
  - `drain_notifications() -> list[TaskNotification]`：原子取出并清空待投递通知队列；
  - `list_tasks() -> list[BackgroundTask]`、`get(task_id) -> BackgroundTask | None`、`active_worktree_slugs() -> set[str]`；
  - `async def aclose(self) -> None`：取消并 `asyncio.gather(..., return_exceptions=True)` 等待全部运行中任务退出。
- `notification.py`：
  - `format_task_notifications(notifications: Sequence[TaskNotification]) -> str`：渲染紧凑、结构化的 Markdown 通知块（含 `task_id`、`agent_type`、`status`、`worktree_path`、`summary` 截断至 2000 字符）；
  - `format_subagent_result(...) -> str`：统一同步子 Agent 返回文本格式（含正文结论 + 若保留 Worktree 则附 `worktree_path` / `branch` / 变更统计元信息）。

---

### 3.3 `SubAgentTool`（`assistant/core/tools/agent_tool.py`）

- 类属性：
  - `name = "agent"`
  - `category = "read"`（受父级 `plan` 模式允许，且子 Agent 内部受严格权限上限控制）
  - `is_concurrency_safe = True`（使主 Agent 单轮多次调用 `agent(...)` 时通过 `asyncio.gather` **真正并发执行**！）
  - `should_defer = False`
- 参数模型 `SubAgentParams(BaseModel)`：
  ```python
  class SubAgentParams(BaseModel):
      prompt: str = Field(min_length=1, description="交给子 Agent 执行的明确任务指令")
      description: str = Field(default="", description="3-8 字任务简述，用于进度与任务列表展示")
      subagent_type: str = Field(
          default="",
          description="预定义子 Agent 角色名（如 explore / plan / general-purpose / worker）；留空表示 Fork 当前会话上下文执行",
      )
      model: str = Field(default="", description="可选覆盖模型/Provider 名称")
      isolation: Literal["", "worktree"] = Field(
          default="",
          description="设为 'worktree' 时在独立 Git Worktree 副本中隔离执行",
      )
      run_in_background: bool = Field(
          default=False,
          description="是否后台异步执行并立即返回 task_id",
      )
      max_turns: int | None = Field(default=None, ge=1, le=50)
      timeout: int = Field(default=180, ge=1, le=300)
  ```
- 关键执行流（全部修复 MewCode 缺陷）：
  1. **解析角色与模式**：
     - 若 `params.subagent_type.strip()` 非空且不等于 `"fork"`：通过 `agent_loader.get(name)` 查找 `AgentDefinition`；不存在时直接返回 `ToolResult(output="Error: unknown subagent_type '...' (available: ...)", is_error=True)`；
     - 否则为 Fork 模式（`defn = None`）。
  2. **判定有效隔离模式**：
     - `effective_isolation = params.isolation or (defn.isolation if defn is not None else "")`（修复原版忽略 `params.isolation` 的 Bug）。
     - 若 `effective_isolation == "worktree"`：
       - 检查 `worktree_manager` 存在且在 Git 仓库中；否则返回清晰错误 `ToolResult(..., is_error=True)`；
       - 调用 `wt_info = await worktree_manager.create(ephemeral=True)`；子 Agent `effective_work_dir = wt_info.path`。
     - 否则 `effective_work_dir = self.work_dir`。
  3. **构造安全权限判定器（严守五层防御与父级上限）**：
     - 读取父级当前模式 `parent_mode = self._current_parent_mode()`；
     - 确定期望模式：
       - 若 `parent_mode == PermissionMode.PLAN` → 强制 `child_mode = PermissionMode.PLAN`（绝不允许从只读规划模式提权）；
       - 否则若 `defn` 指定 `defn.permission_mode` → `child_mode = defn.permission_mode`；
       - 否则若 `effective_isolation == "worktree"` → `child_mode = PermissionMode.ACCEPT_EDITS`（允许在隔离 Worktree 内写文件，同时 `run_shell` 仍受 Layer 1 黑名单与 `RuleEngine` 管控）；
       - 否则继承 `parent_mode`；
     - 构造新 `PermissionChecker(sandbox=PathSandbox(effective_work_dir), rule_engine=parent.rule_engine, mode=child_mode, detector=parent.detector)` 并复制 `parent.session_allows`。
  4. **构造工具注册表与隔离 Hook/模型**：
     - `sub_registry = filter_tools_for_agent(self.registry, defn, work_dir=effective_work_dir if wt_info else None)`；
     - `sub_hooks = self.hook_engine.fork_isolated() if self.hook_engine is not None else None`；
     - 模型解析顺序：`params.model` → `defn.model` → 主模型；若使用 `client_resolver` 创建了独立客户端，记录 `close_client = True` 并在 `finally` 中 `await client.aclose()`。
  5. **构造子会话与运行**：
     - Fork 模式调用 `build_forked_messages(parent_conversation.get_messages(), params.prompt)`；
     - 定义式模式使用单条 `Message(role="user", content=params.prompt)`，并将 `defn.system_prompt` 通过 `custom_prompt` 注入子 `Agent`（扩展 `Agent.__init__` 可选 `custom_system_prompt: str = ""` 传给 `build_system_prompt(custom_prompt=...)`）；
     - 消费 `sub_agent.run(sub_conversation, cancel_event=cancel_event)`：
       - 遇到 `AgentPermissionRequest` 立即 `set_result(ApprovalDecision(action="deny", feedback="子 Agent 非交互模式不支持人工审批..."))`，绝不阻塞挂起；
       - 收集最终正文、轮次、Token 用量与错误；
     - `finally` 块中：
       - 关闭 `sub_hooks` 与 `close_client`；
       - 若创建了 Worktree：调用 `check_worktree_changes(wt_info.path, wt_info.base_branch)`：
         - **无任何变更**：自动调用 `await worktree_manager.exit(wt_info.slug, action="remove", discard_changes=False)` 干净清理临时 Worktree；
         - **有未提交变更或新提交**：调用 `await worktree_manager.exit(wt_info.slug, action="keep")`，保留工作树与分支并在返回值中附带 `worktree_path`、`branch`、变更计数，供主 Agent 审查或合并！
       - 更新 `TraceManager` 记录并触发 `on_event` 通知。
  6. **后台模式（`run_in_background=True` 或 `defn.background=True`）**：
     - 将上述完整执行协程交由 `task_manager.spawn(...)`，立即返回 `ToolResult(output=f"SubAgent 已转入后台执行 (task_id={task.task_id}, agent={label})。完成后结果将自动注入后续上下文。")`。

---

### 3.4 事件、提示词、Hook `agent` 动作与 `Agent` 引擎改动

1. **`assistant/core/events.py`**：
   ```python
   @dataclass(frozen=True)
   class AgentSubAgentEvent:
       """SubAgent 生命周期事件（开始 / 完成 / 失败 / 取消）。"""
       event_type: Literal["started", "completed", "failed", "cancelled"]
       agent_id: str
       agent_type: str
       description: str
       task_id: str = ""
       summary: str = ""
       turns: int = 0
       elapsed: float = 0.0
       worktree_path: str = ""
       worktree_branch: str = ""
       is_error: bool = False
   ```
   并将 `AgentSubAgentEvent` 加入 `AgentEvent` 联合类型。

2. **`assistant/core/prompts.py`**：
   - `build_runtime_context(...)` 新增可选参数 `subagent_catalog: list[tuple[str, str]] | None = None`，仅当非空时追加：
     ```markdown
     ## Available SubAgents (use `agent` tool to delegate)
     - explore: 只读快速探索代码库...
     ```
   - `USING_TOOLS_SECTION` 追加一条简明提示：复杂独立调研或跨文件并行任务可调用 `agent` 工具委派子 Agent（多处独立只读或 Worktree 隔离任务可在同一轮并行发起）。

3. **`assistant/core/hooks/executors.py` & `engine.py`**：
   - 定义类型：
     ```python
     HookAgentRunner = Callable[[str, HookContext, float], Awaitable[ActionResult]]
     ```
   - `execute_agent(action: Action, ctx: HookContext, *, agent_runner: HookAgentRunner | None = None) -> ActionResult`：
     - 若 `agent_runner is None`：保持 Step 9 既有占位返回（`output="agent hook action is not yet implemented (planned for Step 11)"`, `success=True`），确保既有单测 `test_execute_agent_is_stub` 零破坏；
     - 若 `agent_runner is not None`：展开 `prompt = ctx.expand(action.prompt)`，在 `asyncio.wait_for(..., timeout=action.timeout)` 内执行 `agent_runner(prompt, ctx, action.timeout)`，超时或异常转为 `ActionResult(output=..., success=False)`。
   - `execute_action(action, ctx, *, agent_runner=None)` 透传 `agent_runner`。
   - `HookEngine.__init__(..., agent_runner: HookAgentRunner | None = None)` 保存 `self.agent_runner`；在 `_run_single` 与 `run_pre_tool_hooks` 中传给 `execute_action`；`fork_isolated()` 返回的新 `HookEngine` 显式置 `agent_runner=None`（杜绝 Hook→SubAgent→Hook 无限递归）。

4. **`assistant/core/agent.py`**：
   - `Agent.__init__` 新增可选参数（全部默认 `None` / `""` 保证向后兼容）：
     - `custom_system_prompt: str = ""`（传给 `build_system_prompt(custom_prompt=self.custom_system_prompt)`）
     - `agent_loader: AgentLoader | None = None`
     - `task_manager: TaskManager | None = None`
     - `agent_id: str | None = None`
     - `trace_id: str | None = None`
   - `_build_stable_reminder`：若 `self.agent_loader is not None`，将 `self.agent_loader.get_catalog()` 传给 `build_runtime_context(..., subagent_catalog=...)`；
   - `_build_dynamic_reminder`：新增可选参数 `pending_notifications: Sequence[TaskNotification] = ()`，非空时追加 `"## Background SubAgent Notifications\n" + format_task_notifications(pending_notifications)`；
   - `run()` 每轮开始时，若 `self.task_manager is not None`，调用 `drained = self.task_manager.drain_notifications()`：
     - 逐条 yield 对应的 `AgentSubAgentEvent`；
     - 传入当轮 `_build_dynamic_reminder(..., pending_notifications=drained)`。

---

### 3.5 斜杠命令与 FastAPI 集成（Batch 11B）

1. **`CommandController`（`assistant/core/commands/registry.py`）新增 4 个协议方法**：
   ```python
   async def list_tasks_text(self) -> str: ...
   async def cancel_task_by_id(self, task_id: str) -> str: ...
   async def list_worktrees_text(self) -> str: ...
   async def manage_worktree(self, action: str, args: str) -> str: ...
   ```
   *(同步更新 `tests/test_commands.py` 中的 `FakeController` 实现！)*

2. **内置斜杠命令（`assistant/core/commands/builtins.py`）**：
   - `/tasks [cancel <task_id>]`（别名无）：
     - 无参：列出后台 SubAgent 任务状态（`task_id`、角色、状态、耗时、Worktree）与最近 Trace 摘要；
     - `cancel <task_id>`：取消指定后台任务；
     - 生成中无参允许只读查询，`cancel` 也允许操作（或仅写操作限制按需处理，建议 `/tasks` 无参及 `/tasks cancel <id>` 均允许在生成中执行，便于中断失控后台任务！）。
   - `/worktree [list | create <slug> | remove <slug> [--force]]`（别名 `wt`）：
     - 无参或 `list`：列出当前受管 Worktree（含路径、分支、变更状态）；生成中允许只读查询；
     - `create <slug>`：创建受管 Worktree；
     - `remove <slug> [--force]`：删除 Worktree（不带 `--force` 时受变更保护）。

3. **FastAPI 集成（`assistant/server/app.py`）**：
   - `create_app` 新增可选注入参数：`agent_loader`、`worktree_manager`、`task_manager`、`trace_manager`；
   - 注册 `SubAgentTool`（`name="agent"`）到 `registry`；
   - 构造只读 `hook_agent_runner`（使用 `filter_tools_for_agent` 仅开放只读工具 + `PermissionMode.PLAN` + `max_iterations=5` + `hook_engine=None`）并注入 `hook_engine.agent_runner`（包含 `/hooks reload` 重建 `HookEngine` 时也自动重新注入！）；
   - WebSocket 事件循环新增 `AgentSubAgentEvent` 分支，广播：
     ```json
     {
       "type": "subagent_event",
       "event_type": "started|completed|failed|cancelled",
       "agent_id": "...",
       "agent_type": "...",
       "description": "...",
       "task_id": "...",
       "summary": "...",
       "turns": 2,
       "elapsed": 1.23,
       "worktree_path": "...",
       "worktree_branch": "...",
       "is_error": false
     }
     ```
   - 新增 REST API：
     - `GET /api/agents`：返回已加载 SubAgent 角色列表（`name`、`description`、`source`、`tools`、`permission_mode`、`isolation`、`max_turns`）；
     - `GET /api/tasks`：返回后台任务清单与 Trace 记录；
     - `POST /api/tasks/{task_id}/cancel`：取消指定后台任务（不存在返回 404）；
     - `GET /api/worktrees`：返回当前受管 Worktree 清单与变更状态；
     - `POST /api/worktrees/{slug}/remove`（body `{"force": false}`）：移除指定 Worktree（有变更且未强删返回 409，不存在返回 404）。
   - `lifespan`：
     - 启动时若 `await worktree_manager.is_git_repo()`，最佳努力调用 `await cleanup_stale_worktrees(worktree_manager)`（失败不阻断启动）；
     - 关闭时 `await task_manager.aclose()` 优雅取消并等待全部后台 SubAgent。
   - 会话切换/清空（`_reset_runtime_state`）：排空待消费 `task_manager.drain_notifications()`，避免旧会话的后台任务通知泄露到新会话。

---

## 4. 验收标准与必测清单

### Batch 11A 测试要求
1. **`tests/test_worktree.py`**（使用 `tmp_path` 初始化真实临时 Git 仓库，无需网络）：
   - `validate_slug` 接受合法 slug，拒绝 `..`、`\`、绝对路径、空串、超 64 字符；
   - `WorktreeManager.create` 在 `<repo>/.assistant/worktrees/<slug>` 创建工作树与 `worktree-<slug>` 分支，主仓库 `git status` 保持干净；
   - 空仓库（无提交）或非 Git 目录创建时抛出清晰 `WorktreeError`；
   - `setup_worktree_files` 按 `.worktreeinclude` 复制普通文件，但**硬性拒绝复制 `.env`、`.env.local`、`config.yaml`、`secret.key`**；
   - `exit(action="remove", discard_changes=False)` 在无变更时成功清理目录与分支；存在未提交修改或新提交时**拒绝删除并保留**；`discard_changes=True` 时强制清理；
   - `cleanup_stale_worktrees` 三层安全过滤验证：非临时命名不删、未超时不删、活跃列表不删、有变更不删、仅满足全部 3 条的陈旧空临时目录被自动清理；
   - 并发隔离测试：同时创建 2 个 Worktree 并在各自目录修改同名文件，互不覆盖且主仓库原文件未受影响。
2. **`tests/test_subagents.py`**（使用内存 `FakeLLMClient`，零外部网络）：
   - `parse_agent_markdown` 解析完整 frontmatter、兼容 `permissionMode`/`acceptEdits`/`bypassPermissions` 别名、非法 name/mode 抛 `AgentParseError`；
   - `AgentLoader` 三层加载优先级（project > user > builtin），内置 4 角色工具名全部为真实 GSE 工具名；
   - `filter_tools_for_agent` 永远移除 `agent` 工具防递归；白名单/黑名单生效；传 `work_dir` 时重建文件/Shell 工具实例且不修改父工具实例的 `work_dir`；
   - `build_forked_messages` 测试：空历史、末条为 `user`、末条为带未决 `tool_uses` 的 `assistant`（自动补 `tool_result` + 桥接 `assistant` + 新 `user`），严格验证结果中不存在连续同角色消息；
   - 同步定义式 SubAgent（`explore` 只读）与 Fork 式 SubAgent 端到端运行，验证 Token/轮次统计与 `TraceManager` 父子关联；
   - **权限安全边界测试**：
     - 父级处于 `plan` 模式时，即使调用 `worker`（默认 `accept_edits`）或 `isolation="worktree"`，子 Agent 仍被强制锁定在 `plan` 只读模式，写文件被拒绝；
     - 子 Agent 触发需要审批的工具（`default` 模式写文件）时自动拒绝并返回反馈，绝不挂起超时；
     - 子 Agent 覆写模型 `client_resolver` 创建的独立客户端在结束/异常时必然调用 `aclose()`；
     - `hook_engine` 使用 `fork_isolated()` 且结束后调用 `aclose()`；
   - **并行多 Agent 加速 + Worktree 文件级隔离量化测试**：
     - 主 Agent 单轮并发发出 3 个 `agent(..., isolation="worktree")` 工具调用，每个子 Agent 模拟 `0.15s` 异步工作并在各自 Worktree 修改同一个文件 `shared.txt` 写入不同内容；
     - 断言：3 个调用真正并行执行（总耗时 `< 0.35s`，显著低于串行 `>= 0.45s`），每个 Worktree 均被保留且各自 `shared.txt` 内容互不污染，主仓库 `shared.txt` 保持原样；
     - 另测无修改的 Worktree 子 Agent 结束后自动删除临时 Worktree；
   - **后台任务与通知注入测试**：
     - `run_in_background=True` 立即返回 `task_id`；后台完成后主 Agent 下一轮自动排空通知并通过 `<system-reminder>` 注入，不新增多余 `user` 消息；支持 `cancel(task_id)` 中断运行中后台任务。
3. **`tests/test_hooks.py` & `tests/test_agent.py`**：
   - `test_hooks.py`：保留 `test_execute_agent_is_stub` 通过，并新增注入 `agent_runner` 后的真实执行、超时失败、`pre_tool_use` `reject=True` 拦截以及 `fork_isolated()` 清空 `agent_runner` 防递归测试；
   - `test_agent.py`：新增 `Agent` 注入 `agent_loader` catalog 与 `task_manager` 后台通知排空 + `AgentSubAgentEvent` 产出测试。

### Batch 11B 测试要求
1. **`tests/test_commands.py`**：更新 `FakeController`，新增 `/tasks`（列举 + `cancel`）、`/worktree`（`list` / `create` / `remove` / 参数校验）测试；
2. **`tests/test_server.py`**：
   - 更新内置工具集合断言（新增 `agent` 工具，共 12 个常驻内置工具；`plan` 模式可见只读工具集合新增 `agent`）；
   - 新增 `GET /api/agents`、`GET /api/tasks`、`POST /api/tasks/{id}/cancel`、`GET /api/worktrees`、`POST /api/worktrees/{slug}/remove` 与 `/tasks`、`/worktree` 命令端到端测试；
   - 验证 Hook `agent` 动作在 `create_app` 下真实跑通且 `/hooks reload` 后仍保持 runner 注入。

### 最终验收命令
- 运行 `uv run python -m pytest -v`，全部新增与既有测试 100% 通过（允许 Linux-only `bwrap` 用例在 Windows 上 skip），0 回归、0 未捕获异常警告。

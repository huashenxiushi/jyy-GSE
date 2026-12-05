# Step 4 Spec：五层防御权限系统、OS 沙箱接口与手机端可编辑审批卡片（HITL）

> 对应蓝图：Milestone 2 / Step 4（参考 `docs/references/mewcode-prompts.md` ch06 及 `mewcode/permissions` + `mewcode/sandbox`，修复了原版规则优先级倒置、安全命令白名单过宽、`glob/grep` 绕过沙箱等问题，并升级为支持 Lab 1 邮件/表单草稿修改与 Lab 3 偏好反馈的可编辑审批门禁）
> 内部包名：`assistant`
> 前置文档：`AGENTS.md`、`docs/specs/00-overview.md`、`docs/specs/step03-agent-loop.md`

---

## 1. 本步目标与严格边界

### In Scope（本步必须实现）
1. **五层防御权限体系（`assistant/core/permissions/`）**：
   - **Layer 1**：跨平台高危命令正则黑名单（Unix + Windows PowerShell，不可被任何规则或模式放开）+ 工具级 `requires_approval` 不可逆操作硬门禁 + 严格只读安全命令白名单；
   - **Layer 2**：符号链接安全的路径沙箱 `PathSandbox`（覆盖 `read_file`/`write_file`/`edit_file`/`glob`/`grep`，保护 `config.yaml`/`.env`/本地权限文件，支持尚未创建文件的祖先路径回溯解析）；
   - **Layer 3**：三层 YAML 规则引擎 `RuleEngine`（`tool_name(glob_pattern)`，严格优先级：**会话级 > 本地级 > 项目级 > 用户级**，复合 Shell 命令分段校验防绕过）；
   - **Layer 4**：四档权限模式（`plan` 计划模式 / `default` 变更前确认 / `accept_edits` 自主模式 / `bypass` 完全访问）+ 可插拔 OS 级沙箱接口（`os_sandbox.py`：Linux/WSL `BwrapSandbox` + Windows `NoopSandbox`，可选注入 `RunShellTool`）；
   - **Layer 5**：人在回路（HITL）异步挂起审批，支持 **`allow_once` / `allow_session` / `allow_always` / `deny`**、**审批时在线修改参数（`updated_arguments`）** 与 **拒绝/修改反馈理由（`feedback`）**；被拒绝时不终止 Agent Loop，而是作为结构化错误反馈给模型让其调整策略。
2. **工具基类零成本扩展（`assistant/core/tools/base.py`）**：
   - 增加 `requires_approval: bool = False`（供 Step 6 `smail` 发信与 Step 7 `ehall` 表单提交强制走人工确认，即便在 `bypass` 模式下也不得自动放行或永久放行）。
3. **Agent 接入权限检查与挂起（`assistant/core/events.py` + `assistant/core/agent.py`）**：
   - 新增 `ApprovalDecision` 与 `AgentPermissionRequest`；
   - 需要 `ask` 的工具调用不参与并发批，改为串行逐个挂起等待人工决定；用户修改参数后需重新校验 Layer 1 黑名单与 Layer 2 路径沙箱防误改；
   - `Agent` 保持向后兼容：`permission_checker=None` 时行为与 Step 3 完全一致。
4. **Web 后端与手机端可编辑审批卡片（`assistant/server/app.py` + `assistant/web/index.html`）**：
   - 维护 `pending_approvals: dict[str, PendingApproval]`，通过 WS 实时广播 `approval_request` / `approval_resolved`，并在 `GET /api/state` 中暴露 `pending_approvals`（手机锁屏重连后自动恢复待审批卡片）；
   - 提供 `POST /api/approvals/{request_id}` 与 WS `approval_response` 双通道响应；
   - `POST /api/mode` 扩展支持 4 档权限模式；新增 `GET /api/permissions/rules` 查看当前生效规则；
   - 手机优先审批卡片：展示工具名、风险/拦截说明、可编辑的参数表单（JSON/字段编辑）+ 反馈输入框 + `允许一次` / `本会话放行` / `永久放行` / `拒绝` 按钮。
5. **完整 `pytest` 单元测试**（保留已有 101 个测试全绿，新增权限、沙箱、Agent HITL、Web 审批重连恢复测试）。

### Out of Scope（本步严禁提前实现）
- ❌ 7 模块结构化系统提示词、Prompt Caching、个人知识库、自动笔记提取（留给 Step 5）
- ❌ `smail` / `ehall` 业务脚本、定时轮询（留给 Step 6 / Step 7）
- ❌ 网络请求白名单、资源配额、独立审计数据库（留给后续步骤）
- ❌ 上下文压缩、斜杠命令注册中心、Skill、Hook、MCP（留给后续步骤）

---

## 2. 本步允许新建 / 修改的文件清单

### 新建文件
```text
assistant/core/permissions/__init__.py
assistant/core/permissions/modes.py
assistant/core/permissions/dangerous.py
assistant/core/permissions/sandbox.py
assistant/core/permissions/os_sandbox.py
assistant/core/permissions/rules.py
assistant/core/permissions/checker.py
tests/test_permissions.py
tests/test_os_sandbox.py
```

### 修改文件
```text
assistant/core/events.py
assistant/core/tools/base.py
assistant/core/tools/run_shell.py
assistant/core/agent.py
assistant/server/app.py
assistant/web/index.html
tests/test_agent.py
tests/test_server.py
```

*(注：无需新增第三方依赖。)*

---

## 3. 模块详细设计与接口契约

### 3.1 `assistant/core/permissions/modes.py`

```python
DecisionEffect = Literal["allow", "deny", "ask"]

class PermissionMode(str, Enum):
    PLAN = "plan"                # 计划模式：编辑前先出计划。
    DEFAULT = "default"          # 变更前确认：改文件前先问我。
    ACCEPT_EDITS = "accept_edits"  # 自主模式：在有风险时询问
    BYPASS = "bypass"            # 完全访问：减少确认次数。
```

- 权限模式兜底矩阵 `_MODE_MATRIX`：
  - `PLAN`（计划模式）：`read -> allow`，`write -> deny`，`command -> deny`
  - `DEFAULT`（变更前确认）：`read -> allow`，`write -> ask`，`command -> ask`
  - `ACCEPT_EDITS`（自主模式）：`read -> allow`，`write -> allow`，`command -> ask`
  - `BYPASS`（完全访问）：`read -> allow`，`write -> allow`，`command -> allow`（Layer 1 高危黑名单、敏感文件保护、`requires_approval=True` 不可逆外部操作依然不可绕过）
- 函数：`mode_decide(mode: PermissionMode, category: ToolCategory) -> DecisionEffect`。

---

### 3.2 `assistant/core/permissions/dangerous.py`

1. **高危命令黑名单（`DangerousCommandDetector`）**：
   - 默认正则规则覆盖 Unix + Windows PowerShell 常见灾难命令（不区分大小写，且不可被配置放开）：
     - Unix：`rm -rf /`（或 `rm -fr /` / `rm -rf ~` / `rm -rf /*`）、`mkfs.*`、`dd if=... of=/dev/...`、`chmod -R 777 /`、fork bomb `:(){ :|:& };:`、`curl/wget ... | sh/bash`、`> /dev/sd*`
     - Windows / PowerShell：`Remove-Item` 带 `-Recurse` 指向盘符根目录（如 `C:\`）、`rd /s` 或 `rmdir /s` 指向盘符根目录、`Format-Volume` / `format C:`、`del /f /s /q C:\`、`Invoke-Expression` / `iex` 配合 `Invoke-WebRequest` / `irm` 管道执行远程脚本
   - 支持构造时传入 `extra_patterns: list[tuple[str, str]] | None = None`。
   - `detect(self, command: str) -> tuple[bool, str]`：命中返回 `(True, reason)`，否则 `(False, "")`。
2. **严格只读安全命令判定（`is_safe_command(command: str) -> bool`）**：
   - 空串直接返回 `False`；
   - 包含任意复合/重定向/子命令字符（`|`、`;`、`&&`、`||`、`>`、`<`、`$(`、`` ` ``、`\n`、`\r`）直接返回 `False`；
   - 仅放行真正无副作用的只读命令前缀（例如 `ls`、`dir`、`pwd`、`Get-Location`、`Get-ChildItem`、`whoami`、`hostname`、`date`、`git status`、`git log`、`git diff`、`git show`、`git branch`、`git rev-parse`、`python --version`、`uv --version`、`pytest --version`），**严禁包含 `find`、`sed`、`awk`、`xargs`、`tee`、`npx` 等具备执行或改文件能力的命令**。

---

### 3.3 `assistant/core/permissions/sandbox.py`（Layer 2 路径沙箱）

```python
class PathSandbox:
    DEFAULT_PROTECTED_PATHS: tuple[str, ...] = (
        "config.yaml",
        ".env",
        ".assistant/permissions.local.yaml",
    )
    DEFAULT_PROTECTED_PREFIXES: tuple[str, ...] = (".env.",)
```

- `__init__(self, project_root: str | Path, extra_allowed: list[str | Path] | None = None, protected_paths: list[str | Path] | None = None, allow_temp: bool = True)`：
  - `allowed_roots` 包含 `Path(project_root).resolve()`、可选系统 `tempfile.gettempdir()` 与 `extra_allowed`；
  - `protected` 包含 `DEFAULT_PROTECTED_PATHS`（基于 `project_root` 解析）及传入的 `protected_paths`。
- **路径真实化（防符号链接逃逸 & 支持尚未创建的新文件）**：
  - `resolve_real_path(self, raw_path: str) -> Path`：相对路径基于 `project_root` 拼接；若目标已存在则 `resolve(strict=True)`；若不存在则向上回溯到最近已存在的祖先目录 `ancestor.resolve(strict=True)` 再拼回剩余相对段。
- **敏感路径判定 `_is_protected(self, real_path: Path) -> bool`**：
  - 精确命中或位于 `protected` 目录下，或文件名以 `.env.` 开头（如 `.env.local`、`.env.production`）。
- **检查方法 `check(self, raw_path: str, action: Literal["read", "write"] = "read") -> tuple[bool, str, bool]`**（或返回结构化 `SandboxCheckResult(allowed: bool, reason: str, hard_deny: bool = False)`）：
  - 命中敏感路径 → `SandboxCheckResult(allowed=False, reason=f"敏感文件受保护，禁止访问: {raw_path}", hard_deny=True)`（无论是读还是写都硬拦截，防止 API Key 泄露或篡改权限配置！）；
  - 落在任一 `allowed_roots` 内 → `SandboxCheckResult(allowed=True, reason="")`；
  - 超出沙箱范围：
    - `action == "write"` → `SandboxCheckResult(allowed=False, reason=f"写入路径超出工作区沙箱: {raw_path}", hard_deny=True)`；
    - `action == "read"` → `SandboxCheckResult(allowed=False, reason=f"读取路径超出工作区沙箱: {raw_path}", hard_deny=False)`（交由上层在非 `bypass` 模式下触发 `ask` 确认）。

---

### 3.4 `assistant/core/permissions/os_sandbox.py`（可插拔 OS 级沙箱接口）

- `SandboxConfig(allow_write: list[str] = [], deny_write: list[str] = [], network_enabled: bool = False)`
- `OSSandbox(ABC)`：`available() -> bool`、`wrap(command: str, config: SandboxConfig) -> str`
- `BwrapSandbox(OSSandbox)`（Linux/WSL：`bwrap --unshare-user --unshare-pid --ro-bind / / ...`，`available()` 检测 `shutil.which("bwrap") is not None`，`wrap()` 可在 Windows 上直接做纯字符串构造单元测试）
- `NoopSandbox(OSSandbox)`（Windows/无 bwrap 降级：`available()` 返回 `False`，`wrap()` 原样返回 `command`）
- `create_os_sandbox() -> OSSandbox`
- 在 `assistant/core/tools/run_shell.py` 中为 `RunShellTool.__init__` 增加可选参数 `os_sandbox: OSSandbox | None = None, sandbox_config: SandboxConfig | None = None`（默认 `None`，保持现有测试与 Windows 运行零摩擦；仅在非 Windows 且 `os_sandbox.available()` 为 `True` 时用 `wrap()` 包装命令）。

---

### 3.5 `assistant/core/permissions/rules.py`（Layer 3 规则引擎）

1. **规则格式**：`tool_name(glob_pattern)`，例如 `run_shell(git *)`、`write_file(docs/*)`、`read_file(*)`；
   - `parse_rule(raw: str, effect: DecisionEffect) -> Rule`（非法语法抛 `ValueError`）；
   - `Rule(tool_name: str, pattern: str, effect: DecisionEffect)`，`matches(tool_name, content)` 使用 `fnmatchcase` / `fnmatch` 匹配。
2. **工具目标提取（`extract_target(tool_name: str, arguments: dict[str, Any]) -> str`）**：
   - `run_shell` → `arguments.get("command", "")`
   - `read_file` / `write_file` / `edit_file` → `arguments.get("file_path", "")`
   - `glob` / `grep` → `arguments.get("path", ".")`（**注意：提取路径而非 pattern，确保沙箱与规则能管住搜索目录！**）
   - 其他自定义工具 → 取 `file_path` / `path` / `command` 或 JSON 摘要。
3. **三层 YAML 规则文件（`RuleEngine`）**：
   - 构造参数：`user_rules_path: Path | None = None`、`project_rules_path: Path | None = None`、`local_rules_path: Path | None = None`；
   - 默认路径约定（由 `create_default_checker` 装配）：
     - 用户级：`~/.assistant/permissions.yaml`
     - 项目级：`<project_root>/.assistant/permissions.yaml`
     - 本地级：`<project_root>/.assistant/permissions.local.yaml`
   - **严格优先级（修复原版倒置 bug）**：
     `evaluate(self, tool_name: str, target: str) -> DecisionEffect | None` 按 **本地级 → 项目级 → 用户级** 顺序查找，每层内部从后往前（后写覆盖先写），命中第一条即返回。
   - `append_local_rule(self, rule: Rule) -> None`：追加写入 `local_rules_path`（自动去重避免重复写入同一条规则）。
   - `list_rules(self) -> list[dict[str, str]]`：返回带来源层级（`local` / `project` / `user`）的规则列表，供 `/api/permissions/rules` 展示。

---

### 3.6 `assistant/core/permissions/checker.py`（五层综合判定器）

```python
@dataclass(frozen=True)
class PermissionDecision:
    effect: DecisionEffect       # "allow" | "deny" | "ask"
    reason: str
    layer: str                   # "dangerous" | "requires_approval" | "safe_command" | "sandbox" | "session" | "rule" | "mode"
    allow_persist: bool = True   # requires_approval=True 的高风险外部工具置 False，禁止“永久/本会话放行”
```

`PermissionChecker.check(self, tool: Tool, arguments: dict[str, Any]) -> PermissionDecision` 严格按以下顺序判定：

1. **Layer 1a — 高危命令黑名单**（仅 `tool.category == "command"`）：
   - `detector.detect(target)` 命中 → 立刻返回 `deny`（`layer="dangerous"`，不可覆盖）。
2. **Layer 1b — 不可逆外部工具硬门禁**（`getattr(tool, "requires_approval", False)` 为 `True`）：
   - 无论当前模式是否是 `bypass`、无论是否配置了规则 → 强制返回 `ask`（`layer="requires_approval"`, `allow_persist=False`）。
3. **Layer 2 — 路径沙箱**（当工具为 `read_file`/`write_file`/`edit_file`/`glob`/`grep` 且提取到路径）：
   - `action = "write"` if `tool.category == "write"` else `"read"`；
   - `sb = self.sandbox.check(target, action=action)`；
   - 若 `not sb.allowed`：
     - `sb.hard_deny` 为 `True` → 返回 `deny`（`layer="sandbox"`，即使是 `bypass` 模式也绝不放行敏感文件或越权写入！）；
     - `sb.hard_deny` 为 `False` 且 `self.mode != PermissionMode.BYPASS` → 返回 `ask`（`layer="sandbox"`, `allow_persist=False`）。
4. **Layer 1c — 严格只读安全命令自动放行**（`tool.category == "command"` 且 `self.mode != PermissionMode.PLAN`）：
   - 若 `is_safe_command(target)` 为 `True`（且未命中 `deny` 规则）→ 返回 `allow`（`layer="safe_command"`）。
5. **Layer 3a — 会话级临时放行（内存态，优先级高于持久化规则）**：
   - 先检查 `rule_engine` 是否显式 `deny`（显式 `deny` 规则优先于临时放行）；若未命中 `deny` 且命中 `self._session_allowed`（支持精确匹配和 `fnmatch` 通配）→ 返回 `allow`（`layer="session"`）。
6. **Layer 3b — 三层 YAML 规则引擎**：
   - 对 `run_shell` 的复合命令按 `&&` / `||` / `;` / `|` 拆分为子命令逐段评估：任一段 `deny` → `deny`；任一段 `ask` → `ask`；全部段均 `allow` → `allow`；其余视为未命中（交由 Layer 4）；
   - 其他工具直接评估 `rule_engine.evaluate(tool.name, target)`；命中 `allow` / `deny` / `ask` 即返回（`layer="rule"`）。
7. **Layer 4 — 四档权限模式兜底**：
   - 调用 `mode_decide(self.mode, tool.category)` 返回 `allow` / `deny` / `ask`（`layer="mode"`）。

辅助方法：
- `add_session_allow(self, tool_name: str, pattern: str) -> None`
- `add_permanent_allow(self, tool_name: str, pattern: str) -> None`（写入 `rule_engine.append_local_rule`）
- `clear_session_allows(self) -> None`
- `build_approval_pattern(self, tool_name: str, arguments: dict[str, Any]) -> str`：为“本会话/永久放行”生成合理默认模式（例如 `run_shell("git status")` → `"git *"`，普通文件工具 → 目标路径）。
- `describe_action(self, tool_name: str, arguments: dict[str, Any]) -> str`：生成可读操作摘要。
- 工厂函数：`create_default_checker(project_root: str | Path, mode: PermissionMode = PermissionMode.DEFAULT, user_rules_path: Path | None = None) -> PermissionChecker`。

---

### 3.7 `assistant/core/events.py` 与 `assistant/core/agent.py`（HITL 挂起集成）

1. **`assistant/core/events.py` 新增**：
   ```python
   ApprovalAction = Literal["allow_once", "allow_session", "allow_always", "deny"]

   @dataclass(frozen=True)
   class ApprovalDecision:
       action: ApprovalAction
       updated_arguments: dict[str, Any] | None = None
       feedback: str = ""

   @dataclass(frozen=True)
   class AgentPermissionRequest:
       request_id: str
       tool_id: str
       tool_name: str
       arguments: dict[str, Any]
       description: str
       reason: str
       allow_persist: bool
       future: asyncio.Future[ApprovalDecision]
   ```
   将 `AgentPermissionRequest` 并入 `AgentEvent` 联合类型。

2. **`assistant/core/tools/base.py` 新增**：
   - `Tool` 类属性增加 `requires_approval: bool = False`。

3. **`assistant/core/agent.py` 集成**：
   - `AgentMode` 升级兼容 4 档模式：`AgentMode = Literal["plan", "default", "accept_edits", "bypass"]`；
   - `Agent.__init__` 增加可选参数 `permission_checker: PermissionChecker | None = None`（默认 `None`，**完全向后兼容 Step 3 全部测试**）；
   - 当 `permission_checker` 不为 `None` 时：
     - 同步 `permission_checker.mode = PermissionMode(effective_mode)`；
     - 在工具分批 `partition_tool_calls` 前/中，若某调用预检结果为 `ask` 或 `deny`，将其视为非并发安全（单独串行批，避免多个审批弹窗同时撞车）；
     - 执行单个工具前调用 `decision = self.permission_checker.check(tool, call.arguments)`：
       - `decision.effect == "deny"` → 不执行工具，直接返回 `ToolResult(output=f"Permission denied ({decision.layer}): {decision.reason}", is_error=True)`，**不终止 Agent Loop**；
       - `decision.effect == "ask"` →
         1. 创建 `future = asyncio.get_running_loop().create_future()`，生成唯一 `request_id`；
         2. `yield AgentPermissionRequest(...)`；
         3. `approval = await future`（若收到 `asyncio.CancelledError` 走现有配对兜底）；
         4. 若 `approval.action == "deny"`：拼接反馈理由（如有）返回 `ToolResult(output=f"User denied tool '{call.tool_name}'" + (f": {approval.feedback}" if approval.feedback else ""), is_error=True)`，**不终止 Agent Loop**；
         5. 若批准：
            - 若 `approval.updated_arguments is not None`：采用修改后的参数，并**重新执行 Layer 1 黑名单与 Layer 2 路径沙箱硬校验**（若改出越权或高危命令则直接 `deny`！）；
            - 若 `approval.action == "allow_session"` 且 `decision.allow_persist` → 调用 `add_session_allow`；
            - 若 `approval.action == "allow_always"` 且 `decision.allow_persist` → 调用 `add_permanent_allow`；
            - 执行工具；若用户附带了 `approval.feedback` 或修改了参数，可在结果末尾附注 `[User note: ...]` 让模型知晓人类改动并顺着新方向继续。

---

### 3.8 `assistant/server/app.py` 与 `assistant/web/index.html`（可编辑审批卡片与断线恢复）

1. **`create_app` 扩展（向后兼容 Step 1–3）**：
   ```python
   def create_app(
       config: AppConfig | None = None,
       client_factory: Callable[[ProviderConfig], LLMClient] = create_client,
       tool_registry: ToolRegistry | None = None,
       sessions_dir: str | Path | None = None,
       permission_checker: PermissionChecker | None = None,
   ) -> FastAPI:
   ```
   - 当 `permission_checker is None` 时，自动推断 `project_root`（优先取 `registry.list_tools()[0].work_dir`，否则 `Path.cwd()`），并调用 `create_default_checker(project_root)`（**注意：在测试环境使用 `tmp_path` 作为 `work_dir` 时，自动避免读到开发者宿主机的 `~/.assistant/permissions.yaml` 可选传参或隔离**；在 `create_default_checker` 中支持 `user_rules_path`，测试可直接传 `tmp_path`）。
   - `app.state.pending_approvals: dict[str, dict[str, Any]]`：记录当前挂起的审批项（含 `request_id`, `tool_id`, `tool_name`, `arguments`, `description`, `reason`, `allow_persist`, `future`）；
   - 处理 `AgentPermissionRequest` 时：
     - 存入 `pending_approvals[req.request_id]`；
     - 广播 `{"type": "approval_request", "request_id": ..., "tool_id": ..., "tool_name": ..., "arguments": ..., "description": ..., "reason": ..., "allow_persist": ...}`；
   - **双通道提交审批**：
     - REST：`POST /api/approvals/{request_id}`，Body：
       ```json
       {
         "action": "allow_once",
         "updated_arguments": null,
         "feedback": ""
       }
       ```
       不存在返回 `404`；若该审批已处理返回 `409`；否则设置 `future.set_result(ApprovalDecision(...))`，移出 `pending_approvals`，并广播 `{"type": "approval_resolved", "request_id": ..., "action": ...}`。
     - WebSocket：`{"type": "approval_response", "request_id": ..., "action": ..., "updated_arguments": ..., "feedback": ...}`，复用同一套解决逻辑。
   - **断线重连恢复**：`GET /api/state` 增加 `"pending_approvals": [...]`（不含 `future` 对象，可 JSON 序列化）；
   - **任务取消清理**：若后台任务被取消或服务关闭，自动取消并清空所有残留 `pending_approvals`，防止内存泄漏或前端假死卡片。
   - **模式与规则接口**：
     - `POST /api/mode` 支持 `"plan" | "default" | "accept_edits" | "bypass"`；
     - 新增 `GET /api/permissions/rules` 返回三层规则与当前会话级临时放行列表。

2. **`assistant/web/index.html`（四档模式弹出菜单 + 手机端可编辑审批卡片）**：
   - 顶栏模式切换改为**带图标和中文说明的弹出菜单（Popover）**：
     - 触发按钮显示当前模式的图标与中文名（如 `变更前确认 ▾`，`完全访问` 状态给醒目警示色）；
     - 点击展开悬浮菜单，包含 4 项（`计划模式` 下方带一条细分隔线，当前选中项右侧显示 `✓`）：
       1. `计划模式` — 副标题 `编辑前先出计划。`（`plan`）
       2. `变更前确认` — 副标题 `改文件前先问我。`（`default`）
       3. `自主模式` — 副标题 `在有风险时询问`（`accept_edits`）
       4. `完全访问` — 副标题 `减少确认次数。`（`bypass`）
     - 点击菜单外部或按 `Esc` 自动收起，生成中禁用切换。
   - 收到 `approval_request`（或 `syncState()` 发现 `state.pending_approvals` 非空）时，在对话流底部渲染一张**移动端友好的审批确认卡片**：
     - 显示工具名、操作摘要、拦截原因；
     - 提供可编辑的参数文本区（格式化 JSON，用户可直接改草稿正文/参数，前端做基础 JSON 语法校验并提示）；
     - 提供可选的“备注/拒绝理由”输入框；
     - 操作按钮：`允许一次`、`本会话放行`（仅 `allow_persist=true` 时显示）、`永久放行`（仅 `allow_persist=true` 时显示）、`拒绝`；
     - 点击后调用 `POST /api/approvals/{request_id}`，收到 `approval_resolved` 后把卡片切换为只读已处理状态（多端同步自动消失/锁定，不会重复点击）。

---

## 4. 单元测试与验收标准

全部测试必须通过 `uv run python -m pytest -v`（零警告、无需真实 API Key，Step 1–3 原有 101 个测试全部保持通过）：

1. **`tests/test_permissions.py`**（五层防御全覆盖）：
   - Layer 1 黑名单：拦截 `rm -rf /`、`curl ... | bash`、`Remove-Item -Recurse -Force C:\`、`iex (irm ...)`，且在 `bypass` 模式下依然 `deny`；
   - Layer 1 安全命令：`git status`、`ls` 自动 `allow`；`git status && rm -rf x`、`find . -exec rm {} ;`、`sed -i ...` 绝不自动放行；
   - Layer 1b `requires_approval=True` 工具在 `bypass` 模式下仍强制 `ask` 且 `allow_persist=False`；
   - Layer 2 路径沙箱：工作区内正常通过；`config.yaml`、`.env`、`.env.local` 读写均硬拒绝；工作区外写操作硬拒绝、读操作触发 `ask`；不存在的新子文件路径与符号链接逃逸正确拦截；`glob`/`grep` 的 `path` 参数同样受沙箱约束；
   - Layer 3 规则引擎：**验证严格优先级 `会话级 > 本地级 > 项目级 > 用户级`**，验证同层后写覆盖先写，验证 `run_shell` 复合命令分段校验（`git status && rm a.txt` 不会因 `run_shell(git *)` 被整体放行），验证 `append_local_rule` 持久化与去重；
   - Layer 4 四档模式矩阵（`plan` / `default` / `accept_edits` / `bypass`）逐一断言。

2. **`tests/test_os_sandbox.py`**：
   - `BwrapSandbox.wrap()` 正确拼装 `--ro-bind / /`、`--bind`（可写路径）、`--ro-bind`（禁写路径覆盖）、`--unshare-net`（网络开关）；
   - `NoopSandbox.available()` 为 `False` 且 `wrap()` 原样返回命令。

3. **`tests/test_agent.py`（补充 HITL 测试）**：
   - 写工具触发 `AgentPermissionRequest`，批准 `allow_once` 后正常写入；
   - 批准并传入 `updated_arguments` 时，实际写入的是用户修改后的内容；
   - 若 `updated_arguments` 改成越权路径或高危命令，重新校验直接拦截拒绝；
   - 拒绝 `deny` 并附带 `feedback` 时，Agent Loop **不终止**，把拒绝理由回灌给下一轮 LLM 调整策略；
   - `allow_session` 放行后，同会话第二次调用同一模式不再弹 `AgentPermissionRequest`。

4. **`tests/test_server.py`（补充 Web 审批与重连恢复测试）**：
   - 触发 `write_file` 时 WS 收到 `approval_request`，同时 `GET /api/state` 的 `pending_approvals` 包含该挂起请求（验证手机断线重连后能找回待审批卡片）；
   - 通过 `POST /api/approvals/{request_id}` 修改参数并批准后，WS 收到 `approval_resolved` → `tool_result` → 最终答复 → `done`，且磁盘文件写入的是修改后的内容；
   - 拒绝审批时，LLM 收到拒绝反馈并继续给出替代回复；
   - `GET /api/permissions/rules` 返回规则列表，且 `POST /api/mode` 支持四档模式切换。

### 人工联调验收
1. 启动 `uv run python -m assistant.server.app`；
2. 在网页提问：“帮我在当前目录创建一个 `hello_test.txt` 写入 `hello`”；
3. 页面自动弹出可编辑审批卡片，直接在卡片里把 `"content"` 改成 `"hello edited from mobile"` 后点“允许一次”，确认磁盘文件写入了修改后的内容且模型收尾汇报；
4. 再让它执行 `rm -rf /` 或读取 `config.yaml`，验证直接被硬拦截拒绝且模型不会崩溃、能给出合理解释。

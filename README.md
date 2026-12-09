# 会成长的个人助手

> 通用 Coding Agent 引擎 + 移动端优先 Web 界面 + 终端 TUI，同时作为 GSE 2026 实验的统一底座。

用一句话描述：**一个可本地运行、权限可控、可扩展（Skill / Hook / MCP / SubAgent）的个人编程助手。**

- 引擎内核与界面彻底解耦：`assistant/core/` 不依赖任何 UI 框架，只向上输出异步事件流。
- 一套引擎，三种前端：Textual 终端 TUI、非交互 `-p` 模式、FastAPI + WebSocket 单页 Web。
- 零构建前端：纯原生 HTML / CSS / JS，不依赖 npm、Vite 或任何外部 CDN，离线可用。

---

## 目录

- [核心特性](#核心特性)
- [快速开始](#快速开始)
- [三种运行方式](#三种运行方式)
- [配置说明](#配置说明)
- [权限与安全](#权限与安全)
- [内置命令](#内置命令)
- [Web 界面](#web-界面)
- [个性化扩展](#个性化扩展)
- [项目结构](#项目结构)
- [测试](#测试)
- [开发规范](#开发规范)
- [路线图](#路线图)

---

## 核心特性

| 能力 | 说明 |
|---|---|
| 多 Provider 流式对话 | 统一 `LLMClient` 抽象，支持 OpenAI 兼容（DeepSeek 等）与 Anthropic 协议，含思考流（reasoning）渲染 |
| 异步 ReAct Agent Loop | 全链路 `asyncio`：LLM 调用、工具执行、审批挂起、WebSocket 推送统一异步 |
| 工具系统 | 6 个核心文件/命令工具（`read_file` / `write_file` / `edit_file` / `run_shell` / `glob` / `grep`）+ 内置引擎工具（`load_skill` / `save_memory` / `tool_search` / `agent` / `search_knowledge` / `reindex_knowledge`） |
| 五层权限防御 | 危险命令黑名单、强制审批工具、路径沙箱、规则引擎、四档模式矩阵，另可选 OS 级沙箱（bwrap） |
| HITL 人在回路 | 需审批的工具调用会挂起，由用户在界面编辑 JSON 参数后允许一次 / 本会话放行 / 永久放行 / 拒绝 |
| 结构化提示词 | 7 模块系统提示词 + 缓存通道 + 三层项目指令（支持安全 `@include`）+ 四类自动记忆 |
| Skill 能力包 | 两阶段加载（先索引后正文），支持 `mode: fork` 隔离执行；内置 `summarize-learnings` / `commit` / `review` / `test` |
| Hook 生命周期 | 覆盖会话、轮次、收发、工具、审批、压缩、错误等事件；支持 command / prompt / http / agent 四种动作 |
| 两层上下文压缩 | 大工具结果落盘截断 + 结构化摘要保留近期原文，连续失败自动熔断，可手动 `/compact` |
| 会话持久化 | JSONL 全量轨迹（含审批修改与拒绝理由），支持多会话切换、撤销上一轮、置顶与项目分组 |
| MCP 接入 | stdio 与 Streamable HTTP 双传输，工具延迟加载（`tool_search`）按需发现 |
| SubAgent 协作 | SubAgent 并行执行 + Git Worktree 隔离 + 后台任务与 Trace 记录 |
| 个人知识库 | Markdown 笔记目录 + SQLite FTS5 增量索引，回答中输出 `[来源: knowledge/...:行号]` 并可点击溯源 |

---

## 快速开始

### 环境要求

- Python >= 3.11（推荐 3.12）
- [uv](https://github.com/astral-sh/uv)（依赖与虚拟环境管理）
- Windows 原生 / Linux / WSL 均可运行

### 1. 安装依赖

```bash
uv sync
```

### 2. 准备配置

```bash
cp config.example.yaml config.yaml
```

设置环境变量（不要把 Key 写进仓库）：

```bash
# Windows PowerShell
$env:DEEPSEEK_API_KEY = "sk-..."
$env:ANTHROPIC_API_KEY = "sk-ant-..."

# Linux / macOS
export DEEPSEEK_API_KEY="sk-..."
```

按需修改 `config.yaml` 中的 `default_provider` 与 `providers` 列表。

### 3. 启动

```bash
# 终端交互界面（默认）
uv run assistant

# 单次非交互执行
uv run assistant -p "解释一下 assistant/core/agent.py 的主循环"

# Web 界面（本机）
uv run assistant --web

# Web 界面（局域网 / 手机访问，监听 0.0.0.0）
uv run assistant --remote --port 8000
```

浏览器打开 `http://127.0.0.1:8000` 即可对话。

> **Windows 提示**：若系统开启了“智能应用控制”导致 `uv run assistant` 被拦截（`os error 4551`），可改用等价命令 `uv run python -m assistant`（参数完全一致）。

---

## 三种运行方式

### 1. 终端 TUI

```bash
uv run assistant [--mode plan] [--provider deepseek-chat] [--session <session_id>]
```

- `Enter` 发送，`Shift+Enter` / `Ctrl+J` 换行，`↑` / `↓` 翻阅输入历史
- `Shift+Tab` 循环切换权限模式，`Ctrl+O` 展开 / 收起工具调用块
- `Esc` 关闭补全弹窗或取消当前生成；`Ctrl+C` 生成中先中断当前回复，空闲时优雅退出
- 输入 `/` 触发斜杠命令补全，`@` 触发工作区文件路径补全并安全展开文件内容

### 2. 非交互模式

```bash
uv run assistant -p "<提示词>" --output-format text
uv run assistant -p "<提示词>" --output-format stream-json
```

`stream-json` 输出 NDJSON 事件流，便于脚本、CI 或后续评测流水线消费。

### 3. Web 服务

```bash
uv run assistant --web            # 127.0.0.1:8000
uv run assistant --remote         # 0.0.0.0:8000
uv run assistant --web --port 8080 --host 127.0.0.1
```

也可直接启动模块（等价于 `--remote`）：

```bash
uv run python -m assistant.server.app --port 8000
```

### 常用参数

| 参数 | 说明 |
|---|---|
| `--mode` | 权限模式：`default` / `plan` / `accept_edits` / `bypass` |
| `--provider` | 指定 Provider 名称，默认读取 `default_provider` |
| `--work-dir` | 工作目录，默认当前目录（决定沙箱根路径） |
| `--config` | 配置文件路径，默认 `./config.yaml` |
| `--session` | 恢复指定历史会话 |
| `-p, --prompt` | 非交互单次执行 |
| `--output-format` | `text` 或 `stream-json` |
| `--web` / `--remote` | 启动 Web 服务（本机 / 局域网） |
| `--host` / `--port` | Web 监听地址与端口 |
| `--alt-screen` | TUI 使用备用屏（默认保留终端滚动回看） |

---

## 配置说明

`config.yaml` 结构（字段与 `config.example.yaml` 一致）：

```yaml
default_provider: deepseek-chat

providers:
  - name: deepseek-chat          # Provider 唯一名称
    protocol: openai             # openai | anthropic
    model: deepseek-chat         # 实际模型名
    base_url: https://api.deepseek.com/v1
    api_key: ${DEEPSEEK_API_KEY} # 支持 ${ENV_VAR} 展开，缺失会直接报错
    thinking: false              # 是否启用思考流
    context_window: 128000       # 可选，默认 128000
```

说明：

- `api_key` 支持 `${ENV_VAR}` 语法，建议始终用环境变量。
- `name` 重复、`protocol` 非法、`providers` 为空、`default_provider` 不存在都会在启动时抛出配置错误。
- `GET /api/providers` 只返回脱敏信息，不会包含 `api_key`。

---

## 权限与安全

### 四档权限模式

| 模式 | 名称 | 行为 |
|---|---|---|
| `plan` | 计划模式 | 只读调研，编辑前先出计划 |
| `default` | 变更前确认 | 写文件、执行命令前先询问 |
| `accept_edits` | 自主模式 | 常规操作自动放行，有风险时询问 |
| `bypass` | 完全访问 | 尽量减少确认次数 |

注意：`bypass` 也不能绕过危险命令黑名单、敏感文件保护，以及标记为 `requires_approval` 的工具。

### 五层防御

1. **危险命令黑名单**：`rm -rf /`、管道执行远程脚本、递归强删等直接拒绝，任何模式都不放行。
2. **强制审批工具**：声明 `requires_approval=True` 的工具即使 `bypass` 仍会请求确认，且不允许持久放行。
3. **路径沙箱**：工作区外写操作硬拒绝，读操作触发审批；`config.yaml`、`.env` 等敏感文件读写硬拒绝；`glob` / `grep` 的路径参数同样受约束。
4. **规则引擎**：优先级 `会话级 > 本地级 > 项目级 > 用户级`，支持命令通配符，复合命令逐段校验。
5. **模式矩阵**：四档模式对读写、执行、网络等动作的最终裁决。

Linux / WSL 下可额外启用 OS 级隔离（bwrap）；Windows 默认使用应用层路径沙箱。

### 安全底线

- `config.yaml`、`.env`、会话存档 `.assistant/`、个人笔记 `knowledge/` 均已加入 `.gitignore`。
- 发邮件、提交表单等不可逆外部操作必须经过后端硬审批门禁，不允许仅靠提示词约束模型。

---

## 内置命令

斜杠命令在 CLI 与 Web 中通用（Web 输入 `/` 会弹出补全菜单）。

| 命令 | 作用 |
|---|---|
| `/help [命令]` | 列出全部命令或查看单个命令用法 |
| `/plan [任务]` | 切换到计划模式，可附带任务直接规划 |
| `/do [任务]` | 切回默认执行模式，可附带任务直接执行 |
| `/compact [重点]` | 手动压缩上下文，保留近期原文与恢复快照 |
| `/clear` | 清空当前会话、激活 Skill、会话放行与压缩状态 |
| `/session` | 列出 / 新建 / 加载 / 删除历史会话 |
| `/memory` | 查看自动记忆条目与索引摘要 |
| `/permission` | 查看或切换权限模式 |
| `/status` | 查看会话、模型、权限、上下文与累计用量 |
| `/tasks [cancel <id>]` | 查看后台 SubAgent 任务与 Trace，或取消任务 |
| `/worktree [list\|create\|remove]` | 管理受管 Git Worktree |
| `/skills [reload]` | 列出 Skill 与激活状态，或热重载 |
| `/hooks [reload]` | 列出 Hook，或重新加载三层 YAML |
| `/mcp [reload]` | 查看 MCP Server 状态，或重连 |

CLI 终端额外提供 `/provider [name]`（查看或切换模型）、`/undo`（撤销上一轮并把原提问放回输入框）、`/exit`（别名 `/quit`，安全退出）。

---

## Web 界面

- **左侧会话栏**：置顶 / 项目分组 / 最近三类分区，支持新建（空会话防重复复用）、删除（二次确认），桌面端支持平滑折叠为 `52px` 快捷图标栏（`Ctrl+B`），移动端支持手势抽屉。
- **项目绑定**：为会话绑定一个本地代码目录，该会话的读写与命令都在此目录内执行，并启用独立路径沙箱（零全局 `os.chdir()`）。
- **消息操作与目录定位**：用户消息下方显示发送时间、复制与撤销上一轮（撤销后原消息自动回到输入框）；聊天区左侧提供会话目录条（Outline Minimap）悬停预览与一键跳转。
- **流式渲染与后台多会话**：逐字输出、思考过程折叠、工具调用卡片（参数 / 结果 / 耗时 / 成功失败）、实时与每轮精确 `tok/s`；模型回复期间可自由切换到其他会话并发对话。
- **HITL 审批卡片**：可直接编辑 JSON 参数、填写拒绝理由，支持允许一次 / 本会话放行 / 永久放行 / 拒绝。
- **断线恢复**：重连后通过 `/api/state` 回放进行中的事件流，并恢复未处理的审批卡片。
- **知识库抽屉**：搜索笔记、刷新索引、按行号高亮阅读原文；正文中的来源徽章可直接跳转。
- **运行面板**：只读查看 Agents / 后台任务 / Worktree / MCP 状态。
- **明暗主题**：默认 Codex 深色主题，支持手动切换深浅色并在本地记忆。

### 主要 HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查 |
| GET | `/api/state` | 会话状态、上下文占用、进行中事件、待审批列表 |
| GET / POST | `/api/providers` / `/api/provider` | 查询 / 切换 Provider |
| POST | `/api/mode` | 切换权限模式 |
| GET / POST | `/api/sessions` | 会话列表 / 新建（空会话复用） |
| POST | `/api/sessions/{id}/load` | 加载历史会话 |
| DELETE | `/api/sessions/{id}` | 删除会话（自动切换） |
| PATCH | `/api/sessions/{id}` | 置顶 / 归入项目 |
| POST | `/api/sessions/undo` | 撤销上一轮 |
| GET / POST | `/api/projects` | 项目列表 / 新建项目（可选绑定本地目录） |
| DELETE | `/api/projects/{id}` | 删除项目（解绑会话，不删聊天记录） |
| POST | `/api/clear` / `/api/compact` | 清空 / 压缩上下文 |
| GET / POST | `/api/commands` / `/api/command` | 斜杠命令列表 / 执行 |
| POST | `/api/approvals/{id}` | 提交审批决定 |
| GET | `/api/knowledge` `/api/knowledge/search` `/api/knowledge/doc` | 知识库列表 / 搜索 / 原文 |
| POST | `/api/knowledge/reindex` | 重建索引 |
| GET | `/api/agents` `/api/tasks` `/api/worktrees` `/api/mcp` | 只读运行状态 |

`WS /ws` 上行支持 `chat` / `cancel` / `ping` / `approval_response`；下行事件包括
`thinking_delta`、`text_delta`、`tool_call_start`、`tool_use`、`tool_result`、`turn_complete`、
`done`、`approval_request`、`approval_resolved`、`compact`、`command_result`、`user_message`、
`hook_notification`、`subagent_event`、`session_updated`、`mode_changed`、`error`、`pong`。

---

## 个性化扩展

多数扩展支持「用户级 + 项目级」分层，部分配置还支持本地级（`*.local.yaml`），越靠近项目优先级越高。

| 类型 | 位置 | 说明 |
|---|---|---|
| 全局指令 | 项目 `AGENTS.md`、`.assistant/INSTRUCTIONS.md`、`~/.assistant/AGENTS.md` | 三层拼接，支持安全 `@include`，注入系统提示词 |
| 自动记忆 | `~/.assistant/memory/`、`.assistant/memory/` | 用户偏好与项目规则，自动生成索引 |
| Skill | `~/.assistant/skills/`、`.assistant/skills/` | Markdown + frontmatter，可限制工具白名单与执行模式 |
| 自定义命令 | `~/.assistant/commands/`、`.assistant/commands/` | Markdown 定义，支持 `$ARGUMENTS`；子目录即命名空间 |
| Hook | `~/.assistant/hooks.yaml`、`.assistant/hooks.yaml`、`.assistant/hooks.local.yaml` | 事件 + 条件 + 动作（command / prompt / http / agent） |
| SubAgent | `~/.assistant/agents/`、`.assistant/agents/` | 定义专属提示词、工具子集、权限模式与隔离策略 |
| MCP Server | `~/.assistant/mcp.yaml`、`.assistant/mcp.yaml`（Web 另支持 `.assistant/mcp.local.yaml`） | stdio 或 Streamable HTTP |
| 权限规则 | `~/.assistant/permissions.yaml`、`.assistant/permissions.yaml`、`.assistant/permissions.local.yaml` | allow / ask / deny 规则，支持命令通配符 |
| 个人知识库 | `knowledge/` | Markdown 笔记，自动增量索引并生成 `index.md` |

---

## 项目结构

```text
GSE/
├── AGENTS.md                  # 开发约束与 Git 规范
├── pyproject.toml             # 依赖、脚本入口与 pytest 配置
├── config.example.yaml        # 脱敏配置模板
├── assistant/
│   ├── __main__.py            # CLI 入口（TUI / -p / --web / --remote）
│   ├── cli/                   # Textual TUI 与 CLI 运行时
│   ├── core/                  # 引擎内核（不依赖任何 UI）
│   │   ├── config.py          # 配置加载与校验
│   │   ├── client.py          # 唯一允许 import openai / anthropic 的模块
│   │   ├── agent.py           # 异步 ReAct Agent Loop
│   │   ├── events.py          # 统一事件流
│   │   ├── conversation.py    # 对话历史
│   │   ├── session.py         # JSONL 会话、项目与置顶
│   │   ├── prompts.py         # 结构化系统提示词
│   │   ├── serialization.py   # 消息与工具块序列化
│   │   ├── tools/             # 工具接口、注册表与 6 个核心工具
│   │   ├── permissions/       # 五层权限与沙箱
│   │   ├── memory/            # 指令加载与自动记忆
│   │   ├── skills/            # Skill 解析、加载与执行
│   │   ├── context/           # 上下文压缩与熔断
│   │   ├── commands/          # 斜杠命令注册与分发
│   │   ├── hooks/             # Hook 引擎、条件与执行器
│   │   ├── mcp/               # MCP 客户端、传输与适配
│   │   ├── agents/            # SubAgent 定义、任务与 Trace
│   │   └── worktree/          # Git Worktree 隔离
│   ├── integrations/knowledge # 个人 Markdown 知识库（FTS5）
│   ├── server/app.py          # FastAPI + WebSocket 服务
│   └── web/index.html         # 零构建单页 Web 界面
├── tests/                     # 21 个 pytest 测试文件
├── docs/specs/                # 分步执行规格
└── knowledge/                 # 本地个人笔记（不入库）
```

---

## 测试

```bash
uv run pytest
```

- 全部测试使用假 Provider，无需真实 API Key。
- 覆盖配置、客户端、工具、Agent Loop、权限、记忆、Skill、知识库、压缩、命令、Hook、MCP、SubAgent、Worktree、CLI 与 Web 协议。
- 测试隔离在临时目录，不会读写宿主机 `~/.assistant`。

---

## 开发规范

详见 `AGENTS.md`，关键约定：

1. 开始任何步骤前先读 `AGENTS.md` 与 `docs/specs/stepXX-*.md`。
2. 只实现当前步骤，禁止提前实现后续阶段或改动无关文件。
3. 动手前先列出新建 / 修改的文件清单；规格有歧义先提问。
4. 代码完成必须运行 `uv run pytest`，全部通过才算完成。
5. 提交信息遵循 Conventional Commits：`feat(...)` / `fix(...)` / `refactor(...)` / `test(...)` / `docs(...)` / `chore(...)`。
6. 严禁提交 `config.yaml`、`.env`、API Key、密码、Cookie。

架构红线：

- `assistant/core/` 不得依赖 FastAPI、WebSocket 或任何 UI 框架。
- 只有 `assistant/core/client.py` 允许 `import openai` / `import anthropic`。
- 文件路径统一使用 `pathlib.Path.resolve()`，禁止硬编码分隔符。

---

## 路线图

- [x] Step 1–5B：多 Provider 流式对话、工具系统、Agent Loop、五层权限、提示词 / 记忆 / Skill、个人知识库
- [x] Step 8：两层上下文压缩与熔断
- [x] Step 9：斜杠命令、完整 Skill 执行模式、Hook 自动化
- [x] Step 10：MCP 双传输与工具延迟加载
- [x] Step 11：SubAgent 并行、Worktree 隔离、后台多会话
- [x] CLI：终端 TUI、`-p` 非交互模式、`stream-json` 输出
- [ ] Phase 3：`smail` 邮件持续联动、`ehall` 保守事务填报、Trajectory → 个人 Benchmark → 提示词自动评测闭环

---

## 说明

- 运行数据默认写入 `.assistant/`（会话 JSONL、知识库 SQLite、CLI 历史与日志），该目录不入库。
- 个人知识库内容含私人资料，`knowledge/` 已整体加入 `.gitignore`。
- 仓库地址：<https://github.com/huashenxiushi/jyy-GSE>

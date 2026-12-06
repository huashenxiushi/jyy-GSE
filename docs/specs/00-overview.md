# 全局架构蓝图（Overview）

> 项目暂定展示名：**会成长的个人助手**
> Python 内部包名：`assistant`
> 仓库路径：`d:\Coding\GSE`
> 运行环境：Python >= 3.11（推荐 3.12），使用 `uv` 管理依赖与虚拟环境；**优先支持 Windows 原生开发与运行**，同时兼容 Linux / WSL。

---

## 1. 项目总目标

本项目将 **通用 Coding Agent 引擎** 与 **GSE 2026 全部三项实验** 统一在同一套清晰分层的架构下：

| 层次 | 对应目标 | 核心能力 |
|---|---|---|
| **通用引擎层（`assistant/core/`）** | Coding Agent 内核（参考 `docs/references/mewcode-prompts.md`） | 多 Provider 流式对话、工具系统、异步 ReAct Loop、结构化提示词与缓存、五层安全隔离、两层上下文压缩、JSONL 会话与自动记忆、MCP 工具延迟加载、Skill、Hook、SubAgent 协作 |
| **交互与调度层（`assistant/server/`、`assistant/web/`）** | 手机端联动与后台常驻 | FastAPI + WebSocket 移动端优先 Web 界面、断线重连状态恢复、后台异步任务、可编辑业务审批卡片、定时调度与消息推送（未来可扩展轻量 CLI 入口） |
| **应用层（Lab 1 – Lab 3）** | GSE 2026 完整作品 | **Lab 1**：个人 Markdown 知识库溯源 + smail 持续联动 + ehall 保守事务 + Git 演化<br>**Lab 2**：`Deeper Research`（`effort` 算力预算 + BFS/DFS 多 Agent 探索 + 证据/测试校验循环）<br>**Lab 3**：`蒸馏你自己`（JSONL Trajectory 收集 + 个人偏好 Benchmark + Prompt 自动评测与迭代闭环） |

---

## 2. 不可违背的架构红线

1. **引擎与界面彻底解耦**：`assistant/core/` 禁止直接依赖 FastAPI、WebSocket 或任何 UI 框架；所有输出通过标准异步事件流（`StreamEvent` / `AgentEvent`）向上传递。
2. **SDK 隔离**：只有 `assistant/core/client.py` 允许 `import openai` / `import anthropic`；上层模块只能依赖抽象接口 `LLMClient` 与事件数据类。
3. **全链路原生异步**：LLM 调用、工具执行、审批挂起（`asyncio.Future`）、WebSocket 推送、后台调度与多 Agent 协作统一基于 `asyncio`。
4. **跨平台安全实现**：
   - 文件路径一律使用 `pathlib.Path.resolve()` 处理，禁止硬编码分隔符；
   - Shell 执行工具按平台自动适配（Windows 使用 PowerShell，Linux/macOS 使用 bash），统一 UTF-8 输出；
   - 沙箱抽成可插拔接口：Windows 默认启用应用层路径沙箱 + 黑名单 + 规则引擎，Linux/WSL 下可启用 OS 级隔离（如 `bwrap`）。
5. **安全与隐私底线**：
   - 禁止将 `config.yaml`、`.env`、API Key、密码、Cookie 提交进 Git；
   - 发邮件、提交 ehall 表单等不可逆外部操作，必须经过**后端硬审批门禁（HITL）**，由用户在前端明确确认后由后端代码执行，禁止仅靠提示词约束模型。
6. **为 Lab 2 / Lab 3 预留的零成本扩展位**：
   - **全量 JSONL 轨迹（Trajectory）**：后续会话持久化不仅记录消息与工具调用，也记录人工审批的修改与拒绝原因，直接作为 Lab 3 的反馈语料；
   - **可注入的运行配置**：`Agent` 预留 `effort` 预算参数与可替换 `prompt_profile`，供 Lab 2 深度研究调度器与 Lab 3 自动评测批量调用；
   - **前端顶栏扩展位**：从极简 HTML 对话页起步，预留审批中心、研究模式、评测对比的切换位置。

---

## 3. 目标目录结构（全阶段蓝图）

> ⚠️ **严格按阶段按需创建**：每个 Step 只允许创建当前 Spec 明确列出的目录和文件，禁止提前创建后续阶段的空文件或占位代码。

```text
GSE/
├── AGENTS.md                        # 开发约束与 Git 规范
├── pyproject.toml                   # uv 依赖与 pytest 配置
├── .gitignore
├── config.example.yaml              # 脱敏配置模板（config.yaml 不入库）
├── docs/
│   ├── references/
│   │   └── mewcode-prompts.md       # 参考章节整理（ch02-ch12）
│   └── specs/                       # 按步骤拆分的执行规格
│       ├── 00-overview.md
│       ├── step01-web-chat.md
│       └── ...
├── assistant/
│   ├── __init__.py
│   ├── core/                        # [Step 1+] 引擎内核（UI 无关）
│   │   ├── config.py                # [Step 1] YAML 配置与校验
│   │   ├── events.py                # [Step 1+] 统一异步事件流
│   │   ├── client.py                # [Step 1] 多模型 Provider 抽象
│   │   ├── conversation.py          # [Step 1] 对话历史管理
│   │   ├── tools/                   # [Step 2] 统一 Tool 接口与 6 大核心工具
│   │   ├── agent.py                 # [Step 3] 异步 ReAct Agent Loop
│   │   ├── permissions/             # [Step 4] 五层防御权限与沙箱
│   │   ├── prompts.py               # [Step 5A] 结构化系统提示词与缓存通道
│   │   ├── memory/                  # [Step 5A] 分级指令 @include、四类自动记忆与索引
│   │   ├── skills/                  # [Step 5A/9] Skill 能力包两阶段加载
│   │   ├── context/                 # [Step 8] 两层上下文压缩与熔断
│   │   ├── hooks/                   # [Step 9] Hook 生命周期自动化
│   │   └── mcp/                     # [Step 10] MCP 客户端与工具延迟加载
│   ├── server/                      # [Step 1+] FastAPI + WS + 审批 + 调度
│   │   └── app.py
│   ├── web/                         # [Step 1+] 移动端优先单页 Web UI
│   │   └── index.html
│   ├── integrations/                # [Step 5B-7] Lab 1 业务（知识库/smail/ehall）
│   ├── research/                    # [Phase 2] Lab 2 Deeper Research & Multi-Agent
│   └── eval/                        # [Phase 3] Lab 3 蒸馏你自己 & 自动化评测
└── tests/                           # 对应各模块的 pytest 单元测试
```

---

## 4. 分步演进路线

> **实际执行顺序调整说明**：Step 5B 完成后，优先完成核心引擎与 Lab 2（`Step 8 → Step 9 → Step 10 → Step 11`），再集中完成 Lab 1 外部集成（`Step 6 smail → Step 7 ehall`）与 Lab 3（`Step 12`）。保留原有编号不变以维持文档索引连续性。

### Phase 1（核心底座 + Lab 1 知识库）
- **Step 1**：YAML 6 字段多 Provider 流式对话 + DeepSeek 思考流 + 移动端单页 HTML Web（`step01-web-chat.md`）
- **Step 2**：统一 `Tool` 接口 + `ToolRegistry` + 6 个基础工具 + 流式工具调用解析
- **Step 3**：异步 `Agent Loop` + 事件流 + 后台任务执行 + JSONL 持久化与断线恢复
- **Step 4**：五层防御权限系统 + 手机端可编辑业务审批卡片
- **Step 5A**：结构化 7 模块系统提示词与缓存通道 + 三层项目指令（安全 `@include`）+ 四类自动记忆与索引注入 + 两阶段轻量 Skill 能力包（`step05a-context-memory-skill.md`）
- **Step 5B**：Lab 1 个人 Markdown 知识库（`knowledge/` 目录 + SQLite FTS5 增量索引 + 原文路径与行号精准溯源工具 + Web 查看与刷新，`step05b-knowledge-base.md`）

### Phase 2（核心引擎拉满 + Lab 2 Deeper Research，优先执行：8 → 9 → 10 → 11）
- **Step 8**：两层上下文压缩（大结果落盘 + 结构化摘要 + 失败熔断 + 恢复状态与信息保留测试，`step08-context-compression.md`）
- **Step 9**：斜杠命令分发 + 完整 Skill 执行模式 + Hook 自动化
- **Step 10**：MCP 客户端（stdio + Streamable HTTP）+ 工具延迟加载（Tool Search）
- **Step 11**：SubAgent / 多 Agent 并行协作与隔离 + **Lab 2 `Deeper Research`**（`effort` 档位 + BFS/DFS 探索与验证循环）

### Phase 3（Lab 1 外部集成 + Lab 3 蒸馏你自己，顺序：6 → 7 → 12）
- **Step 6**：`smail` 持续联动（IMAP/SMTP + `Message-ID` 幂等去重 + 后台轮询 + 手机草稿审批）
- **Step 7**：`ehall` 事务（Playwright 保守填报与登录态接管）+ 跨工具端到端闭环
- **Step 12**：**Lab 3 `蒸馏你自己`**（Trajectory 导出 → 个人偏好 Benchmark → Prompt 自动评测与迭代闭环）+ 真实评测数据归档 + UI 与演示打磨

---

## 5. 执行纪律（配合 `AGENTS.md`）

1. 开始任意 Step 前，必须先阅读 `AGENTS.md` 与对应 `docs/specs/stepXX-*.md`。
2. 动手前列出本次新建/修改的文件清单；发现歧义先提问，不自行假设。
3. 严禁提前实现后续 Step 的功能或改动无关文件。
4. 代码完成后必须运行 `uv run pytest`，全部通过方可宣称完成。

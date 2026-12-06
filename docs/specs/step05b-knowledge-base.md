# Step 5B Spec：Lab 1 个人 Markdown 知识库、统一检索架构与原文溯源

> 对应蓝图：Milestone 2 / Step 5B（NJU GSE 2026 Lab 1 核心能力：纯 Markdown 个人知识库 + 自动 `index.md` 索引 + 原文路径与行号精准溯源 + Notebook 风格轻量 Web 面板）
> 内部包名：`assistant`
> 前置文档：`AGENTS.md`、`docs/specs/00-overview.md`、`docs/specs/step05a-context-memory-skill.md`

---

## 1. 本步目标与严格边界

### 设计原则
1. **Markdown 是唯一真相源（Source of Truth）**：所有个人笔记以纯 Markdown 存放在项目 `knowledge/` 目录（人类可读、Obsidian/VS Code 可直接编辑、Git 可追踪演进）；`knowledge/index.md` 由系统全自动生成覆盖，作为人类与模型可读的总览目录。
2. **派生索引可随时重建、零外部依赖**：底层全文检索采用 Python 标准库 `sqlite3` + SQLite FTS5，数据库落盘到 `.assistant/knowledge.db`（已在 `.gitignore` 中排除），损坏或版本不匹配时自动重建，绝不影响 Markdown 原文。
3. **四层统一抽象，面向未来平滑扩展**：将「数据契约 → 解析切块协议 → 检索后端协议 → 统一门面服务」彻底解耦；Agent 工具与 FastAPI REST API 均为门面服务的薄封装。后续扩展向量检索 / 混合检索（BM25 + Vector）或 PDF 解析时，只需新增协议实现，上层零改动。
4. **复用现有工具，简洁高效**：写入/编辑知识库直接复用 Step 2 已有且受 Step 4 权限保护的 `write_file` / `edit_file`，读取完整上下文直接复用 `read_file`；本步只新增 2 个只读/索引工具（`search_knowledge`、`reindex_knowledge`），Plan Mode 下亦可正常查阅知识库。

### In Scope（本步必须实现）
1. **统一数据契约（`assistant/integrations/knowledge/models.py`）**：`DocumentMeta`、`KnowledgeChunk`、`SearchHit`、`IndexStats`、`DocumentView`。
2. **解析与语义切块协议（`assistant/integrations/knowledge/chunker.py`）**：`DocumentParser` Protocol + `MarkdownChunker`（YAML frontmatter 解析、忽略代码块内 `#` 注释、保留标题面包屑与精确 1-based 原文起止行号、超长段落重叠二次切分）。
3. **检索后端协议与中文友好 FTS5 实现（`assistant/integrations/knowledge/retriever.py`）**：`KnowledgeRetriever` Protocol + 中英混合分词器 `tokenize_for_fts`（解决 SQLite 默认分词搜不到中文及 trigram 搜不到 2 字中文词的问题）+ 线程安全且自愈的 `SQLiteFTSRetriever`。
4. **统一门面服务（`assistant/integrations/knowledge/service.py`）**：`KnowledgeBaseService` 负责目录安全扫描、`mtime + SHA-256` 增量同步、全自动生成 `knowledge/index.md`、搜索前自动轻量增量同步、按行读取原文。
5. **Agent 工具与提示词协同（`tools.py` + `prompts.py`）**：
   - `search_knowledge`（只读、可并发）与 `reindex_knowledge`（只读同步）；
   - 更新 `assistant/core/prompts.py`，明确**个人知识库（`knowledge/`）与自动记忆（`save_memory`）的分工**，并强制模型引用知识库时标注 `[来源: knowledge/<rel_path>:<start_line>-<end_line>]`。
6. **FastAPI REST API 与 Notebook 风格轻量 Web 面板（`app.py` + `index.html`）**：
   - 新增 4 个统一接口：`GET /api/knowledge`、`GET /api/knowledge/search`、`GET /api/knowledge/doc`、`POST /api/knowledge/reindex`；
   - 在单页 Web UI 顶栏增加「知识库」抽屉面板（文档目录、即时搜索、一键刷新、原文带行号高亮阅读），并支持在聊天回复中**直接点击 `[来源: knowledge/...:start-end]` 徽章跳转原文高亮行**。
7. **完整 `pytest` 单元测试**：零第三方新增依赖、测试完全隔离在 `tmp_path`（不触碰项目根目录 `knowledge/` 与 `.assistant/`），全部通过且零警告。

### Out of Scope（本步严禁提前实现）
- ❌ 专门的 `save_knowledge` 写入工具（本步直接复用现有 `write_file` / `edit_file`）
- ❌ Embedding 向量模型、外部向量库、PDF/Word 解析器（仅预留 `DocumentParser` / `KnowledgeRetriever` 协议接口）
- ❌ `smail` 邮件联动与 `ehall` 自动化（留给 Step 6 / Step 7）
- ❌ 两层上下文压缩（留给 Step 8）

---

## 2. 本步允许新建 / 修改的文件清单

### 新建文件
```text
assistant/integrations/__init__.py
assistant/integrations/knowledge/__init__.py
assistant/integrations/knowledge/models.py
assistant/integrations/knowledge/chunker.py
assistant/integrations/knowledge/retriever.py
assistant/integrations/knowledge/service.py
assistant/integrations/knowledge/tools.py
tests/test_knowledge.py
```

### 修改文件
```text
assistant/core/prompts.py
assistant/server/app.py
assistant/web/index.html
tests/test_server.py
```

*(注：`create_default_registry()` 保持 6 个核心代码工具不变，`test_tools.py` 无需修改；无需新增任何第三方 pip/uv 依赖。)*

---

## 3. 模块详细设计与接口契约

### 3.1 统一数据契约（`assistant/integrations/knowledge/models.py`）

```python
@dataclass(frozen=True)
class DocumentMeta:
    rel_path: str              # 相对 knowledge/ 的 POSIX 路径，如 "nju/reimburse.md"
    title: str                 # frontmatter.title > 首个 H1 > 文件名 stem
    tags: tuple[str, ...]      # 规范化后的标签元组
    summary: str               # frontmatter.summary/description > 正文首行摘要（<=120字）
    headings: tuple[str, ...]  # 一级/二级标题大纲（供自动生成 index.md）
    mtime: float               # 文件修改时间戳
    content_hash: str          # SHA-256 hex
    line_count: int            # 原文总行数
    chunk_count: int = 0       # 切块数

@dataclass(frozen=True)
class KnowledgeChunk:
    chunk_id: str              # "{rel_path}:{start_line}-{end_line}"
    rel_path: str
    title: str
    heading_path: str          # 如 "南大办事指南 > 财务报销"；无标题为空串
    tags: tuple[str, ...]
    start_line: int            # 1-based 原文起始行（含）
    end_line: int              # 1-based 原文结束行（含）
    content: str               # 原始块文本

@dataclass(frozen=True)
class SearchHit:
    chunk: KnowledgeChunk
    score: float               # 正数，越大越相关（统一 BM25 与未来向量检索方向）
    snippet: str               # 展示片段（<=300字）
    citation: str              # 固定格式："knowledge/{rel_path}:{start_line}-{end_line}"

@dataclass(frozen=True)
class IndexStats:
    total_docs: int
    indexed_docs: int          # 本次新增或重新切块索引的文档数
    skipped_docs: int          # 未变更而跳过的文档数
    removed_docs: int          # 已删除并清理索引的文档数
    total_chunks: int
    index_md_updated: bool     # 本次是否改写了 knowledge/index.md

@dataclass(frozen=True)
class DocumentView:
    meta: DocumentMeta
    start_line: int
    end_line: int
    total_lines: int
    lines: tuple[tuple[int, str], ...]  # (1-based line_no, line_text)
```

---

### 3.2 解析与语义切块（`assistant/integrations/knowledge/chunker.py`）

1. **统一协议**：
   ```python
   class DocumentParser(Protocol):
       extensions: tuple[str, ...]

       def parse(
           self,
           rel_path: str,
           raw_text: str,
           *,
           mtime: float,
       ) -> tuple[DocumentMeta, list[KnowledgeChunk]]: ...
   ```

2. **`MarkdownChunker` 核心行为**：
   - 构造参数：`max_chunk_chars: int = 1200`、`overlap_lines: int = 2`；`extensions = (".md", ".markdown")`；
   - **行号精确性保证**：
     - 先将 `\r\n` 统一转为 `\n`，再按 `\n` 切分为 1-based 原始行序列；
     - 解析开头可选的 YAML frontmatter（第 1 行为 `---`，匹配后续结束行 `---`）：解析成功时提取 `title`、`tags`（兼容 list 或逗号分隔字符串）、`summary`/`description`，**正文起始行严格从结束标记下一行开始计算**；YAML 损坏时静默降级为普通正文，绝不抛异常阻断索引；
     - 扫描正文时维护围栏代码块状态（```` ``` ```` 或 `~~~`），**代码块内部的 `# 注释` 不得识别为 Markdown 标题**；
   - **按标题语义切块**：
     - 识别 ATX 标题（`^#{1,6}\s+(.+?)\s*#*$`），维护层级栈生成 `heading_path`（如 `"H1 > H2 > H3"`），同时收集 H1/H2 文本作为 `DocumentMeta.headings`；
     - 同一标题节内若字符数超过 `max_chunk_chars`，优先按空行（段落边界）切分，仍超长则按行切分，相邻子块保留 `overlap_lines` 行重叠（确保重叠后 `start_line` 严格递增，不会出现重复 `chunk_id` 或死循环）；
     - 裁剪每个 chunk 首尾纯空行时同步收缩 `start_line` / `end_line`，保证 `1 <= start_line <= end_line <= line_count`；
     - 空文档或仅有 frontmatter 无正文时，仍生成 `DocumentMeta`（`chunk_count = 0`），`chunks = []`。

---

### 3.3 检索后端协议与 SQLite FTS5 实现（`assistant/integrations/knowledge/retriever.py`）

1. **中英混合分词器 `tokenize_for_fts(text: str) -> str`**：
   - 将文本转为适配 FTS5 的空格分隔 token 串，同时兼容中文短词与英文代码术语：
     - 英文/数字词（如 `PyTorch`、`ehall`、`os_error`、`v4.1`）：统一转小写保留原词；
     - 连续汉字串（`[\u4e00-\u9fff]+`）：输出每个单字以及相邻 2-gram（如 `"选课指南"` → `选 课 指 南 选课 课指 指南`）；
   - **原因说明**：SQLite 默认 `unicode61` 无法切分中文，内置 `trigram` 搜不到 2 字中文词（如 `"选课"`、`"报销"`）；本方案零第三方依赖、跨平台结果完全一致。

2. **统一检索后端协议**：
   ```python
   class KnowledgeRetriever(Protocol):
       def list_documents(self) -> list[DocumentMeta]: ...
       def get_document_meta(self, rel_path: str) -> DocumentMeta | None: ...
       def upsert_document(
           self, meta: DocumentMeta, chunks: list[KnowledgeChunk]
       ) -> None: ...
       def remove_document(self, rel_path: str) -> bool: ...
       def search(
           self,
           query: str,
           *,
           top_k: int = 5,
           tags: list[str] | None = None,
           path_prefix: str | None = None,
       ) -> list[SearchHit]: ...
       def count_chunks(self) -> int: ...
       def clear(self) -> None: ...
       def close(self) -> None: ...
   ```

3. **`SQLiteFTSRetriever` 健壮性设计**：
   - **线程安全**：使用 `sqlite3.connect(str(db_path), check_same_thread=False)`，内部所有读写通过 `threading.RLock()` 加锁，启用 `PRAGMA foreign_keys = ON`（非 `:memory:` 时启用 `PRAGMA journal_mode = WAL`）；
   - **表结构与自愈**：
     - `schema_meta(key PRIMARY KEY, value)` 记录 `schema_version = "1"`；
     - `documents(rel_path PRIMARY KEY, title, tags_json, summary, headings_json, mtime, content_hash, line_count, chunk_count)`；
     - `chunks(chunk_id PRIMARY KEY, rel_path, title, heading_path, tags_json, start_line, end_line, content, FOREIGN KEY(rel_path) REFERENCES documents(rel_path) ON DELETE CASCADE)`；
     - `chunks_fts USING fts5(chunk_id UNINDEXED, title_tokens, heading_tokens, tags_tokens, content_tokens, tokenize='unicode61')`；
     - 打开已有数据库时若发生 `sqlite3.DatabaseError`（文件损坏）或 `schema_version` 不匹配，自动删除重建空库（因为 Markdown 原文才是真相源，随时可 `sync()` 恢复）。
   - **安全查询与相关性排序**：
     - 对用户 `query` 先经 `tokenize_for_fts` 提取去重 token（注意过滤空串），每个 token 用双引号转义包裹（`'"' + tok.replace('"', '""') + '"'`），**彻底杜绝 FTS5 语法注入或标点报错**（如查询 `C++`、`foo:bar`、`NOT (test)`、`a/b` 均安全返回）；
     - 优先使用 **AND 匹配**（高精度），若结果少于 `top_k` 且多词查询，再用 **OR 匹配**补齐候选（提升自然语言长问句召回率）并按 `chunk_id` 去重；
     - 使用 `bm25(chunks_fts, 0.0, 4.0, 3.0, 2.5, 1.0)` 对标题/层级标题/标签加权，并将负值 `bm25` 转为正分 `score = round(max(0.0, -raw_bm25), 4)` 降序返回；
     - 支持 `path_prefix`（POSIX 前缀过滤）与 `tags`（不区分大小写，要求包含传入的所有目标标签）过滤；
     - 空查询或无有效 token 时直接返回 `[]`。

---

### 3.4 统一门面服务（`assistant/integrations/knowledge/service.py`）

1. **构造与依赖注入**：
   ```python
   class KnowledgeBaseService:
       def __init__(
           self,
           knowledge_dir: str | Path,
           db_path: str | Path,
           *,
           parser: DocumentParser | None = None,
           retriever: KnowledgeRetriever | None = None,
           index_filename: str = "index.md",
       ) -> None: ...
   ```
   - `knowledge_dir` 存纯 Markdown 笔记（默认 `<project_root>/knowledge`）；`db_path` 存派生索引（默认 `<project_root>/.assistant/knowledge.db`）；
   - 内部持有 `threading.RLock()`，确保并发搜索与刷新不会交错写 `index.md`。

2. **路径安全边界**：
   - 所有外部传入的 `rel_path` 统一转 POSIX 路径，禁止绝对路径、禁止 `..` 穿越、禁止软链接逃逸出 `knowledge_dir.resolve()`，并拒绝敏感文件名（`config.yaml`、`.env`、`.env.*`）。

3. **增量同步与全自动 `index.md` 生成（`sync(force: bool = False) -> IndexStats`）**：
   - 若 `knowledge_dir` 不存在：清理索引中残留记录（如有），返回全零统计，不强行在空项目创建目录；
   - 递归扫描 `knowledge_dir` 下所有匹配 `parser.extensions` 的文件：
     - **自动跳过 `index.md` 自身**（防止索引污染检索结果）；
     - 自动跳过隐藏目录（以 `.` 开头的目录，如 `.git`、`.obsidian`、`.trash`）以及解析后逃逸出 `knowledge_dir` 的软链接；
   - **增量判断**（`force=False`）：
     - 先对比 `mtime`（精度容差 `1e-6`）：相同则直接 `skipped_docs += 1`（毫秒级快速跳过，不读盘不切块）；
     - `mtime` 变更时读取文件并计算 `SHA-256`：若 `content_hash` 与库中一致，仅更新 `mtime` 并记跳过；否则重新 `parser.parse(...)` 并 `retriever.upsert_document(...)`；
   - 对比磁盘集合与库中集合，清理已删除文档（`retriever.remove_document`）；
   - **全自动重建 `knowledge/index.md`**：
     - 触发条件：`indexed_docs > 0` 或 `removed_docs > 0` 或 `force=True` 或（存在文档但 `index.md` 缺失）；
     - 生成确定性、Git diff 友好的 Markdown 目录：
       - 顶部注释标明 `<!-- AUTO-GENERATED by KnowledgeBaseService. 手动说明请放在 README.md -->`；
       - 展示文档总数与总切块数；
       - 按顶层子目录分组（根目录文件置顶，其余目录按字母序排列）；
       - 每篇文档展示标题链接 `[Title](rel_path)`、标签徽章、行数、一句话摘要与 H2 大纲；
     - 仅当生成内容与现有 `index.md` 不同时才写盘，保持 Git 工作区整洁。

4. **统一业务方法**：
   - `search(query, *, top_k=5, tags=None, path_prefix=None, auto_sync=True) -> list[SearchHit]`：默认先做一次轻量增量 `sync(force=False)`，再委派 `retriever.search(...)`；
   - `list_documents(*, auto_sync=True) -> list[DocumentMeta]`：按 `rel_path` 排序返回文档清单；
   - `get_document(rel_path, *, start_line=None, end_line=None) -> DocumentView`：校验路径安全，读取原文返回 1-based 行切片（缺失抛 `FileNotFoundError`，越权抛 `ValueError`）；
   - `get_stats(*, auto_sync=True) -> dict[str, Any]`：返回 `total_docs`、`total_chunks`、`knowledge_dir`、`index_exists`；
   - `close() -> None`：关闭底层 retriever 资源。

---

### 3.5 Agent 工具与提示词协同

1. **工具定义（`assistant/integrations/knowledge/tools.py`）**：
   - **`SearchKnowledgeTool`**：
     - `name = "search_knowledge"`，`category = "read"`，`is_concurrency_safe = True`
     - 参数：`query: str`、`top_k: int = 5`（1–20）、`tags: list[str] | None = None`、`path_prefix: str | None = None`
     - 通过 `await asyncio.to_thread(self.service.search, ...)` 执行；
     - 返回格式化结果：每条命中清晰列出序号、标准引用 `[来源: knowledge/<rel_path>:<start_line>-<end_line>]`、标题路径、相关度分数与原文内容，并在末尾附简短提示：“回答引用上述内容时请标注对应 `[来源: ...]`；如需查看更完整上下文，可调用 `read_file` 读取对应文件与行范围。”无命中时返回明确提示。
   - **`ReindexKnowledgeTool`**：
     - `name = "reindex_knowledge"`，`category = "read"`，`is_concurrency_safe = False`
     - 参数：`force: bool = False`
     - 通过 `await asyncio.to_thread(self.service.sync, force=params.force)` 执行，返回增量/全量统计摘要与 `knowledge/index.md` 状态。

2. **提示词协同（`assistant/core/prompts.py` 轻量更新）**：
   - 在 `USING_TOOLS_SECTION` 中补充两层分工与检索指引：
     - 涉及用户个人笔记、课程资料、办事攻略或归档文档时，优先调用 `search_knowledge` 检索个人知识库（`knowledge/`），必要时用 `read_file` 读原文，更新笔记复用 `write_file`/`edit_file`；
     - 个人偏好、对助手的习惯纠正与当前短期焦点用 `save_memory`，不要把长篇资料塞进记忆层。
   - 在 `TONE_STYLE_SECTION` 中补充溯源硬约束：
     - 凡引用 `search_knowledge` 返回的知识库内容作答，必须在对应句末或文末附带 `[来源: knowledge/<rel_path>:<start_line>-<end_line>]`，严禁编造不存在的文件路径或行号。

---

### 3.6 FastAPI 后端与 Notebook 风格轻量 Web UI

1. **`assistant/server/app.py` 扩展**：
   - `create_app` 新增可选依赖注入参数（默认 `None`，向后兼容）：
     - `knowledge_service: KnowledgeBaseService | None = None`
     - `knowledge_dir: str | Path | None = None`（测试隔离用；若未注入且 `user_data_dir` 已传，DB 落到 `Path(user_data_dir) / "knowledge.db"`，避免污染工作区 `.assistant/`）
   - 在 `registry` 中注册 `SearchKnowledgeTool` 与 `ReindexKnowledgeTool`（若尚未注册）；
   - 在 `lifespan` 关闭阶段调用 `knowledge_service.close()` 释放 SQLite 连接；
   - 新增 4 个统一 REST 接口（全部薄封装调用 `knowledge_service`）：
     - `GET /api/knowledge`：返回 `{"documents": [...], "total_docs": int, "total_chunks": int, "index_path": "knowledge/index.md"}`；
     - `GET /api/knowledge/search`：查询参数 `q: str`、`top_k: int = 5`、`tag: str | None = None`、`prefix: str | None = None`，返回 `{"query": q, "hits": [...]}`；
     - `GET /api/knowledge/doc`：查询参数 `path: str`、`start_line: int | None = None`、`end_line: int | None = None`，返回 `DocumentView` JSON（非法路径返 400，不存在返 404）；
     - `POST /api/knowledge/reindex`：可选 JSON `{"force": false}`，返回 `{"stats": asdict(stats)}`。

2. **`assistant/web/index.html` Notebook 风格轻量知识库面板**：
   - 顶栏新增「知识库」按钮，点击打开/收起右侧抽屉（移动端全宽覆盖，桌面端侧栏并排查看，不影响聊天输入）；
   - 面板内置三个清晰轻量视图：
     1. **顶部工具条**：统计信息（`N 篇 · M 块`）、关键词搜索框、「刷新索引」按钮、关闭按钮；
     2. **目录 / 搜索结果列表**：无搜索词时展示笔记列表（标题、路径、标签、摘要、行数）；输入关键词时实时调 `/api/knowledge/search` 展示命中卡片（标题面包屑、片段、`knowledge/path:start-end` 徽章）；空库时展示友好引导说明；
     3. **原文阅读视图**：点击任意笔记或搜索命中后展示带行号原文，自动滚动并柔和浅琥珀色高亮目标 `start_line..end_line` 范围，支持返回列表与查看全文；
   - **聊天回复内联溯源跳转**：
     - `renderInline()` 识别安全格式 `[来源: knowledge/<safe_path>:<start>-<end>]`（严格转义防 XSS），渲染为可点击的浅蓝色来源胶囊；点击后直接打开知识库面板并跳转到对应文件与高亮行。

---

## 4. 单元测试与验收标准

全部测试必须通过 `uv run python -m pytest -v`（零警告、无需真实 API Key）：

1. **`tests/test_knowledge.py`**（核心模块全覆盖）：
   - **切块与行号精度**：含 YAML frontmatter、多级标题、围栏代码块内 `# 注释`（不误切）、CRLF 换行、超长段落重叠切分、坏 YAML 降级容错、空文件处理，逐块核对 `start_line..end_line` 与原文行号严格一致；
   - **中文与混合检索**：`tokenize_for_fts` 与 `SQLiteFTSRetriever` 精准命中 2 字中文词（如 `"选课"`、`"报销"`）、长中文句、英文术语、中英混合；特殊符号（`C++`、`foo:bar`、`NOT (x)`）不抛 FTS5 语法错误；标题命中排序高于正文；支持 `tags` 与 `path_prefix` 过滤；
   - **数据库损坏自愈**：往 `knowledge.db` 写入脏字节后重新初始化 `KnowledgeBaseService` 并 `sync()`，能够自动重建并恢复检索；
   - **增量同步与全自动 `index.md`**：首次索引全部入库并生成 `index.md`；未改文件二次 `sync()` 全部跳过且不重写 `index.md`；修改单篇仅增量重索引该篇；删除单篇自动清理索引与 `index.md`；`index.md` 自身不会被重复检索到；
   - **路径安全边界**：`get_document("../config.yaml")`、`get_document("/etc/passwd")`、`get_document(".env")` 均被 `ValueError` 拦截；
   - **Agent 工具**：`SearchKnowledgeTool` 返回含 `[来源: knowledge/...:start-end]` 的结构化结果并自动感知磁盘新建文件；`ReindexKnowledgeTool` 返回准确统计。
2. **`tests/test_server.py`（补充与适配）**：
   - 在 `build_client` 中隔离 `knowledge_dir=tmp_path / "knowledge"`，更新 `/api/tools` 与 `plan` 模式工具断言（新增只读工具 `search_knowledge`、`reindex_knowledge`）；
   - 新增端到端 API 测试：`GET /api/knowledge`、`GET /api/knowledge/search`、`GET /api/knowledge/doc`（含行切片与路径穿越 400 拦截）、`POST /api/knowledge/reindex`；
   - 新增 Agent 端到端调用 `search_knowledge` 检索知识库并正确回传结果的 WebSocket 测试。

### 人工联调验收
1. 启动 `uv run python -m assistant.server.app`；
2. 在项目根目录 `knowledge/` 下放 1–2 篇中文 Markdown 笔记（如 `knowledge/nju/demo.md`），点击页面顶栏「知识库」→「刷新索引」，确认左侧生成了 `knowledge/index.md` 且面板展示笔记列表；
3. 在聊天框提问笔记里的具体细节，观察助手自动调用 `search_knowledge`，并在回答中附带可点击的 `[来源: knowledge/nju/demo.md:X-Y]` 胶囊；
4. 点击该来源胶囊，确认知识库面板自动弹出并高亮定位到原文对应行！

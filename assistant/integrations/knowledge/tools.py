"""知识库只读 Agent 工具：search_knowledge 与 reindex_knowledge。"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import cast

from pydantic import BaseModel, Field

from assistant.core.tools.base import Tool, ToolResult
from assistant.integrations.knowledge.service import KnowledgeBaseService


_TILDE_RUN_RE = re.compile(r"~+")


def _wrap_markdown_fence(content: str) -> str:
    """使用足够长的波浪线围栏包裹原文，避免与正文中的三反引号代码块冲突。"""
    max_tildes = max(
        (len(match.group(0)) for match in _TILDE_RUN_RE.finditer(content)),
        default=0,
    )
    fence = "~" * max(4, max_tildes + 1)
    return f"{fence}markdown\n{content}\n{fence}"


class SearchKnowledgeParams(BaseModel):
    query: str = Field(min_length=1, description="检索关键词或自然语言问题")
    top_k: int = Field(default=5, ge=1, le=20, description="最多返回的命中块数量")
    tags: list[str] | None = Field(
        default=None,
        description="可选标签过滤（需同时匹配所有指定标签）",
    )
    path_prefix: str | None = Field(
        default=None,
        description="可选相对路径前缀过滤（如 'nju/'）",
    )


class SearchKnowledgeTool(Tool):
    name = "search_knowledge"
    description = (
        "Search the user's personal Markdown knowledge base (knowledge/) with "
        "incremental auto-sync and return matched sections with exact citations "
        "(knowledge/<rel_path>:<start_line>-<end_line>). Read-only."
    )
    params_model = SearchKnowledgeParams
    category = "read"
    is_concurrency_safe = True

    def __init__(
        self,
        service: KnowledgeBaseService,
        work_dir: Path | str | None = None,
    ) -> None:
        super().__init__(work_dir=work_dir)
        self.service = service

    async def execute(self, params: BaseModel) -> ToolResult:
        params = cast(SearchKnowledgeParams, params)
        hits = await asyncio.to_thread(
            self.service.search,
            params.query,
            top_k=params.top_k,
            tags=params.tags,
            path_prefix=params.path_prefix,
            auto_sync=True,
        )
        if not hits:
            return ToolResult(
                output=(
                    f"未在个人知识库中找到与 '{params.query}' 匹配的内容。"
                    "可尝试更换更简短的关键词，或确认笔记已放入 knowledge/ 目录。"
                )
            )

        blocks: list[str] = [
            f"在个人知识库中找到 {len(hits)} 条相关片段（查询：{params.query}）："
        ]
        for idx, hit in enumerate(hits, start=1):
            heading = (
                f" | 章节：{hit.chunk.heading_path}"
                if hit.chunk.heading_path
                else ""
            )
            tags_text = (
                f" | 标签：{', '.join(hit.chunk.tags)}" if hit.chunk.tags else ""
            )
            blocks.append(
                f"### {idx}. {hit.chunk.title}{heading}{tags_text}\n"
                f"引用：[来源: {hit.citation}]（相关度：{hit.score:.2f}）\n"
                f"{_wrap_markdown_fence(hit.chunk.content)}"
            )

        blocks.append(
            "提示：回答中若使用上述资料，请标注对应 `[来源: knowledge/<rel_path>:<start_line>-<end_line>]`；"
            "如需查看更多上下文，可用 `read_file` 读取对应文件与行范围。"
        )
        return ToolResult(output="\n\n".join(blocks))


class ReindexKnowledgeParams(BaseModel):
    force: bool = Field(
        default=False,
        description="是否强制清空并全量重建索引与 knowledge/index.md",
    )


class ReindexKnowledgeTool(Tool):
    name = "reindex_knowledge"
    description = (
        "Synchronize the personal Markdown knowledge base (knowledge/) index "
        "and regenerate knowledge/index.md. Set force=true for a full rebuild."
    )
    params_model = ReindexKnowledgeParams
    category = "read"
    is_concurrency_safe = False

    def __init__(
        self,
        service: KnowledgeBaseService,
        work_dir: Path | str | None = None,
    ) -> None:
        super().__init__(work_dir=work_dir)
        self.service = service

    async def execute(self, params: BaseModel) -> ToolResult:
        params = cast(ReindexKnowledgeParams, params)
        stats = await asyncio.to_thread(self.service.sync, force=params.force)
        mode_label = "全量重建" if params.force else "增量同步"
        index_note = "已更新" if stats.index_md_updated else "无变化"
        return ToolResult(
            output=(
                f"知识库{mode_label}完成："
                f"共 {stats.total_docs} 篇文档、{stats.total_chunks} 个切块"
                f"（新增/更新 {stats.indexed_docs}，跳过 {stats.skipped_docs}，"
                f"清理 {stats.removed_docs}；knowledge/index.md {index_note}）。"
            )
        )

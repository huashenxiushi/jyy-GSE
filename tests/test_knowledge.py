"""个人 Markdown 知识库：切块、中文 FTS5 检索、增量同步、自愈与工具测试。"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from assistant.integrations.knowledge import (
    KnowledgeBaseService,
    MarkdownChunker,
    ReindexKnowledgeParams,
    ReindexKnowledgeTool,
    SearchKnowledgeParams,
    SearchKnowledgeTool,
    SQLiteFTSRetriever,
    extract_query_tokens,
    tokenize_for_fts,
)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_chunker_tracks_exact_line_numbers_with_frontmatter_and_code_blocks():
    raw = (
        "---\n"
        "title: 南大选课指南\n"
        "tags: [nju, 选课]\n"
        "summary: 研究生选课与退课流程\n"
        "---\n"
        "\n"
        "# 选课总览\n"
        "第一周开放正选。\n"
        "\n"
        "## 退课流程\n"
        "```python\n"
        "# 这不是 Markdown 标题，只是代码注释\n"
        "print('hello')\n"
        "```\n"
        "退课需在第三周前提交。\n"
    )
    chunker = MarkdownChunker(max_chunk_chars=1200, overlap_lines=2)
    meta, chunks = chunker.parse("nju/course.md", raw, mtime=100.0)

    assert meta.title == "南大选课指南"
    assert meta.tags == ("nju", "选课")
    assert meta.summary == "研究生选课与退课流程"
    assert meta.headings == ("选课总览", "退课流程")
    assert meta.line_count == 15
    assert len(chunks) == 2

    lines = raw.splitlines()
    first, second = chunks
    assert first.heading_path == "选课总览"
    assert (first.start_line, first.end_line) == (7, 8)
    assert first.content == "\n".join(lines[6:8])

    assert second.heading_path == "选课总览 > 退课流程"
    assert (second.start_line, second.end_line) == (10, 15)
    assert "# 这不是 Markdown 标题，只是代码注释" in second.content
    assert second.content == "\n".join(lines[9:15])


def test_chunker_handles_crlf_broken_yaml_and_empty_doc():
    crlf_raw = (
        "---\r\n"
        "title: [broken yaml\r\n"
        "---\r\n"
        "# 容错标题\r\n"
        "正文内容\r\n"
    )
    chunker = MarkdownChunker()
    meta, chunks = chunker.parse("broken.md", crlf_raw, mtime=1.0)
    assert meta.title == "容错标题"
    assert len(chunks) >= 1
    assert any("正文内容" in chunk.content for chunk in chunks)

    empty_meta, empty_chunks = chunker.parse("empty.md", "", mtime=1.0)
    assert empty_meta.title == "empty"
    assert empty_meta.line_count == 0
    assert empty_meta.chunk_count == 0
    assert empty_chunks == []


def test_chunker_splits_long_section_with_overlap_and_monotonic_lines():
    paragraphs = [f"第 {i} 段内容：" + ("知识" * 40) for i in range(1, 9)]
    raw = "# 长文档\n\n" + "\n\n".join(paragraphs) + "\n"
    chunker = MarkdownChunker(max_chunk_chars=240, overlap_lines=1)

    meta, chunks = chunker.parse("long.md", raw, mtime=1.0)

    assert len(chunks) >= 3
    assert meta.chunk_count == len(chunks)
    lines = raw.splitlines()
    for index, chunk in enumerate(chunks):
        assert 1 <= chunk.start_line <= chunk.end_line <= meta.line_count
        assert chunk.content == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
        if index > 0:
            assert chunk.start_line > chunks[index - 1].start_line


def test_chinese_and_mixed_tokenization_and_fts_search():
    indexed = tokenize_for_fts("南大选课指南 PyTorch_CUDA")
    assert "选课" in indexed.split()
    assert "指南" in indexed.split()
    assert "pytorch_cuda" in indexed.split()
    assert "cuda" in indexed.split()

    assert extract_query_tokens("选课") == ["选课"]
    assert extract_query_tokens("PyTorch 显存") == ["pytorch", "显存"]

    chunker = MarkdownChunker()
    retriever = SQLiteFTSRetriever(":memory:")
    try:
        m1, c1 = chunker.parse(
            "nju/reimburse.md",
            "---\ntitle: 财务报销攻略\ntags: [nju, 财务]\n---\n\n# 差旅报销\n发票需在 30 天内提交。\n",
            mtime=1.0,
        )
        m2, c2 = chunker.parse(
            "tech/pytorch.md",
            "---\ntitle: PyTorch 显存排查\ntags: [tech, gpu]\n---\n\n# OOM 处理\n遇到 CUDA OOM 可减小 batch_size。\n",
            mtime=1.0,
        )
        m3, c3 = chunker.parse(
            "notes/misc.md",
            "# 随笔\n今天选择了一门全新的历史课程。\n",
            mtime=1.0,
        )
        for meta, chunks in ((m1, c1), (m2, c2), (m3, c3)):
            retriever.upsert_document(meta, chunks)

        # 2 字中文词精准命中
        hits = retriever.search("报销")
        assert len(hits) == 1
        assert hits[0].chunk.rel_path == "nju/reimburse.md"
        assert hits[0].citation.startswith("knowledge/nju/reimburse.md:")
        assert hits[0].score > 0

        # “选课” 不应误匹配 “选择...课程”
        assert retriever.search("选课") == []

        # 中英混合查询
        mixed_hits = retriever.search("PyTorch OOM 显存")
        assert mixed_hits
        assert mixed_hits[0].chunk.rel_path == "tech/pytorch.md"

        # 特殊符号查询绝不抛 FTS5 语法错误
        assert retriever.search('C++ "foo:bar" NOT (x) / ***') == []

        # 标签与路径前缀过滤
        assert len(retriever.search("报销", tags=["财务"])) == 1
        assert retriever.search("报销", tags=["不存在标签"]) == []
        assert len(retriever.search("报销", path_prefix="nju/")) == 1
        assert retriever.search("报销", path_prefix="tech/") == []
    finally:
        retriever.close()


def test_sqlite_retriever_self_heals_corrupted_db(tmp_path):
    kb_dir = tmp_path / "knowledge"
    db_path = tmp_path / "knowledge.db"
    _write(kb_dir / "guide.md", "# 自愈测试\n数据库损坏后可自动重建索引。\n")
    db_path.write_bytes(b"NOT A VALID SQLITE FILE !!!")

    service = KnowledgeBaseService(kb_dir, db_path)
    try:
        stats = service.sync()
        assert stats.total_docs == 1
        assert stats.indexed_docs == 1

        hits = service.search("重建索引", auto_sync=False)
        assert len(hits) == 1
        assert hits[0].chunk.rel_path == "guide.md"
    finally:
        service.close()


def test_service_incremental_sync_index_md_and_deletion(tmp_path):
    kb_dir = tmp_path / "knowledge"
    db_path = tmp_path / "knowledge.db"
    _write(
        kb_dir / "nju" / "ra.md",
        "---\ntitle: 助研津贴指南\ntags: [nju, 助研]\n---\n\n# 申请流程\n找导师签字后交学院。\n",
    )
    _write(kb_dir / "README.md", "# 说明\n这是个人知识库根目录说明。\n")
    _write(kb_dir / ".obsidian" / "ignored.md", "# 隐藏目录\n不应被索引。\n")

    service = KnowledgeBaseService(kb_dir, db_path)
    try:
        first = service.sync()
        assert first.total_docs == 2
        assert first.indexed_docs == 2
        assert first.skipped_docs == 0
        assert first.index_md_updated is True

        index_file = kb_dir / "index.md"
        assert index_file.is_file()
        index_text = index_file.read_text(encoding="utf-8")
        assert "AUTO-GENERATED" in index_text
        assert "[助研津贴指南](nju/ra.md)" in index_text
        assert "ignored.md" not in index_text

        # index.md 自身不会被索引进 FTS5
        assert service.search("AUTO-GENERATED", auto_sync=False) == []

        # 未变更二次同步全部跳过，不重写 index.md
        second = service.sync()
        assert second.indexed_docs == 0
        assert second.skipped_docs == 2
        assert second.index_md_updated is False

        # 修改单篇后仅增量更新该篇
        ra_path = kb_dir / "nju" / "ra.md"
        _write(
            ra_path,
            "---\ntitle: 助研津贴指南\ntags: [nju, 助研]\n---\n\n# 申请流程\n找导师签字并加盖院章。\n",
        )
        os.utime(ra_path, (ra_path.stat().st_atime, ra_path.stat().st_mtime + 5))
        third = service.sync()
        assert third.indexed_docs == 1
        assert third.skipped_docs == 1
        assert service.search("加盖院章", auto_sync=False)

        # 删除文档后自动清理索引与 index.md
        ra_path.unlink()
        fourth = service.sync()
        assert fourth.removed_docs == 1
        assert fourth.total_docs == 1
        assert service.search("加盖院章", auto_sync=False) == []
        assert "nju/ra.md" not in index_file.read_text(encoding="utf-8")
    finally:
        service.close()


def test_service_get_document_slices_and_blocks_traversal(tmp_path):
    kb_dir = tmp_path / "knowledge"
    db_path = tmp_path / "knowledge.db"
    _write(kb_dir / "note.md", "第一行\n第二行\n第三行\n第四行\n")
    _write(tmp_path / "config.yaml", "secret: 123\n")
    _write(kb_dir / ".env", "API_KEY=secret\n")

    service = KnowledgeBaseService(kb_dir, db_path)
    try:
        view = service.get_document("note.md", start_line=2, end_line=3)
        assert (view.start_line, view.end_line, view.total_lines) == (2, 3, 4)
        assert view.lines == ((2, "第二行"), (3, "第三行"))

        # 允许带 knowledge/ 前缀
        prefixed = service.get_document("knowledge/note.md", start_line=1, end_line=1)
        assert prefixed.lines == ((1, "第一行"),)

        for bad_path in ("../config.yaml", "/etc/passwd", ".env", ""):
            with pytest.raises(ValueError):
                service.get_document(bad_path)

        with pytest.raises(FileNotFoundError):
            service.get_document("missing.md")
    finally:
        service.close()


async def test_knowledge_tools_auto_sync_and_format_citations(tmp_path):
    kb_dir = tmp_path / "knowledge"
    db_path = tmp_path / "knowledge.db"
    service = KnowledgeBaseService(kb_dir, db_path)
    try:
        search_tool = SearchKnowledgeTool(service, work_dir=tmp_path)
        reindex_tool = ReindexKnowledgeTool(service, work_dir=tmp_path)

        empty_res = await search_tool.execute(SearchKnowledgeParams(query="报销"))
        assert empty_res.is_error is False
        assert "未在个人知识库中找到" in empty_res.output

        # 新建 Markdown 文件后不手动 reindex，search_knowledge 应自动增量感知
        _write(
            kb_dir / "nju" / "dorm.md",
            "# 宿舍报修\n\n登录 ehall 后勤服务提交水电报修。\n",
        )
        res = await search_tool.execute(SearchKnowledgeParams(query="水电报修"))
        assert res.is_error is False
        assert "[来源: knowledge/nju/dorm.md:1-3]" in res.output
        assert "宿舍报修" in res.output

        reindex_res = await reindex_tool.execute(ReindexKnowledgeParams(force=True))
        assert reindex_res.is_error is False
        assert "全量重建完成" in reindex_res.output
        assert "共 1 篇文档" in reindex_res.output
    finally:
        service.close()


def test_title_match_ranks_above_body_match():
    chunker = MarkdownChunker()
    retriever = SQLiteFTSRetriever(":memory:")
    try:
        for idx in range(3):
            bg_meta, bg_chunks = chunker.parse(
                f"notes/bg_{idx}.md",
                f"# 无关笔记 {idx}\n\n记录一些完全不相关的日常流水账。\n",
                mtime=1.0,
            )
            retriever.upsert_document(bg_meta, bg_chunks)

        m_body, c_body = chunker.parse(
            "notes/body.md",
            "# 日常随笔\n\n这里提到了助学金审批，还有其他很多无关记录。\n",
            mtime=1.0,
        )
        m_title, c_title = chunker.parse(
            "notes/title.md",
            "---\ntitle: 助学金审批指南\n---\n\n# 说明\n按流程办理。\n",
            mtime=1.0,
        )
        retriever.upsert_document(m_body, c_body)
        retriever.upsert_document(m_title, c_title)

        hits = retriever.search("助学金审批")
        assert len(hits) == 2
        assert hits[0].chunk.rel_path == "notes/title.md"
        assert hits[0].score > hits[1].score > 0
    finally:
        retriever.close()


def test_tag_filter_sql_pushdown_not_crowded_out():
    chunker = MarkdownChunker()
    retriever = SQLiteFTSRetriever(":memory:")
    try:
        # 写入 25 篇高相关度但标签为 noise 的文档
        for idx in range(25):
            meta, chunks = chunker.parse(
                f"noise/doc_{idx:02d}.md",
                f"---\ntitle: 奖学金评审 {idx}\ntags: [noise]\n---\n\n# 奖学金评审\n奖学金评审材料清单与奖学金评审标准。\n",
                mtime=1.0,
            )
            retriever.upsert_document(meta, chunks)

        # 写入 1 篇目标标签 target 的文档
        target_meta, target_chunks = chunker.parse(
            "nju/scholarship.md",
            "---\ntitle: 个人备忘\ntags: [Target, NJU]\n---\n\n# 备注\n记得准备奖学金评审表。\n",
            mtime=1.0,
        )
        retriever.upsert_document(target_meta, target_chunks)

        hits = retriever.search("奖学金评审", top_k=5, tags=["target"])
        assert len(hits) == 1
        assert hits[0].chunk.rel_path == "nju/scholarship.md"
    finally:
        retriever.close()


def test_mtime_change_without_content_change_updates_db_mtime(tmp_path, monkeypatch):
    kb_dir = tmp_path / "knowledge"
    db_path = tmp_path / "knowledge.db"
    note = kb_dir / "stable.md"
    _write(note, "# 稳定文档\n内容完全不变。\n")

    service = KnowledgeBaseService(kb_dir, db_path)
    try:
        first = service.sync()
        assert first.indexed_docs == 1

        new_mtime = note.stat().st_mtime + 10.0
        os.utime(note, (note.stat().st_atime, new_mtime))

        second = service.sync()
        assert second.indexed_docs == 0
        assert second.skipped_docs == 1

        stored = service.retriever.get_document_meta("stable.md")
        assert stored is not None
        assert abs(stored.mtime - new_mtime) <= 1e-6

        # 第三次 sync 应直接走 mtime 快速跳过，不再读取磁盘文件
        def _fail_read_text(self, *args, **kwargs):
            raise AssertionError("mtime 已回写，不应再次读盘计算 SHA-256")

        monkeypatch.setattr(Path, "read_text", _fail_read_text)
        third = service.sync()
        assert third.indexed_docs == 0
        assert third.skipped_docs == 1
    finally:
        service.close()


def test_chunker_inline_backticks_and_indented_hash_do_not_break_headings():
    raw = (
        "# 第一节\n"
        "行内代码 ```print(1)``` 不应打开围栏。\n"
        "\n"
        "    # 这是 4 空格缩进的代码注释，不是标题\n"
        "    x = 1\n"
        "\n"
        "## 第二节\n"
        "```python\n"
        "```not-a-closing-fence\n"
        "# 仍在围栏内\n"
        "```\n"
        "### 第三节\n"
        "结尾正文。\n"
    )
    chunker = MarkdownChunker()
    meta, chunks = chunker.parse("edge.md", raw, mtime=1.0)

    assert meta.headings == ("第一节", "第二节")
    assert [chunk.heading_path for chunk in chunks] == [
        "第一节",
        "第一节 > 第二节",
        "第一节 > 第二节 > 第三节",
    ]
    assert "# 这是 4 空格缩进的代码注释，不是标题" in chunks[0].content
    assert "# 仍在围栏内" in chunks[1].content


def test_sqlite_retriever_rebuilds_on_schema_version_mismatch(tmp_path):
    db_path = tmp_path / "knowledge.db"
    conn = sqlite3.connect(str(db_path))
    with conn:
        conn.execute("CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("INSERT INTO schema_meta (key, value) VALUES ('schema_version', '999')")
        conn.execute("CREATE TABLE documents (rel_path TEXT PRIMARY KEY)")
    conn.close()

    retriever = SQLiteFTSRetriever(db_path)
    try:
        assert retriever.list_documents() == []
        assert retriever.count_chunks() == 0
    finally:
        retriever.close()


def test_sync_missing_knowledge_dir_does_not_create_it(tmp_path):
    missing_dir = tmp_path / "nonexistent-kb"
    service = KnowledgeBaseService(missing_dir, tmp_path / "knowledge.db")
    try:
        stats = service.sync()
        assert stats.total_docs == 0
        assert stats.total_chunks == 0
        assert stats.index_md_updated is False
        assert not missing_dir.exists()
    finally:
        service.close()


def test_get_document_rejects_non_markdown_and_refreshes_stale_meta(tmp_path):
    kb_dir = tmp_path / "knowledge"
    db_path = tmp_path / "knowledge.db"
    _write(kb_dir / "secret.txt", "plain text")
    md_path = kb_dir / "doc.md"
    _write(md_path, "# 旧标题\n第一行\n")

    service = KnowledgeBaseService(kb_dir, db_path)
    try:
        service.sync()
        with pytest.raises(ValueError, match="不支持"):
            service.get_document("secret.txt")

        # 磁盘文件更新后不手动 sync，get_document 应刷新 meta 保持行号一致
        _write(md_path, "# 新标题\n第一行\n第二行\n第三行\n")
        os.utime(md_path, (md_path.stat().st_atime, md_path.stat().st_mtime + 5.0))

        view = service.get_document("doc.md")
        assert view.total_lines == 4
        assert view.meta.line_count == 4
        assert view.meta.title == "新标题"
    finally:
        service.close()


async def test_search_tool_uses_tilde_fence_for_backtick_content(tmp_path):
    kb_dir = tmp_path / "knowledge"
    _write(
        kb_dir / "code.md",
        "# 示例\n```python\nprint('ok')\n```\n",
    )
    service = KnowledgeBaseService(kb_dir, tmp_path / "knowledge.db")
    try:
        tool = SearchKnowledgeTool(service, work_dir=tmp_path)
        result = await tool.execute(SearchKnowledgeParams(query="print"))
        assert result.is_error is False
        assert "~~~~markdown" in result.output
        assert "```python" in result.output
    finally:
        service.close()

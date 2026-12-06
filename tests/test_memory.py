"""分级指令、自动记忆与后台提取测试。"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path

from assistant.core.client import LLMClient
from assistant.core.config import ProviderConfig
from assistant.core.conversation import Message
from assistant.core.events import StreamEnd, StreamEvent, TextDelta
from assistant.core.memory.instructions import load_instructions, process_includes
from assistant.core.memory.store import (
    MemoryExtractor,
    MemoryStore,
    truncate_entrypoint_content,
)
from assistant.core.tools.save_memory import SaveMemoryParams, SaveMemoryTool


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_process_includes_expands_relative_and_nested(tmp_path):
    _write(tmp_path / "sub" / "child.md", "CHILD_CONTENT\n@include ../root.md")
    _write(tmp_path / "root.md", "ROOT_CONTENT")
    _write(tmp_path / "main.md", "MAIN\n@include ./sub/child.md\nEND")

    expanded = process_includes(
        (tmp_path / "main.md").read_text(encoding="utf-8"),
        tmp_path,
        [tmp_path],
        visited={(tmp_path / "main.md").resolve()},
    )

    assert "MAIN" in expanded
    assert "CHILD_CONTENT" in expanded
    assert "ROOT_CONTENT" in expanded
    assert "@include" not in expanded


def test_process_includes_skips_fenced_code_blocks(tmp_path):
    _write(tmp_path / "inside.md", "INSIDE_CONTENT")
    _write(tmp_path / "outside.md", "OUTSIDE_CONTENT")

    content = "```\n@./inside.md\n```\n@./outside.md"
    expanded = process_includes(
        content,
        tmp_path,
        [tmp_path],
        visited=set(),
    )

    assert "INSIDE_CONTENT" not in expanded
    assert "OUTSIDE_CONTENT" in expanded


def test_process_includes_detects_cycle(tmp_path):
    _write(tmp_path / "a.md", "A\n@./b.md")
    _write(tmp_path / "b.md", "B\n@./a.md")

    expanded = process_includes(
        (tmp_path / "a.md").read_text(encoding="utf-8"),
        tmp_path,
        [tmp_path],
        visited={(tmp_path / "a.md").resolve()},
    )

    assert "cycle detected" in expanded


def test_process_includes_limits_depth(tmp_path):
    names = ["main", "a", "b", "c", "d", "e", "f"]
    for index, name in enumerate(names):
        next_name = names[index + 1] if index + 1 < len(names) else "g"
        _write(tmp_path / f"{name}.md", f"{name.upper()}_CONTENT\n@./{next_name}.md")
    _write(tmp_path / "g.md", "G_CONTENT")

    expanded = process_includes(
        (tmp_path / "main.md").read_text(encoding="utf-8"),
        tmp_path,
        [tmp_path],
        visited={(tmp_path / "main.md").resolve()},
    )

    assert "G_CONTENT" not in expanded
    assert "@./g.md" in expanded


def test_process_includes_blocks_escape_and_sensitive_files(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    _write(tmp_path / "outside.md", "OUTSIDE_SECRET")
    _write(root / ".env", "ENV_SECRET")
    _write(root / "config.yaml", "CONFIG_SECRET")

    expanded = process_includes(
        "@../outside.md\n@./.env\n@./config.yaml",
        root,
        [root],
        visited=set(),
    )

    assert expanded.count("blocked") == 3
    assert "OUTSIDE_SECRET" not in expanded
    assert "ENV_SECRET" not in expanded
    assert "CONFIG_SECRET" not in expanded


def test_process_includes_allows_diamond_and_blocks_absolute_paths(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    _write(root / "shared.md", "SHARED_CONTENT")
    _write(root / "a.md", "@./shared.md")
    _write(root / "b.md", "@./shared.md")
    _write(root / "main.md", "@./a.md\n@./b.md")

    expanded = process_includes(
        (root / "main.md").read_text(encoding="utf-8"),
        root,
        [root],
        visited={(root / "main.md").resolve()},
    )

    assert expanded.count("SHARED_CONTENT") == 2
    assert "cycle detected" not in expanded

    blocked = process_includes(
        "@/etc/passwd\n@~/secret.txt",
        root,
        [root],
        visited=set(),
    )
    assert blocked.count("blocked") == 2


def test_load_instructions_orders_project_before_user(tmp_path):
    project = tmp_path / "project"
    user = tmp_path / "user"
    _write(project / "AGENTS.md", "PROJECT_MARK")
    _write(project / ".assistant" / "INSTRUCTIONS.md", "CONFIG_MARK")
    _write(user / "AGENTS.md", "USER_MARK")

    result = load_instructions(project, user_dir=user)

    assert result.index("PROJECT_MARK") < result.index("CONFIG_MARK")
    assert result.index("CONFIG_MARK") < result.index("USER_MARK")


def test_memory_store_routes_scopes_and_updates_index(tmp_path):
    store = MemoryStore(
        tmp_path,
        user_memory_dir=tmp_path / "user-memory",
        project_memory_dir=tmp_path / "project-memory",
    )

    user_entry = store.save(
        name="prefer concise",
        memory_type="user",
        description="简短回复",
        content="保持简洁。",
    )
    feedback_entry = store.save(
        name="correct punctuation",
        memory_type="feedback",
        description="不要用感叹号",
        content="邮件开头不要用感叹号。",
    )
    project_entry = store.save(
        name="project layout",
        memory_type="project",
        description="项目结构",
        content="core 与 server 分层。",
    )
    reference_entry = store.save(
        name="reference link",
        memory_type="reference",
        description="参考资料",
        content="https://example.com",
    )

    assert user_entry.path.parent == tmp_path / "user-memory"
    assert feedback_entry.path.parent == tmp_path / "user-memory"
    assert project_entry.path.parent == tmp_path / "project-memory"
    assert reference_entry.path.parent == tmp_path / "project-memory"

    user_index = (tmp_path / "user-memory" / "MEMORY.md").read_text(
        encoding="utf-8"
    )
    assert user_index.count("- [prefer concise]") == 1
    assert user_index.count("- [correct punctuation]") == 1

    store.save(
        name="prefer concise",
        memory_type="user",
        description="更新后的描述",
        content="更新。",
    )
    updated_index = (tmp_path / "user-memory" / "MEMORY.md").read_text(
        encoding="utf-8"
    )
    assert updated_index.count("- [prefer concise]") == 1
    assert "更新后的描述" in updated_index

    assert {entry.name for entry in store.list_entries()} == {
        "prefer concise",
        "correct punctuation",
        "project layout",
        "reference link",
    }
    assert "用户级记忆" in store.build_memory_prompt()
    assert store.delete("prefer_concise", scope="user") is True
    assert "prefer_concise" not in (
        tmp_path / "user-memory" / "MEMORY.md"
    ).read_text(encoding="utf-8")


def test_memory_store_keeps_distinct_chinese_names(tmp_path):
    store = MemoryStore(
        tmp_path,
        user_memory_dir=tmp_path / "um",
        project_memory_dir=tmp_path / "pm",
    )

    first = store.save(
        name="邮件偏好",
        memory_type="user",
        description="邮件风格",
        content="简洁专业。",
    )
    second = store.save(
        name="回复风格",
        memory_type="user",
        description="聊天风格",
        content="直接回答。",
    )

    assert first.path != second.path
    assert (tmp_path / "um" / "邮件偏好.md").is_file()
    assert (tmp_path / "um" / "回复风格.md").is_file()
    index = (tmp_path / "um" / "MEMORY.md").read_text(encoding="utf-8")
    assert "邮件偏好" in index
    assert "回复风格" in index
    assert len([line for line in index.splitlines() if line.startswith("- [")]) == 2


def test_memory_store_parses_crlf_file(tmp_path):
    user_dir = tmp_path / "um"
    user_dir.mkdir()
    content = (
        "---\n"
        "name: crlf-memory\n"
        "description: 来自 Windows\n"
        "type: user\n"
        "---\n\n"
        "正文\n"
    )
    (user_dir / "crlf.md").write_bytes(
        content.replace("\n", "\r\n").encode("utf-8")
    )
    store = MemoryStore(
        tmp_path,
        user_memory_dir=user_dir,
        project_memory_dir=tmp_path / "pm",
    )

    entries = store.list_entries()

    assert len(entries) == 1
    assert entries[0].name == "crlf-memory"
    assert entries[0].content.strip() == "正文"


def test_truncate_entrypoint_content_limits_lines_and_bytes():
    many_lines = "\n".join(f"line-{index:03d}" for index in range(300))
    line_limited = truncate_entrypoint_content(many_lines)
    assert "line-199" in line_limited
    assert "line-200" not in line_limited
    assert "记忆索引已截断" in line_limited

    chinese = "中" * 20_000
    byte_limited = truncate_entrypoint_content(chinese)
    assert "记忆索引已截断" in byte_limited
    assert "\ufffd" not in byte_limited
    assert len(byte_limited.encode("utf-8")) <= 25_000 + 200


async def test_save_memory_tool_writes_entry(tmp_path):
    store = MemoryStore(
        tmp_path,
        user_memory_dir=tmp_path / "um",
        project_memory_dir=tmp_path / "pm",
    )
    tool = SaveMemoryTool(store, work_dir=tmp_path)

    result = await tool.execute(
        SaveMemoryParams(
            name="user preference",
            memory_type="user",
            description="偏好",
            content="喜欢简洁。",
        )
    )

    assert result.is_error is False
    assert (tmp_path / "um" / "user_preference.md").is_file()
    assert (tmp_path / "um" / "MEMORY.md").is_file()


class FakeExtractionClient(LLMClient):
    def __init__(self, text: str, provider: ProviderConfig) -> None:
        super().__init__(provider)
        self.text = text
        self.calls: list[list[dict]] = []

    async def stream_chat(
        self,
        messages: list[dict],
        system_prompt: str = "",
        tools: list[dict] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        self.calls.append(messages)
        yield TextDelta(text=self.text)
        yield StreamEnd()


def make_provider() -> ProviderConfig:
    return ProviderConfig(
        name="fake",
        protocol="openai",
        model="fake-model",
        base_url="https://example.com",
        api_key="fake-key",
        thinking=False,
    )


async def test_memory_extractor_parses_json_and_saves(tmp_path):
    store = MemoryStore(
        tmp_path,
        user_memory_dir=tmp_path / "um",
        project_memory_dir=tmp_path / "pm",
    )
    extractor = MemoryExtractor(store)
    client = FakeExtractionClient(
        '```json\n[{"name":"pref","type":"user",'
        '"description":"偏好","content":"简洁"}]\n```',
        make_provider(),
    )

    entries = await extractor.extract_from_messages(
        client,
        [Message(role="user", content="以后请简洁一点")],
        "openai",
    )

    assert len(entries) == 1
    assert entries[0].name == "pref"
    assert (tmp_path / "um" / "pref.md").is_file()


async def test_memory_extractor_tolerates_invalid_output(tmp_path):
    store = MemoryStore(
        tmp_path,
        user_memory_dir=tmp_path / "um",
        project_memory_dir=tmp_path / "pm",
    )
    extractor = MemoryExtractor(store)
    client = FakeExtractionClient("这不是 JSON", make_provider())

    entries = await extractor.extract_from_messages(
        client,
        [Message(role="user", content="随便聊聊")],
        "openai",
    )

    assert entries == []


async def test_memory_extractor_never_raises_on_client_error(tmp_path):
    store = MemoryStore(
        tmp_path,
        user_memory_dir=tmp_path / "um",
        project_memory_dir=tmp_path / "pm",
    )
    extractor = MemoryExtractor(store)

    class BrokenClient(LLMClient):
        async def stream_chat(
            self,
            messages: list[dict],
            system_prompt: str = "",
            tools: list[dict] | None = None,
        ) -> AsyncGenerator[StreamEvent, None]:
            raise RuntimeError("boom")
            yield StreamEnd()  # pragma: no cover

    entries = await extractor.extract_from_messages(
        BrokenClient(make_provider()),
        [Message(role="user", content="出错了")],
        "openai",
    )

    assert entries == []

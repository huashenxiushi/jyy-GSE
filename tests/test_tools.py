"""内置工具与 ToolRegistry 测试。"""

from __future__ import annotations

import asyncio
import sys
import time

import pytest
from pydantic import BaseModel

from assistant.core.tools.base import MAX_OUTPUT_CHARS, Tool, ToolResult
from assistant.core.tools.registry import ToolRegistry, create_default_registry
from assistant.core.tools.tool_search import (
    ToolSearchParams,
    ToolSearchTool,
)


class _EmptyParams(BaseModel):
    pass


class _DeferredTool(Tool):
    name = "deferred_tool"
    description = "仅用于测试延迟加载跳过逻辑"
    params_model = _EmptyParams
    should_defer = True

    async def execute(self, params: BaseModel) -> ToolResult:
        return ToolResult(output="deferred")


class _SlowTool(Tool):
    name = "slow_tool"
    description = "仅用于测试超时"
    params_model = _EmptyParams

    async def execute(self, params: BaseModel) -> ToolResult:
        await asyncio.sleep(1)
        return ToolResult(output="done")


class _BoomTool(Tool):
    name = "boom_tool"
    description = "仅用于测试异常兜底"
    params_model = _EmptyParams

    async def execute(self, params: BaseModel) -> ToolResult:
        raise RuntimeError("boom")


@pytest.fixture
def registry(tmp_path):
    return create_default_registry(tmp_path)


def test_default_registry_contains_six_tools(registry):
    names = {tool.name for tool in registry.list_tools()}
    assert names == {"read_file", "write_file", "edit_file", "run_shell", "glob", "grep"}

    read_tool = registry.get("read_file")
    assert read_tool is not None
    assert read_tool.is_read_only is True
    assert read_tool.is_concurrency_safe is True

    write_tool = registry.get("write_file")
    assert write_tool is not None
    assert write_tool.is_read_only is False
    assert write_tool.is_concurrency_safe is False

    shell_tool = registry.get("run_shell")
    assert shell_tool is not None
    assert shell_tool.category == "command"


async def test_read_file_line_numbers_slicing_and_empty(registry, tmp_path):
    (tmp_path / "sample.txt").write_text("line1\nline2\nline3\nline4\nline5\n", encoding="utf-8")

    result = await registry.execute_tool(
        "read_file", {"file_path": "sample.txt", "start_line": 2, "limit": 2}
    )
    assert result.is_error is False
    assert "2\tline2" in result.output
    assert "3\tline3" in result.output
    assert "1\tline1" not in result.output
    assert "[showing lines 2-3 of 5]" in result.output

    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    empty_result = await registry.execute_tool("read_file", {"file_path": "empty.txt"})
    assert empty_result.output == "(empty file)"

    missing_result = await registry.execute_tool("read_file", {"file_path": "nope.txt"})
    assert missing_result.is_error is True
    assert "file not found" in missing_result.output


async def test_write_file_creates_parents_and_overwrites(registry, tmp_path):
    result = await registry.execute_tool(
        "write_file", {"file_path": "nested/dir/out.txt", "content": "你好"}
    )
    target = tmp_path / "nested" / "dir" / "out.txt"
    assert result.is_error is False
    assert target.read_text(encoding="utf-8") == "你好"

    await registry.execute_tool(
        "write_file", {"file_path": "nested/dir/out.txt", "content": "新内容"}
    )
    assert target.read_text(encoding="utf-8") == "新内容"


async def test_edit_file_unique_match_returns_diff(registry, tmp_path):
    target = tmp_path / "edit.txt"
    target.write_text("alpha\nold\nomega\n", encoding="utf-8")

    result = await registry.execute_tool(
        "edit_file", {"file_path": "edit.txt", "old_string": "old", "new_string": "new"}
    )
    assert result.is_error is False
    assert "-old" in result.output
    assert "+new" in result.output
    assert target.read_text(encoding="utf-8") == "alpha\nnew\nomega\n"


async def test_edit_file_rejects_missing_multiple_and_invalid(registry, tmp_path):
    target = tmp_path / "edit.txt"
    target.write_text("foo\nbar\nfoo\n", encoding="utf-8")

    not_found = await registry.execute_tool(
        "edit_file", {"file_path": "edit.txt", "old_string": "ghost", "new_string": "x"}
    )
    assert not_found.is_error is True
    assert "not found" in not_found.output

    multiple = await registry.execute_tool(
        "edit_file", {"file_path": "edit.txt", "old_string": "foo", "new_string": "x"}
    )
    assert multiple.is_error is True
    assert "found 2 times" in multiple.output

    missing_file = await registry.execute_tool(
        "edit_file", {"file_path": "absent.txt", "old_string": "a", "new_string": "b"}
    )
    assert missing_file.is_error is True
    assert "file not found" in missing_file.output

    empty_old = await registry.execute_tool(
        "edit_file", {"file_path": "edit.txt", "old_string": "", "new_string": "b"}
    )
    assert empty_old.is_error is True
    assert "old_string must not be empty" in empty_old.output


async def test_run_shell_utf8_output_and_nonzero_exit(registry):
    command = 'Write-Output "你好"' if sys.platform == "win32" else "printf '你好\\n'"
    result = await registry.execute_tool("run_shell", {"command": command, "timeout": 10})
    assert result.is_error is False
    assert "你好" in result.output

    exit_result = await registry.execute_tool("run_shell", {"command": "exit 3", "timeout": 10})
    assert exit_result.is_error is False
    assert "Exit code: 3" in exit_result.output


async def test_run_shell_timeout(registry):
    command = "Start-Sleep -Seconds 5" if sys.platform == "win32" else "sleep 5"
    result = await registry.execute_tool("run_shell", {"command": command, "timeout": 1})
    assert result.is_error is True
    assert "timed out" in result.output


async def test_glob_filters_skip_dirs_and_sorts_by_mtime(registry, tmp_path):
    (tmp_path / "old.txt").write_text("old", encoding="utf-8")
    time.sleep(0.02)
    (tmp_path / "new.txt").write_text("new", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "code.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "secret.py").write_text("secret\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignored.py").write_text("ignored\n", encoding="utf-8")

    py_result = await registry.execute_tool("glob", {"pattern": "**/*.py", "path": "."})
    assert "sub/code.py" in py_result.output
    assert ".git/secret.py" not in py_result.output
    assert ".venv/ignored.py" not in py_result.output

    txt_result = await registry.execute_tool("glob", {"pattern": "*.txt", "path": "."})
    lines = txt_result.output.splitlines()
    assert lines[0] == "new.txt"
    assert lines[1] == "old.txt"

    empty_result = await registry.execute_tool("glob", {"pattern": "*.nope", "path": "."})
    assert empty_result.output == "No files matched the pattern."


async def test_grep_directory_single_file_include_and_binary(registry, tmp_path):
    (tmp_path / "a.py").write_text("needle\nother\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("needle\n", encoding="utf-8")
    (tmp_path / "binary.bin").write_bytes(b"\x00needle\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.py").write_text("needle in sub\n", encoding="utf-8")

    directory_result = await registry.execute_tool(
        "grep", {"pattern": "needle", "path": ".", "include": "*.py"}
    )
    assert "a.py:1:needle" in directory_result.output
    assert "sub/c.py:1:needle in sub" in directory_result.output
    assert "b.txt" not in directory_result.output
    assert "binary.bin" not in directory_result.output

    single_result = await registry.execute_tool(
        "grep", {"pattern": "needle", "path": "a.py"}
    )
    assert single_result.output == "a.py:1:needle"

    all_result = await registry.execute_tool("grep", {"pattern": "needle", "path": "."})
    assert "binary.bin" not in all_result.output

    invalid_result = await registry.execute_tool("grep", {"pattern": "(", "path": "."})
    assert invalid_result.is_error is True
    assert "invalid regex" in invalid_result.output

    no_match = await registry.execute_tool("grep", {"pattern": "zzz", "path": "."})
    assert no_match.output == "No matches found."


async def test_grep_max_results_truncation(registry, tmp_path):
    target = tmp_path / "many.txt"
    target.write_text("\n".join(["match"] * 10), encoding="utf-8")

    result = await registry.execute_tool(
        "grep", {"pattern": "match", "path": "many.txt", "max_results": 2}
    )
    assert result.output.count("many.txt:") == 2
    assert "truncated" in result.output


def test_schemas_for_both_protocols(registry):
    openai_schemas = registry.get_schemas("openai")
    assert len(openai_schemas) == 6
    assert all(item["type"] == "function" for item in openai_schemas)

    read_schema = next(
        item for item in openai_schemas if item["function"]["name"] == "read_file"
    )
    assert read_schema["function"]["parameters"]["type"] == "object"
    assert "file_path" in read_schema["function"]["parameters"]["properties"]

    anthropic_schemas = registry.get_schemas("anthropic")
    assert len(anthropic_schemas) == 6
    assert all("input_schema" in item for item in anthropic_schemas)


def test_deferred_tools_are_omitted_from_schemas(registry):
    registry.register(_DeferredTool())
    names = [item["function"]["name"] for item in registry.get_schemas("openai")]
    assert "deferred_tool" not in names
    assert len(names) == 6


async def test_registry_unknown_tool_and_invalid_arguments(registry):
    unknown = await registry.execute_tool("ghost_tool", {})
    assert unknown.is_error is True
    assert "unknown tool" in unknown.output

    invalid = await registry.execute_tool("read_file", {"file_path": "x", "start_line": 0})
    assert invalid.is_error is True
    assert "invalid arguments" in invalid.output


async def test_registry_timeout_and_exception_fallback():
    registry = ToolRegistry()
    registry.register(_SlowTool())
    registry.register(_BoomTool())

    timed_out = await registry.execute_tool("slow_tool", {}, timeout=0.05)
    assert timed_out.is_error is True
    assert "timed out" in timed_out.output

    boom = await registry.execute_tool("boom_tool", {})
    assert boom.is_error is True
    assert "boom" in boom.output


async def test_registry_truncates_long_output(registry, tmp_path):
    (tmp_path / "long.txt").write_text("x" * (MAX_OUTPUT_CHARS + 100), encoding="utf-8")

    result = await registry.execute_tool("read_file", {"file_path": "long.txt"})
    assert len(result.output) > MAX_OUTPUT_CHARS
    assert result.output.startswith("1\txxx")
    assert "truncated, total" in result.output


# ---------------------------------------------------------------------------
# Step 10A：延迟工具发现、检索与 tool_search
# ---------------------------------------------------------------------------


class _NamedDeferredTool(Tool):
    params_model = _EmptyParams
    should_defer = True

    def __init__(
        self,
        name: str,
        description: str,
        category: str = "read",
    ) -> None:
        super().__init__()
        self.name = name
        self.description = description
        self.category = category

    async def execute(self, params: BaseModel) -> ToolResult:
        return ToolResult(output=self.name)


def _schema_names(registry: ToolRegistry, protocol: str) -> set[str]:
    if protocol == "openai":
        return {
            item["function"]["name"]
            for item in registry.get_schemas(protocol)
        }
    return {item["name"] for item in registry.get_schemas(protocol)}


def test_registry_discovered_lifecycle_and_prefix_cleanup():
    registry = ToolRegistry()
    registry.register(_DeferredTool())

    assert registry.get_deferred_tool_names() == ["deferred_tool"]
    assert "deferred_tool" not in _schema_names(registry, "openai")

    registry.mark_discovered("deferred_tool")
    assert registry.is_discovered("deferred_tool") is True
    assert "deferred_tool" in _schema_names(registry, "openai")
    assert "deferred_tool" in _schema_names(registry, "anthropic")
    assert registry.get_deferred_tool_names() == []
    assert registry.get_deferred_tool_names(include_discovered=True) == [
        "deferred_tool"
    ]

    registry.reset_discovered()
    assert "deferred_tool" not in _schema_names(registry, "openai")

    registry.mark_discovered("deferred_tool")
    assert registry.unregister_prefix("deferred") == 1
    assert registry.is_discovered("deferred_tool") is False
    assert registry.unregister("deferred_tool") is False
    assert registry.get_deferred_tool_names() == []


def test_registry_search_and_find_deferred_tools():
    registry = ToolRegistry()
    for tool in (
        _NamedDeferredTool(
            "mcp__demo__ping",
            "Ping a demo service",
        ),
        _NamedDeferredTool(
            "mcp__other__ping",
            "Ping another service",
        ),
        _NamedDeferredTool(
            "mcp__demo__search",
            "Search demo records with filters",
        ),
    ):
        registry.register(tool)

    assert [tool.name for tool in registry.search_deferred_tools("ping")] == [
        "mcp__demo__ping",
        "mcp__other__ping",
    ]
    assert [
        tool.name for tool in registry.search_deferred_tools("search")
    ] == ["mcp__demo__search"]
    assert registry.search_deferred_tools("zzzzz") == []

    assert [
        tool.name
        for tool in registry.find_deferred_tools_by_names(
            ["mcp__demo__ping", "search"]
        )
    ] == ["mcp__demo__ping", "mcp__demo__search"]
    assert registry.find_deferred_tools_by_names(["ping"]) == []


async def test_tool_search_select_keyword_and_protocol_switching(tmp_path):
    registry = ToolRegistry()
    registry.register(
        _NamedDeferredTool("mcp__demo__ping", "Ping demo")
    )
    registry.register(
        _NamedDeferredTool("mcp__demo__search", "Search demo")
    )
    protocol = {"value": "openai"}
    search_tool = ToolSearchTool(
        registry,
        protocol_getter=lambda: protocol["value"],
        work_dir=tmp_path,
    )
    registry.register(search_tool)

    openai_result = await search_tool.execute(
        ToolSearchParams(query="select:mcp__demo__ping")
    )
    assert openai_result.is_error is False
    assert '"function"' in openai_result.output
    assert registry.is_discovered("mcp__demo__ping") is True
    assert "mcp__demo__ping" in _schema_names(registry, "openai")

    protocol["value"] = "anthropic"
    anthropic_result = await search_tool.execute(
        ToolSearchParams(query="search")
    )
    assert '"input_schema"' in anthropic_result.output
    assert registry.is_discovered("mcp__demo__search") is True
    assert "mcp__demo__search" in _schema_names(registry, "anthropic")

    missing = await search_tool.execute(
        ToolSearchParams(query="select:mcp__demo__missing")
    )
    assert missing.is_error is False
    assert "延迟工具" in missing.output

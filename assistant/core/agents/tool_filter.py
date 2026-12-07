"""SubAgent 工具白/黑名单过滤与 Worktree 目录重绑定。"""

from __future__ import annotations

from pathlib import Path

from assistant.core.agents.parser import AgentDefinition
from assistant.core.tools.base import Tool
from assistant.core.tools.edit_file import EditFileTool
from assistant.core.tools.glob_tool import GlobTool
from assistant.core.tools.grep_tool import GrepTool
from assistant.core.tools.read_file import ReadFileTool
from assistant.core.tools.registry import ToolRegistry
from assistant.core.tools.run_shell import RunShellTool
from assistant.core.tools.write_file import WriteFileTool

DEFAULT_BLOCKED_SUBAGENT_TOOLS = frozenset({"agent"})


def rebind_tool_work_dir(tool: Tool, target_dir: Path) -> Tool:
    """为内置文件/命令工具构造绑定到 target_dir 的新实例。"""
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
    registry = ToolRegistry()
    for tool in parent_registry.list_tools():
        if tool.name in blocked_tools:
            continue
        if defn is not None:
            if tool.name in defn.disallowed_tools:
                continue
            if (
                defn.tools is not None
                and tool.name not in defn.tools
            ):
                continue

        sub_tool = (
            rebind_tool_work_dir(tool, work_dir)
            if work_dir is not None
            else tool
        )
        registry.register(sub_tool)
        if parent_registry.is_discovered(tool.name):
            registry.mark_discovered(tool.name)
    return registry

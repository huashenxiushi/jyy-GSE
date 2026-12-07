"""SubAgent 解析、加载、Fork、权限、Trace、后台与并行测试。"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from assistant.core.agent import Agent
from assistant.core.agents import (
    AgentDefinition,
    AgentLoader,
    AgentParseError,
    TaskManager,
    TraceManager,
    build_forked_messages,
    filter_tools_for_agent,
    normalize_permission_mode,
    parse_agent_markdown,
)
from assistant.core.client import LLMClient
from assistant.core.config import ProviderConfig
from assistant.core.conversation import (
    ConversationManager,
    Message,
    ToolUseBlock,
)
from assistant.core.events import (
    AgentSubAgentEvent,
    StreamEnd,
    StreamEvent,
    TextDelta,
    ToolCallComplete,
)
from assistant.core.hooks import HookEngine, load_hooks
from assistant.core.permissions.checker import create_default_checker
from assistant.core.permissions.modes import PermissionMode
from assistant.core.tools.agent_tool import SubAgentParams, SubAgentTool
from assistant.core.tools.base import Tool, ToolResult
from assistant.core.tools.registry import create_default_registry
from assistant.core.worktree import WorktreeManager

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None,
    reason="需要安装 git",
)


def make_provider() -> ProviderConfig:
    return ProviderConfig(
        name="fake",
        protocol="openai",
        model="fake-model",
        base_url="https://example.com",
        api_key="fake-key",
    )


class ScriptedClient(LLMClient):
    def __init__(
        self,
        responses: list[list[StreamEvent]],
        *,
        delay: float = 0.0,
    ) -> None:
        super().__init__(make_provider())
        self.responses = [list(response) for response in responses]
        self.delay = delay
        self.calls: list[list[dict[str, Any]]] = []
        self.tools_passed: list[list[dict[str, Any]] | None] = []
        self.closed = False

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        index = len(self.calls)
        self.calls.append([dict(message) for message in messages])
        self.tools_passed.append(tools)
        if self.delay:
            await asyncio.sleep(self.delay)
        if not self.responses:
            return
        selected = self.responses[min(index, len(self.responses) - 1)]
        for event in selected:
            yield event

    async def aclose(self) -> None:
        self.closed = True


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / ".gitignore").write_text(".assistant/\n", encoding="utf-8")
    (repo / "shared.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "init")
    return repo


def _agent_markdown(
    name: str = "demo",
    *,
    permission: str = "default",
    isolation: str = "",
    tools: list[str] | None = None,
) -> str:
    tool_line = f"tools: {tools}\n" if tools is not None else ""
    return (
        "---\n"
        f"name: {name}\n"
        "description: 演示子 Agent\n"
        f"permission_mode: {permission}\n"
        f"isolation: {isolation}\n"
        f"{tool_line}"
        "---\n\n"
        "你是测试子 Agent。\n"
    )


class _StaticLoader:
    def __init__(self, defn: AgentDefinition) -> None:
        self.defn = defn

    def get(self, name: str) -> AgentDefinition | None:
        return self.defn if name == self.defn.name else None

    def get_catalog(self) -> list[tuple[str, str]]:
        return [(self.defn.name, self.defn.description)]


class _NamedTool(Tool):
    params_model = type("P", (BaseModel,), {})

    def __init__(self, name: str, category: str = "read") -> None:
        super().__init__()
        self.name = name
        self.description = name
        self.category = category

    async def execute(self, params: BaseModel) -> ToolResult:
        return ToolResult(output=self.name)


# ---------------------------------------------------------------------------
# 解析与加载
# ---------------------------------------------------------------------------


def test_parse_agent_markdown_and_permission_aliases():
    text = (
        "---\n"
        "name: reviewer\n"
        "description: 审查代码\n"
        "allowed_tools: [read_file, grep]\n"
        "disallowed-tools: [run_shell]\n"
        "permissionMode: acceptEdits\n"
        "maxTurns: 9\n"
        "isolation: worktree\n"
        "background: true\n"
        "model: backup\n"
        "---\n\n"
        "只读审查。\n"
    )
    defn = parse_agent_markdown(text)
    assert defn.name == "reviewer"
    assert defn.tools == ("read_file", "grep")
    assert defn.disallowed_tools == ("run_shell",)
    assert defn.permission_mode == PermissionMode.ACCEPT_EDITS
    assert defn.max_turns == 9
    assert defn.isolation == "worktree"
    assert defn.background is True
    assert defn.model == "backup"

    assert normalize_permission_mode("bypassPermissions") == PermissionMode.BYPASS
    assert normalize_permission_mode("acceptedits") == PermissionMode.ACCEPT_EDITS
    assert normalize_permission_mode(None) is None

    with pytest.raises(AgentParseError):
        parse_agent_markdown(
            "---\nname: Bad Name\ndescription: x\n---\nbody"
        )
    with pytest.raises(AgentParseError):
        normalize_permission_mode("godmode")


def test_agent_loader_priority_and_builtins(tmp_path):
    user_dir = tmp_path / "user-agents"
    project_dir = tmp_path / "project-agents"
    user_dir.mkdir()
    project_dir.mkdir()
    (user_dir / "demo.md").write_text(
        _agent_markdown("demo", permission="plan"),
        encoding="utf-8",
    )
    (project_dir / "demo.md").write_text(
        _agent_markdown("demo", permission="bypass"),
        encoding="utf-8",
    )
    (project_dir / "broken.md").write_text("no frontmatter", encoding="utf-8")

    loader = AgentLoader(
        tmp_path,
        user_agents_dir=user_dir,
        project_agents_dir=project_dir,
    )
    agents = loader.load_all()
    assert agents["demo"].source == "project"
    assert agents["demo"].permission_mode == PermissionMode.BYPASS
    assert agents["demo"].system_prompt == "你是测试子 Agent。"
    assert loader.get_catalog()

    explore = loader.get("explore")
    assert explore is not None
    assert set(explore.tools or ()) == {
        "read_file",
        "glob",
        "grep",
        "search_knowledge",
    }
    worker = loader.get("worker")
    assert worker is not None
    assert worker.isolation == "worktree"
    assert worker.disallowed_tools == ("agent",)


# ---------------------------------------------------------------------------
# 工具过滤与 Fork 历史
# ---------------------------------------------------------------------------


def test_filter_tools_blocks_agent_and_rebinds_work_dir(tmp_path):
    parent = create_default_registry(tmp_path)
    parent.register(_NamedTool("agent"))
    defn = AgentDefinition(
        name="demo",
        description="demo",
        system_prompt="prompt",
        tools=("read_file", "agent"),
    )

    filtered = filter_tools_for_agent(parent, defn)
    assert filtered.get("agent") is None
    assert [tool.name for tool in filtered.list_tools()] == ["read_file"]

    target = tmp_path / "target"
    target.mkdir()
    rebound = filter_tools_for_agent(parent, defn, work_dir=target)
    rebound_read = rebound.get("read_file")
    parent_read = parent.get("read_file")
    assert rebound_read is not None and parent_read is not None
    assert rebound_read.work_dir == target.resolve()
    assert parent_read.work_dir == tmp_path.resolve()

    no_agent = filter_tools_for_agent(parent, None)
    assert no_agent.get("agent") is None


def test_build_forked_messages_enforces_alternation():
    empty = build_forked_messages([], "task")
    assert [message.role for message in empty] == ["user"]

    last_user = build_forked_messages(
        [Message(role="user", content="hello")],
        "task",
    )
    assert [message.role for message in last_user] == [
        "user",
        "assistant",
        "user",
    ]

    pending = build_forked_messages(
        [
            Message(role="user", content="hello"),
            Message(
                role="assistant",
                content="",
                tool_uses=(
                    ToolUseBlock("call_1", "read_file", {}),
                ),
            ),
        ],
        "task",
    )
    assert [message.role for message in pending] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert pending[2].tool_results[0].tool_use_id == "call_1"
    assert "forked before parent tool completed" in (
        pending[2].tool_results[0].content
    )
    for previous, current in zip(pending, pending[1:]):
        assert previous.role != current.role


# ---------------------------------------------------------------------------
# 同步执行、Fork、权限与模型
# ---------------------------------------------------------------------------


def _make_tool(
    tmp_path: Path,
    client: LLMClient,
    *,
    registry=None,
    loader=None,
    permission_checker=None,
    parent_mode_getter=None,
    parent_conversation_getter=None,
    client_resolver=None,
    hook_engine=None,
    task_manager=None,
    trace_manager=None,
    worktree_manager=None,
    on_event=None,
):
    registry = registry or create_default_registry(tmp_path)
    return SubAgentTool(
        registry,
        client=client,
        protocol="openai",
        work_dir=tmp_path,
        permission_checker=permission_checker,
        agent_loader=loader,
        parent_mode_getter=parent_mode_getter,
        parent_conversation_getter=parent_conversation_getter,
        client_resolver=client_resolver,
        hook_engine=hook_engine,
        task_manager=task_manager,
        trace_manager=trace_manager,
        worktree_manager=worktree_manager,
        on_event=on_event,
        parent_agent_id="parent-1",
        trace_id="trace-1",
    )


async def test_defined_explore_subagent_records_trace(tmp_path):
    loader = AgentLoader(
        tmp_path,
        user_agents_dir=tmp_path / "u",
        project_agents_dir=tmp_path / "p",
    )
    client = ScriptedClient(
        [
            [
                TextDelta(text="探索结果"),
                StreamEnd(input_tokens=11, output_tokens=7),
            ]
        ]
    )
    trace = TraceManager()
    tool = _make_tool(
        tmp_path,
        client,
        loader=loader,
        trace_manager=trace,
    )

    result = await tool.execute(
        SubAgentParams(prompt="看一下代码", subagent_type="explore")
    )

    assert result.is_error is False
    assert "探索结果" in result.output
    records = trace.list_records("trace-1")
    assert len(records) == 1
    assert records[0].agent_type == "explore"
    assert records[0].parent_agent_id == "parent-1"
    assert records[0].status == "completed"
    assert records[0].turns >= 1
    assert records[0].input_tokens == 11
    assert records[0].output_tokens == 7


async def test_fork_subagent_uses_parent_history_without_consecutive_user(tmp_path):
    parent = ConversationManager()
    parent.add_user_message("历史问题")
    parent.add_assistant_message("历史回答")
    client = ScriptedClient([[TextDelta(text="fork结果"), StreamEnd()]])
    tool = _make_tool(
        tmp_path,
        client,
        parent_conversation_getter=lambda: parent,
    )

    result = await tool.execute(SubAgentParams(prompt="继续任务"))

    assert result.is_error is False
    assert "fork结果" in result.output
    roles = [message["role"] for message in client.calls[0]]
    assert roles == ["user", "assistant", "user"]
    for previous, current in zip(roles, roles[1:]):
        assert not (previous == "user" and current == "user")


async def test_parent_plan_mode_forces_child_read_only(tmp_path):
    defn = AgentDefinition(
        name="editor",
        description="editor",
        system_prompt="编辑",
        tools=None,
        permission_mode=PermissionMode.ACCEPT_EDITS,
    )
    checker = create_default_checker(
        tmp_path,
        user_rules_path=tmp_path / "user-permissions.yaml",
    )
    checker.mode = PermissionMode.PLAN
    client = ScriptedClient(
        [
            [
                ToolCallComplete(
                    "write_1",
                    "write_file",
                    {"file_path": "blocked.txt", "content": "x"},
                ),
                StreamEnd(finish_reason="tool_calls"),
            ],
            [TextDelta(text="完成"), StreamEnd()],
        ]
    )
    tool = _make_tool(
        tmp_path,
        client,
        loader=_StaticLoader(defn),
        permission_checker=checker,
    )

    result = await tool.execute(
        SubAgentParams(prompt="写文件", subagent_type="editor")
    )

    assert result.is_error is False
    assert not (tmp_path / "blocked.txt").exists()
    second_call_text = "\n".join(
        str(message.get("content", ""))
        for message in client.calls[1]
    )
    assert "denied" in second_call_text
    assert "plan" in second_call_text.lower()


async def test_child_permission_request_is_auto_denied(tmp_path):
    defn = AgentDefinition(
        name="editor",
        description="editor",
        system_prompt="编辑",
        tools=("write_file",),
        permission_mode=PermissionMode.DEFAULT,
    )
    checker = create_default_checker(
        tmp_path,
        user_rules_path=tmp_path / "user-permissions.yaml",
    )
    client = ScriptedClient(
        [
            [
                ToolCallComplete(
                    "write_1",
                    "write_file",
                    {"file_path": "blocked.txt", "content": "x"},
                ),
                StreamEnd(finish_reason="tool_calls"),
            ],
            [TextDelta(text="已建议人工处理"), StreamEnd()],
        ]
    )
    tool = _make_tool(
        tmp_path,
        client,
        loader=_StaticLoader(defn),
        permission_checker=checker,
    )

    result = await tool.execute(
        SubAgentParams(prompt="写文件", subagent_type="editor")
    )

    assert result.is_error is False
    assert not (tmp_path / "blocked.txt").exists()
    second_call_text = "\n".join(
        str(message.get("content", ""))
        for message in client.calls[1]
    )
    assert "子 Agent 非交互模式" in second_call_text


async def test_model_resolver_client_is_closed(tmp_path):
    primary = ScriptedClient([])
    secondary = ScriptedClient([[TextDelta(text="备用模型结果"), StreamEnd()]])
    tool = _make_tool(
        tmp_path,
        primary,
        client_resolver=lambda name: (secondary, "openai", True),
    )

    result = await tool.execute(
        SubAgentParams(prompt="任务", model="backup")
    )

    assert "备用模型结果" in result.output
    assert secondary.closed is True
    assert primary.calls == []


async def test_background_subagent_notification_and_cancel(tmp_path):
    manager = TaskManager()
    client = ScriptedClient(
        [[TextDelta(text="后台结果"), StreamEnd()]],
        delay=0.05,
    )
    tool = _make_tool(
        tmp_path,
        client,
        task_manager=manager,
    )

    started = await tool.execute(
        SubAgentParams(prompt="后台任务", run_in_background=True)
    )
    assert "task_id=" in started.output
    task_id = started.output.split("task_id=")[1].split(",")[0]

    for _ in range(50):
        if manager.get(task_id).status != "running":
            break
        await asyncio.sleep(0.02)
    notifications = manager.drain_notifications()
    assert notifications
    assert notifications[0].status == "completed"
    assert "后台结果" in notifications[0].summary

    slow_client = ScriptedClient(
        [[TextDelta(text="慢任务"), StreamEnd()]],
        delay=1.0,
    )
    slow_tool = _make_tool(
        tmp_path,
        slow_client,
        task_manager=manager,
    )
    started = await slow_tool.execute(
        SubAgentParams(prompt="慢任务", run_in_background=True)
    )
    slow_id = started.output.split("task_id=")[1].split(",")[0]
    await asyncio.sleep(0.05)
    assert manager.cancel(slow_id) is True
    await asyncio.sleep(0.1)
    await manager.aclose()


# ---------------------------------------------------------------------------
# Worktree 自动清理与并行隔离
# ---------------------------------------------------------------------------


async def test_worktree_subagent_auto_removes_clean_copy(tmp_path):
    repo = _init_repo(tmp_path)
    manager = WorktreeManager(repo)
    registry = create_default_registry(repo)
    client = ScriptedClient([[TextDelta(text="只读结论"), StreamEnd()]])
    tool = SubAgentTool(
        registry,
        client=client,
        protocol="openai",
        work_dir=repo,
        agent_loader=AgentLoader(
            repo,
            user_agents_dir=tmp_path / "u",
            project_agents_dir=tmp_path / "p",
        ),
        worktree_manager=manager,
    )

    result = await tool.execute(
        SubAgentParams(prompt="只读", subagent_type="worker")
    )

    assert result.is_error is False
    assert "## Worktree" not in result.output
    assert await manager.list_worktrees() == []


async def test_parallel_worktree_subagents_are_accelerated_and_isolated(tmp_path):
    repo = _init_repo(tmp_path)
    manager = WorktreeManager(repo)
    registry = create_default_registry(repo)
    parent_client = ScriptedClient(
        [
            [
                ToolCallComplete(
                    "a1",
                    "agent",
                    {
                        "prompt": "write one",
                        "subagent_type": "worker",
                        "model": "slow-one",
                    },
                ),
                ToolCallComplete(
                    "a2",
                    "agent",
                    {
                        "prompt": "write two",
                        "subagent_type": "worker",
                        "model": "slow-two",
                    },
                ),
                ToolCallComplete(
                    "a3",
                    "agent",
                    {
                        "prompt": "write three",
                        "subagent_type": "worker",
                        "model": "slow-three",
                    },
                ),
                StreamEnd(finish_reason="tool_calls"),
            ],
            [TextDelta(text="并行完成"), StreamEnd()],
        ]
    )
    child_clients: dict[str, ScriptedClient] = {}
    timeline: list[tuple[str, float]] = []

    def on_event(event: AgentSubAgentEvent) -> None:
        timeline.append((event.event_type, time.perf_counter()))

    def resolver(name: str):
        content = name.replace("slow-", "")
        child = ScriptedClient(
            [
                [
                    ToolCallComplete(
                        "write",
                        "write_file",
                        {
                            "file_path": "shared.txt",
                            "content": content,
                        },
                    ),
                    StreamEnd(finish_reason="tool_calls"),
                ],
                [TextDelta(text=f"{content} done"), StreamEnd()],
            ],
            delay=0.2,
        )
        child_clients[name] = child
        return child, "openai", True

    tool = SubAgentTool(
        registry,
        client=parent_client,
        protocol="openai",
        work_dir=repo,
        agent_loader=AgentLoader(
            repo,
            user_agents_dir=tmp_path / "u",
            project_agents_dir=tmp_path / "p",
        ),
        worktree_manager=manager,
        client_resolver=resolver,
        on_event=on_event,
    )
    registry.register(tool)
    agent = Agent(
        parent_client,
        registry,
        "openai",
        work_dir=repo,
        use_structured_prompt=True,
    )
    conversation = ConversationManager()
    conversation.add_user_message("并行写三个文件")

    events = []
    async for event in agent.run(conversation):
        events.append(event)

    started_at_times = [
        timestamp
        for event_type, timestamp in timeline
        if event_type == "started"
    ]
    assert len(started_at_times) == 3
    assert max(started_at_times) - min(started_at_times) < 1.5
    results = [
        event.output
        for event in events
        if getattr(event, "output", None) is not None
        and "## Worktree" in str(event.output)
    ]
    assert len(results) == 3
    assert all(client.closed for client in child_clients.values())

    worktrees = await manager.list_worktrees()
    assert len(worktrees) == 3
    contents = {
        (info.path / "shared.txt").read_text(encoding="utf-8").strip()
        for info in worktrees
    }
    assert contents == {"one", "two", "three"}
    assert (repo / "shared.txt").read_text(encoding="utf-8").strip() == "base"


# ---------------------------------------------------------------------------
# Review 修复：结构化结果、后台状态同步与 Hook 隔离
# ---------------------------------------------------------------------------


class FailingClient(LLMClient):
    """模拟 LLM 流式调用抛异常。"""

    def __init__(self) -> None:
        super().__init__(make_provider())
        self.closed = False

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        raise RuntimeError("llm boom")
        yield  # pragma: no cover

    async def aclose(self) -> None:
        self.closed = True


async def _wait_task_done(
    manager: TaskManager,
    task_id: str,
    *,
    timeout: float = 5.0,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        task = manager.get(task_id)
        assert task is not None
        if task.status != "running":
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"后台任务未在 {timeout}s 内结束")


async def test_params_isolation_worktree_applies_to_defined_subagent(
    tmp_path,
):
    repo = _init_repo(tmp_path)
    manager = WorktreeManager(repo)
    client = ScriptedClient(
        [
            [
                ToolCallComplete(
                    "write_1",
                    "write_file",
                    {
                        "file_path": "shared.txt",
                        "content": "child",
                    },
                ),
                StreamEnd(finish_reason="tool_calls"),
            ],
            [TextDelta(text="隔离写入完成"), StreamEnd()],
        ]
    )
    defn = AgentDefinition(
        name="isolated-editor",
        description="隔离编辑",
        system_prompt="在独立副本中完成修改",
        permission_mode=None,
    )
    checker = create_default_checker(
        repo,
        user_rules_path=tmp_path / "user-permissions.yaml",
    )
    tool = SubAgentTool(
        create_default_registry(repo),
        client=client,
        protocol="openai",
        work_dir=repo,
        permission_checker=checker,
        agent_loader=_StaticLoader(defn),
        worktree_manager=manager,
    )

    result = await tool.execute(
        SubAgentParams(
            prompt="修改 shared.txt",
            subagent_type="isolated-editor",
            isolation="worktree",
        )
    )

    assert result.is_error is False
    assert "## Worktree" in result.output
    assert (repo / "shared.txt").read_text(encoding="utf-8") == "base\n"
    listed = await manager.list_worktrees()
    assert len(listed) == 1
    assert "child" in (listed[0].path / "shared.txt").read_text(
        encoding="utf-8"
    )


async def test_body_containing_error_prefix_is_not_a_failure(tmp_path):
    client = ScriptedClient(
        [[TextDelta(text="Error: 这是正文里的说明"), StreamEnd()]]
    )
    tool = _make_tool(tmp_path, client)

    result = await tool.execute(SubAgentParams(prompt="任务"))

    assert result.is_error is False
    assert "Error: 这是正文里的说明" in result.output


async def test_background_task_syncs_turns_and_tokens(tmp_path):
    manager = TaskManager()
    client = ScriptedClient(
        [
            [
                TextDelta(text="统计结果"),
                StreamEnd(input_tokens=13, output_tokens=5),
            ]
        ],
        delay=0.02,
    )
    tool = _make_tool(tmp_path, client, task_manager=manager)

    started = await tool.execute(
        SubAgentParams(prompt="统计", run_in_background=True)
    )
    task_id = started.output.split("task_id=")[1].split(",")[0]
    await _wait_task_done(manager, task_id)

    task = manager.get(task_id)
    assert task is not None
    assert task.status == "completed"
    assert task.turns == 1
    assert task.input_tokens == 13
    assert task.output_tokens == 5
    assert task.worktree_path == ""
    assert task.worktree_slug == ""


async def test_background_task_clears_removed_worktree_fields(tmp_path):
    repo = _init_repo(tmp_path)
    manager = WorktreeManager(repo)
    tasks = TaskManager()
    client = ScriptedClient([[TextDelta(text="只读结论"), StreamEnd()]])
    tool = SubAgentTool(
        create_default_registry(repo),
        client=client,
        protocol="openai",
        work_dir=repo,
        agent_loader=AgentLoader(
            repo,
            user_agents_dir=tmp_path / "u",
            project_agents_dir=tmp_path / "p",
        ),
        task_manager=tasks,
        worktree_manager=manager,
    )

    started = await tool.execute(
        SubAgentParams(
            prompt="只读探索",
            subagent_type="worker",
            run_in_background=True,
        )
    )
    task_id = started.output.split("task_id=")[1].split(",")[0]
    await _wait_task_done(tasks, task_id)

    task = tasks.get(task_id)
    assert task is not None
    assert task.status == "completed"
    assert task.worktree_path == ""
    assert task.worktree_branch == ""
    assert task.worktree_slug == ""
    assert tasks.active_worktree_slugs() == set()
    assert await manager.list_worktrees() == []


async def test_background_failure_marks_task_and_notification_failed(
    tmp_path,
):
    manager = TaskManager()
    tool = _make_tool(tmp_path, FailingClient(), task_manager=manager)

    started = await tool.execute(
        SubAgentParams(prompt="失败任务", run_in_background=True)
    )
    task_id = started.output.split("task_id=")[1].split(",")[0]
    await _wait_task_done(manager, task_id)

    task = manager.get(task_id)
    assert task is not None
    assert task.status == "failed"
    assert "llm boom" in task.error
    notifications = manager.drain_notifications()
    assert len(notifications) == 1
    assert notifications[0].status == "failed"
    assert "llm boom" in notifications[0].summary


async def test_subagent_uses_isolated_hook_engine_and_closes_it(tmp_path):
    forks: list[HookEngine] = []
    closed: list[HookEngine] = []

    class SpyHookEngine(HookEngine):
        def fork_isolated(self) -> HookEngine:
            child = super().fork_isolated()

            async def _aclose() -> None:
                closed.append(child)
                await HookEngine.aclose(child)

            child.aclose = _aclose  # type: ignore[method-assign]
            forks.append(child)
            return child

    parent = SpyHookEngine(
        load_hooks(
            [
                {
                    "id": "fork-hook",
                    "event": "turn_start",
                    "action": {
                        "type": "prompt",
                        "message": "FORK_HOOK",
                    },
                }
            ]
        )
    )
    defn = AgentDefinition(
        name="demo",
        description="演示子 Agent",
        system_prompt="你是子 Agent",
        tools=("read_file",),
    )
    client = ScriptedClient([[TextDelta(text="完成"), StreamEnd()]])
    tool = _make_tool(
        tmp_path,
        client,
        loader=_StaticLoader(defn),
        hook_engine=parent,
    )

    result = await tool.execute(
        SubAgentParams(prompt="任务", subagent_type="demo")
    )

    assert result.is_error is False
    assert len(forks) == 1
    assert forks[0] in closed
    assert parent not in closed
    assert forks[0].agent_runner is None
    assert forks[0].hooks[0].executed is True
    assert parent.hooks[0].executed is False
    assert "FORK_HOOK" in str(client.calls[0][0]["content"])

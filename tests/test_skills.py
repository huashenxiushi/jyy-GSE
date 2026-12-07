"""Skill 解析、加载优先级、执行模式与 load_skill 工具测试。"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest

from assistant.core.client import LLMClient
from assistant.core.config import ProviderConfig
from assistant.core.context import RecoveryState
from assistant.core.conversation import ConversationManager
from assistant.core.events import StreamEnd, StreamEvent, TextDelta, ToolCallComplete
from assistant.core.hooks import HookEngine, load_hooks
from assistant.core.permissions.checker import create_default_checker
from assistant.core.skills.executor import SkillExecutor
from assistant.core.skills.loader import SkillLoader
from assistant.core.skills.parser import (
    SkillDef,
    SkillParseError,
    SkillValidationError,
    parse_skill_file,
    resolve_mode_and_context,
    substitute_arguments,
    validate_skill_tools,
)
from assistant.core.tools.load_skill import LoadSkillParams, LoadSkillTool
from assistant.core.tools.registry import ToolRegistry, create_default_registry


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _skill_md(name: str, description: str, body: str) -> str:
    return (
        "---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        "---\n\n"
        f"{body}\n"
    )


def test_parse_single_file_skill(tmp_path):
    path = tmp_path / "demo-skill.md"
    _write(path, _skill_md("demo-skill", "演示技能", "步骤一\n步骤二"))

    skill = parse_skill_file(path, "user")

    assert skill.name == "demo-skill"
    assert skill.description == "演示技能"
    assert skill.prompt_body == "步骤一\n步骤二"
    assert skill.is_directory is False


def test_parse_directory_skill(tmp_path):
    path = tmp_path / "demo-skill" / "SKILL.md"
    _write(path, _skill_md("demo-skill", "目录技能", "SOP"))

    skill = parse_skill_file(path, "project")

    assert skill.is_directory is True
    assert skill.source == "project"


def test_parse_skill_file_tolerates_crlf(tmp_path):
    path = tmp_path / "crlf-skill.md"
    content = _skill_md("crlf-skill", "Windows 换行", "CRLF_BODY")
    path.write_bytes(content.replace("\n", "\r\n").encode("utf-8"))

    skill = parse_skill_file(path, "user")

    assert skill.name == "crlf-skill"
    assert skill.description == "Windows 换行"
    assert skill.prompt_body == "CRLF_BODY"


def test_parse_skill_rejects_invalid_name_and_missing_description(tmp_path):
    invalid_name = tmp_path / "bad.md"
    _write(invalid_name, _skill_md("Bad Name", "描述", "body"))
    with pytest.raises(SkillParseError):
        parse_skill_file(invalid_name, "user")

    missing_description = tmp_path / "bad2.md"
    _write(missing_description, "---\nname: valid-name\n---\n\nbody")
    with pytest.raises(SkillParseError):
        parse_skill_file(missing_description, "user")


def test_skill_loader_priority_project_over_user_over_builtin(tmp_path):
    user_dir = tmp_path / "user-skills"
    project_dir = tmp_path / "project-skills"
    _write(
        user_dir / "shared-skill.md",
        _skill_md("shared-skill", "用户版本", "USER"),
    )
    _write(
        project_dir / "shared-skill.md",
        _skill_md("shared-skill", "项目版本", "PROJECT"),
    )

    loader = SkillLoader(
        tmp_path,
        user_skills_dir=user_dir,
        project_skills_dir=project_dir,
    )
    loaded = loader.load_all()

    assert loaded["shared-skill"].source == "project"
    assert loaded["shared-skill"].description == "项目版本"
    assert "summarize-learnings" in loaded

    (project_dir / "shared-skill.md").unlink()
    reloaded = loader.load_all()
    assert reloaded["shared-skill"].source == "user"


def test_user_skill_overrides_builtin(tmp_path):
    user_dir = tmp_path / "user-skills"
    _write(
        user_dir / "summarize-learnings.md",
        _skill_md("summarize-learnings", "用户自定义总结", "CUSTOM"),
    )
    loader = SkillLoader(tmp_path, user_skills_dir=user_dir)

    skill = loader.load_all()["summarize-learnings"]

    assert skill.source == "user"
    assert skill.description == "用户自定义总结"


def test_skill_loader_skips_bad_files(tmp_path):
    project_dir = tmp_path / "project-skills"
    _write(project_dir / "broken.md", "no frontmatter")
    _write(
        project_dir / "good-skill.md",
        _skill_md("good-skill", "正常", "OK"),
    )

    loader = SkillLoader(tmp_path, project_skills_dir=project_dir)
    loaded = loader.load_all()

    assert "good-skill" in loaded
    assert "broken" not in loaded


def test_substitute_arguments_and_append_fallback():
    assert substitute_arguments("执行 $ARGUMENTS", "任务") == "执行 任务"
    appended = substitute_arguments("执行步骤", "额外任务")
    assert appended.startswith("执行步骤")
    assert "## User Request" in appended
    assert "额外任务" in appended


def test_skill_loader_hot_reload(tmp_path):
    user_dir = tmp_path / "user-skills"
    path = user_dir / "hot-skill.md"
    _write(path, _skill_md("hot-skill", "热加载", "OLD_BODY"))

    loader = SkillLoader(tmp_path, user_skills_dir=user_dir)
    loader.load_all()
    _write(path, _skill_md("hot-skill", "热加载", "NEW_BODY"))

    skill = loader.get("hot-skill")

    assert skill is not None
    assert skill.prompt_body == "NEW_BODY"


async def test_load_skill_tool_activates_and_substitutes(tmp_path):
    user_dir = tmp_path / "user-skills"
    _write(
        user_dir / "demo-skill.md",
        _skill_md("demo-skill", "演示", "请处理 $ARGUMENTS"),
    )
    loader = SkillLoader(tmp_path, user_skills_dir=user_dir)
    activated: list[tuple[str, str]] = []
    tool = LoadSkillTool(
        loader,
        on_activate=lambda name, body: activated.append((name, body)),
        work_dir=tmp_path,
    )

    result = await tool.execute(
        LoadSkillParams(name="demo-skill", arguments="这个任务")
    )

    assert result.is_error is False
    assert "请处理 这个任务" in result.output
    assert activated == [("demo-skill", "请处理 这个任务")]


async def test_load_skill_tool_unknown_lists_catalog(tmp_path):
    loader = SkillLoader(tmp_path)
    tool = LoadSkillTool(loader, work_dir=tmp_path)

    result = await tool.execute(LoadSkillParams(name="missing-skill"))

    assert result.is_error is True
    assert "not found" in result.output
    assert "summarize-learnings" in result.output


async def test_load_skill_tool_notes_directory_path(tmp_path):
    project_dir = tmp_path / "project-skills"
    skill_dir = project_dir / "dir-skill"
    _write(skill_dir / "SKILL.md", _skill_md("dir-skill", "目录型", "SOP"))
    loader = SkillLoader(tmp_path, project_skills_dir=project_dir)
    tool = LoadSkillTool(loader, work_dir=tmp_path)

    result = await tool.execute(LoadSkillParams(name="dir-skill"))

    assert result.is_error is False
    assert str(skill_dir) in result.output


# ---------------------------------------------------------------------------
# Step 9A：扩展 frontmatter、白名单校验与热重载
# ---------------------------------------------------------------------------


class FakeSkillLLMClient(LLMClient):
    def __init__(self, responses: list[list[StreamEvent]] | None = None):
        super().__init__(
            ProviderConfig(
                name="fake",
                protocol="openai",
                model="fake-model",
                base_url="https://example.com",
                api_key="fake-key",
            )
        )
        self.responses = [list(response) for response in (responses or [])]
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
        if not self.responses:
            return
        selected = self.responses[min(index, len(self.responses) - 1)]
        for event in selected:
            yield event

    async def aclose(self) -> None:
        self.closed = True


def _make_skill(
    name: str = "demo-skill",
    *,
    mode: str = "inline",
    context: str = "full",
    allowed_tools: tuple[str, ...] = (),
    model: str | None = None,
    prompt_body: str = "TASK: $ARGUMENTS",
) -> SkillDef:
    return SkillDef(
        name=name,
        description="demo",
        prompt_body=prompt_body,
        source="builtin",
        mode=mode,  # type: ignore[arg-type]
        context=context,  # type: ignore[arg-type]
        allowed_tools=allowed_tools,
        model=model,
    )


def _tool_names(tools: list[dict[str, Any]] | None) -> set[str]:
    assert tools is not None
    return {schema["function"]["name"] for schema in tools}


def test_parse_skill_extended_frontmatter(tmp_path):
    path = tmp_path / "extended.md"
    _write(
        path,
        "---\n"
        "name: extended-skill\n"
        "description: 扩展技能\n"
        "mode: fork\n"
        "context: recent\n"
        "allowed-tools: [read_file, grep, read_file]\n"
        "model: backup-model\n"
        "---\n\n"
        "SOP $ARGUMENTS\n",
    )

    skill = parse_skill_file(path, "user")

    assert skill.mode == "fork"
    assert skill.context == "recent"
    assert skill.allowed_tools == ("read_file", "grep")
    assert skill.model == "backup-model"


def test_resolve_mode_and_context_normalizes_legacy_fork():
    assert resolve_mode_and_context({"context": "fork"}) == ("fork", "full")
    assert resolve_mode_and_context(
        {"mode": "inline", "context": "fork"}
    ) == ("inline", "full")
    assert resolve_mode_and_context({}) == ("inline", "full")
    assert resolve_mode_and_context({"mode": "fork"}) == ("fork", "full")

    with pytest.raises(SkillParseError):
        resolve_mode_and_context({"mode": "parallel"})
    with pytest.raises(SkillParseError):
        resolve_mode_and_context({"context": "everything"})
    with pytest.raises(SkillParseError):
        resolve_mode_and_context({"mode": 1})


def test_parse_skill_rejects_invalid_allowed_tools_and_model(tmp_path):
    bad_tools = tmp_path / "bad-tools.md"
    _write(
        bad_tools,
        "---\n"
        "name: bad-tools\n"
        "description: 非法白名单\n"
        "allowed_tools: read_file\n"
        "---\n\nbody\n",
    )
    with pytest.raises(SkillParseError):
        parse_skill_file(bad_tools, "user")

    bad_item = tmp_path / "bad-item.md"
    _write(
        bad_item,
        "---\n"
        "name: bad-item\n"
        "description: 非法白名单项\n"
        "allowed_tools: [read_file, 1]\n"
        "---\n\nbody\n",
    )
    with pytest.raises(SkillParseError):
        parse_skill_file(bad_item, "user")

    bad_model = tmp_path / "bad-model.md"
    _write(
        bad_model,
        "---\n"
        "name: bad-model\n"
        "description: 非法模型\n"
        "model: 123\n"
        "---\n\nbody\n",
    )
    with pytest.raises(SkillParseError):
        parse_skill_file(bad_model, "user")


def test_validate_skill_tools_rejects_unknown_tool(tmp_path):
    registry = create_default_registry(tmp_path)

    validate_skill_tools(
        [_make_skill(allowed_tools=("read_file", "grep"))],
        registry,
    )

    with pytest.raises(SkillValidationError, match="ghost_tool"):
        validate_skill_tools(
            [_make_skill(allowed_tools=("read_file", "ghost_tool"))],
            registry,
        )


def test_builtin_skills_include_four_templates_and_validate(tmp_path):
    loader = SkillLoader(
        tmp_path,
        user_skills_dir=tmp_path / "user-skills",
        project_skills_dir=tmp_path / "project-skills",
    )
    names = {skill.name for skill in loader.list_skills()}
    assert {"summarize-learnings", "commit", "review", "test"} <= names

    review = loader.get("review")
    assert review is not None
    assert review.mode == "fork"
    assert review.context == "recent"
    assert set(review.allowed_tools) == {
        "read_file",
        "glob",
        "grep",
        "run_shell",
    }

    test_skill = loader.get("test")
    assert test_skill is not None
    assert "uv run python -m pytest" in test_skill.prompt_body

    loader.validate_tools(create_default_registry(tmp_path))


def test_loader_needs_reload_and_reload(tmp_path):
    user_dir = tmp_path / "user-skills"
    loader = SkillLoader(tmp_path, user_skills_dir=user_dir)
    loader.load_all()
    assert loader.needs_reload() is False

    _write(
        user_dir / "fresh-skill.md",
        _skill_md("fresh-skill", "新增技能", "BODY"),
    )
    assert loader.needs_reload() is True

    reloaded = loader.reload()
    assert "fresh-skill" in reloaded
    assert loader.needs_reload() is False


def test_loader_reload_keeps_old_cache_on_validation_error(tmp_path):
    user_dir = tmp_path / "user-skills"
    path = user_dir / "guarded-skill.md"
    _write(
        path,
        "---\n"
        "name: guarded-skill\n"
        "description: 白名单技能\n"
        "allowed_tools: [read_file]\n"
        "---\n\nBODY\n",
    )
    loader = SkillLoader(tmp_path, user_skills_dir=user_dir)
    loader.load_all()
    registry = create_default_registry(tmp_path)

    _write(
        path,
        "---\n"
        "name: guarded-skill\n"
        "description: 白名单技能\n"
        "allowed_tools: [ghost_tool]\n"
        "---\n\nBODY\n",
    )
    with pytest.raises(SkillValidationError):
        loader.reload(registry)

    cached = loader._cache["guarded-skill"]
    assert cached.allowed_tools == ("read_file",)


# ---------------------------------------------------------------------------
# Step 9A：SkillExecutor fork 执行
# ---------------------------------------------------------------------------


def _make_executor(
    tmp_path: Path,
    client: FakeSkillLLMClient,
    *,
    registry: ToolRegistry | None = None,
    active_skills: dict[str, str] | None = None,
    permission_checker=None,
    hook_engine: HookEngine | None = None,
    client_resolver=None,
) -> SkillExecutor:
    return SkillExecutor(
        client_getter=lambda: client,
        protocol_getter=lambda: "openai",
        registry=registry or create_default_registry(tmp_path),
        work_dir=tmp_path,
        active_skills=active_skills if active_skills is not None else {},
        permission_checker=permission_checker,
        hook_engine=hook_engine,
        client_resolver=client_resolver,
    )


def _assert_no_consecutive_user(messages: list[dict[str, Any]]) -> None:
    roles = [message["role"] for message in messages]
    assert roles
    for previous, current in zip(roles, roles[1:]):
        assert not (previous == "user" and current == "user"), roles


async def test_execute_fork_none_context_isolated(tmp_path):
    client = FakeSkillLLMClient(
        [[TextDelta(text="fork answer"), StreamEnd()]]
    )
    active_skills: dict[str, str] = {}
    executor = _make_executor(tmp_path, client, active_skills=active_skills)
    conversation = ConversationManager()
    conversation.add_user_message("主对话问题")
    conversation.add_assistant_message("主对话回答")
    original = [message.content for message in conversation.get_messages()]

    result = await executor.execute_fork(
        _make_skill(context="none"),
        "TASK",
        conversation,
    )

    assert result.output == "fork answer"
    assert result.is_error is False
    assert active_skills == {}
    assert [message.content for message in conversation.get_messages()] == original
    assert client.calls[0][-1]["role"] == "user"
    _assert_no_consecutive_user(client.calls[0])


async def test_execute_fork_full_context_merges_single_user_message(tmp_path):
    client = FakeSkillLLMClient(
        [[TextDelta(text="full result"), StreamEnd()]]
    )
    executor = _make_executor(tmp_path, client)
    conversation = ConversationManager()
    conversation.add_user_message("历史问题")
    conversation.add_assistant_message("历史回答")

    result = await executor.execute_fork(
        _make_skill(context="full"),
        "重点任务",
        conversation,
    )

    assert result.output == "full result"
    first_call = client.calls[0]
    assert len(first_call) == 1
    assert first_call[0]["role"] == "user"
    content = first_call[0]["content"]
    assert "## Previous Conversation Summary" in content
    assert "历史问题" in content
    assert "重点任务" in content


async def test_execute_fork_recent_context_strict_alternation(tmp_path):
    client = FakeSkillLLMClient(
        [[TextDelta(text="recent result"), StreamEnd()]]
    )
    executor = _make_executor(tmp_path, client)
    conversation = ConversationManager()
    conversation.add_user_message("u1")
    conversation.add_assistant_message("a1")
    conversation.add_user_message("u2")

    result = await executor.execute_fork(
        _make_skill(context="recent"),
        "TASK",
        conversation,
    )

    assert result.output == "recent result"
    roles = [message["role"] for message in client.calls[0]]
    assert roles == ["user", "assistant", "user", "assistant", "user"]
    assert client.calls[0][3]["content"] == "收到，请继续说明具体任务。"
    assert client.calls[0][-1]["content"].startswith("TASK: ")
    assert client.calls[0][-1]["content"].endswith("TASK")
    _assert_no_consecutive_user(client.calls[0])


async def test_execute_fork_excludes_load_skill_and_enforces_allowed_tools(tmp_path):
    client = FakeSkillLLMClient(
        [[TextDelta(text="done"), StreamEnd()]]
    )
    registry = create_default_registry(tmp_path)
    loader = SkillLoader(tmp_path)
    registry.register(LoadSkillTool(loader, work_dir=tmp_path))
    executor = _make_executor(tmp_path, client, registry=registry)

    await executor.execute_fork(_make_skill(allowed_tools=()), "A")
    assert _tool_names(client.tools_passed[0]) == {
        "read_file",
        "write_file",
        "edit_file",
        "run_shell",
        "glob",
        "grep",
    }

    await executor.execute_fork(
        _make_skill(allowed_tools=("read_file",)),
        "B",
    )
    assert _tool_names(client.tools_passed[1]) == {"read_file"}


async def test_execute_fork_blocks_disallowed_tool_execution(tmp_path):
    client = FakeSkillLLMClient(
        [
            [
                ToolCallComplete(
                    "call_1",
                    "write_file",
                    {"file_path": "blocked.txt", "content": "bad"},
                ),
                StreamEnd(finish_reason="tool_calls"),
            ],
            [TextDelta(text="已改用只读方案"), StreamEnd()],
        ]
    )
    executor = _make_executor(tmp_path, client)

    result = await executor.execute_fork(
        _make_skill(allowed_tools=("read_file",)),
        "只读审查",
    )

    assert result.output == "已改用只读方案"
    assert not (tmp_path / "blocked.txt").exists()


async def test_execute_fork_auto_denies_permission_requests(tmp_path):
    client = FakeSkillLLMClient(
        [
            [
                ToolCallComplete(
                    "call_1",
                    "write_file",
                    {"file_path": "blocked.txt", "content": "bad"},
                ),
                StreamEnd(finish_reason="tool_calls"),
            ],
            [TextDelta(text="已建议用户手动执行"), StreamEnd()],
        ]
    )
    checker = create_default_checker(
        tmp_path,
        user_rules_path=tmp_path / "user-permissions.yaml",
    )
    executor = _make_executor(
        tmp_path,
        client,
        permission_checker=checker,
    )

    result = await executor.execute_fork(
        _make_skill(allowed_tools=("write_file",)),
        "写文件",
    )

    assert result.output == "已建议用户手动执行"
    assert result.is_error is False
    assert not (tmp_path / "blocked.txt").exists()
    assert checker.mode.value == "default"


async def test_execute_fork_isolates_parent_hook_state(tmp_path):
    hook_engine = HookEngine(
        load_hooks(
            [
                {
                    "id": "fork-once",
                    "event": "pre_send",
                    "once": True,
                    "action": {"type": "prompt", "message": "FORK_ONLY"},
                }
            ]
        )
    )
    client = FakeSkillLLMClient(
        [[TextDelta(text="hooked result"), StreamEnd()]]
    )
    executor = _make_executor(
        tmp_path,
        client,
        hook_engine=hook_engine,
    )

    result = await executor.execute_fork(_make_skill(context="none"), "A")

    assert result.output == "hooked result"
    assert hook_engine.hooks[0].executed is False
    assert hook_engine.consume_prompt_messages() == []
    await hook_engine.aclose()


async def test_execute_fork_model_resolver_switches_and_closes_client(tmp_path):
    primary = FakeSkillLLMClient()
    secondary = FakeSkillLLMClient(
        [[TextDelta(text="secondary result"), StreamEnd()]]
    )

    def resolver(name: str):
        assert name == "backup-model"
        return secondary, "openai", True

    executor = _make_executor(
        tmp_path,
        primary,
        client_resolver=resolver,
    )

    result = await executor.execute_fork(
        _make_skill(model="backup-model"),
        "A",
    )

    assert result.output == "secondary result"
    assert secondary.closed is True
    assert primary.calls == []


async def test_execute_fork_does_not_record_recovery_state(tmp_path):
    recovery = RecoveryState()
    client = FakeSkillLLMClient(
        [[TextDelta(text="isolated"), StreamEnd()]]
    )
    executor = SkillExecutor(
        client_getter=lambda: client,
        protocol_getter=lambda: "openai",
        registry=create_default_registry(tmp_path),
        work_dir=tmp_path,
        active_skills={},
        recovery_state_getter=lambda: recovery,
    )

    await executor.execute_fork(_make_skill(context="none"), "TASK")

    assert recovery.snapshot_skills() == []


async def test_load_skill_tool_routes_fork_mode_through_executor(tmp_path):
    user_dir = tmp_path / "user-skills"
    _write(
        user_dir / "fork-demo.md",
        "---\n"
        "name: fork-demo\n"
        "description: 隔离技能\n"
        "mode: fork\n"
        "context: none\n"
        "---\n\n请完成任务：$ARGUMENTS\n",
    )
    loader = SkillLoader(tmp_path, user_skills_dir=user_dir)
    client = FakeSkillLLMClient(
        [[TextDelta(text="FORK_SUMMARY"), StreamEnd()]]
    )
    active_skills: dict[str, str] = {}
    executor = _make_executor(tmp_path, client, active_skills=active_skills)
    activated: list[tuple[str, str]] = []
    tool = LoadSkillTool(
        loader,
        on_activate=lambda name, body: activated.append((name, body)),
        work_dir=tmp_path,
        skill_executor=executor,
    )

    result = await tool.execute(
        LoadSkillParams(name="fork-demo", arguments="检查代码")
    )

    assert result.is_error is False
    assert result.output.startswith("[Skill 'fork-demo' fork result]")
    assert "FORK_SUMMARY" in result.output
    assert active_skills == {}
    assert activated == []

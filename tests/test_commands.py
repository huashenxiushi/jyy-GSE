"""斜杠命令注册、解析、加载、内置命令与 Skill 短命令测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from assistant.core.commands import (
    Command,
    CommandRegistry,
    CommandType,
    complete_commands,
    dispatch_command,
    load_user_commands,
    parse_command,
    register_builtin_commands,
    register_skill_commands,
)
from assistant.core.hooks import HookEngine, load_hooks
from assistant.core.skills.loader import SkillLoader


class FakeController:
    def __init__(self) -> None:
        self.system_messages: list[str] = []
        self.state_changed = False
        self.prompt_started = False
        self.dispatched_prompt = ""
        self.fork_result: str | None = None
        self.mode: str | None = None
        self.cleared = False
        self.compacted: list[str] = []
        self.sent: list[str] = []
        self.created = False
        self.loaded: list[str] = []
        self.deleted_sessions: list[str] = []
        self.cancelled_tasks: list[str] = []
        self.worktree_calls: list[tuple[str, str]] = []

    async def emit_system_message(self, text: str) -> None:
        self.system_messages.append(text)

    async def send_user_message(self, text: str) -> None:
        self.prompt_started = True
        self.dispatched_prompt = text
        self.sent.append(text)

    async def set_mode(self, mode: str) -> None:
        self.mode = mode

    async def clear_session(self) -> None:
        self.cleared = True

    async def compact_context(self, focus: str = "") -> str:
        self.compacted.append(focus)
        return f"压缩完成: {focus}"

    async def list_sessions_text(self) -> str:
        return "SESSIONS"

    async def create_new_session(self) -> str:
        self.created = True
        return "new-session"

    async def load_session_by_id(self, session_id: str) -> str:
        self.loaded.append(session_id)
        return f"loaded:{session_id}"

    async def delete_session_by_id(self, session_id: str = "") -> str:
        self.deleted_sessions.append(session_id)
        return f"deleted:{session_id or 'current'}"

    async def get_status_text(self) -> str:
        return "STATUS"

    async def list_tasks_text(self) -> str:
        return "TASKS"

    async def cancel_task_by_id(self, task_id: str) -> str:
        self.cancelled_tasks.append(task_id)
        return f"cancelled:{task_id}"

    async def list_worktrees_text(self) -> str:
        return "WORKTREES"

    async def manage_worktree(self, action: str, args: str) -> str:
        self.worktree_calls.append((action, args))
        return f"WT:{action}:{args}"

    async def get_memory_text(self) -> str:
        return "MEMORY"

    async def get_permissions_text(self) -> str:
        return "PERMISSIONS"

    async def reload_skills(self) -> str:
        return "skills reloaded"

    async def reload_hooks(self) -> str:
        return "hooks reloaded"

    async def get_mcp_text(self) -> str:
        return "MCP STATUS"

    async def reload_mcp(self) -> str:
        return "MCP RELOADED"

    async def run_fork_skill(self, skill, args: str) -> str:
        self.fork_result = f"FORK:{skill.name}:{args}"
        return self.fork_result

    def mark_state_changed(self) -> None:
        self.state_changed = True


class FakeSkillExecutor:
    def __init__(self) -> None:
        self.active_skills: dict[str, str] = {}

    def execute_inline(self, skill, args: str) -> str:
        rendered = f"{skill.prompt_body}::{args}"
        self.active_skills[skill.name] = rendered
        return rendered


def _registry() -> CommandRegistry:
    registry = CommandRegistry()
    register_builtin_commands(registry)
    return registry


async def _dispatch(text: str, **kwargs):
    controller = FakeController()
    result = await dispatch_command(
        text,
        kwargs.pop("registry", _registry()),
        controller,
        **kwargs,
    )
    return result, controller


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# 注册中心
# ---------------------------------------------------------------------------


def test_registry_normalizes_names_and_aliases():
    registry = CommandRegistry()
    registry.register(
        Command(
            name="  Help ",
            description="帮助",
            type=CommandType.LOCAL,
            aliases=(" H ", "?"),
        )
    )

    command = registry.find("HELP")
    assert command is not None
    assert command.name == "help"
    assert command.aliases == ("h", "?")
    assert registry.find("?") is command
    assert registry.list_commands()[0].name == "help"


def test_registry_rejects_name_and_alias_conflicts():
    registry = CommandRegistry()
    registry.register(
        Command(name="help", description="", type=CommandType.LOCAL)
    )
    with pytest.raises(ValueError):
        registry.register(
            Command(name="help", description="", type=CommandType.LOCAL)
        )
    with pytest.raises(ValueError):
        registry.register(
            Command(
                name="other",
                description="",
                type=CommandType.LOCAL,
                aliases=("help",),
            )
        )


def test_registry_unregister_and_replace_by_source_isolated_instances():
    first = _registry()
    second = _registry()

    assert first.unregister("help") is True
    assert first.find("help") is None
    assert second.find("help") is not None

    skipped = second.replace_by_source(
        "skill",
        [
            Command(
                name="help",
                description="冲突",
                type=CommandType.PROMPT,
                source="skill",
            ),
            Command(
                name="demo",
                description="演示",
                type=CommandType.PROMPT,
                source="skill",
            ),
        ],
    )
    assert skipped == ["help"]
    assert second.find("help").source == "builtin"
    assert second.find("demo") is not None

    second.replace_by_source("skill", [])
    assert second.find("demo") is None
    assert first.find("demo") is None


# ---------------------------------------------------------------------------
# 解析与补全
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hello", ("", "", False)),
        ("/", ("", "", True)),
        ("/   ", ("", "", True)),
        ("/HELP", ("help", "", True)),
        ("/compact 保留报错", ("compact", "保留报错", True)),
        ("  /Plan 重构  ", ("plan", "重构", True)),
    ],
)
def test_parse_command(text, expected):
    assert parse_command(text) == expected


def test_complete_commands_prefix_alias_hidden_and_limit():
    registry = _registry()
    registry.register(
        Command(
            name="zzz",
            description="隐藏",
            type=CommandType.LOCAL,
            hidden=True,
        )
    )
    registry.register(
        Command(
            name="alpha",
            description="别名命中",
            type=CommandType.LOCAL,
            aliases=("hint",),
        )
    )

    suggestions = complete_commands(registry, "/h", limit=8)
    names = [item.name for item in suggestions]
    assert names[0] == "help"
    assert "alpha" in names
    assert all("zzz" != name for name in names)
    assert all("\x1b" not in item.description for item in suggestions)

    limited = complete_commands(registry, "", limit=3)
    assert len(limited) == 3
    assert all(item.name != "zzz" for item in limited)


# ---------------------------------------------------------------------------
# 用户自定义命令加载
# ---------------------------------------------------------------------------


def test_load_user_commands_project_overrides_and_namespace(tmp_path):
    user_dir = tmp_path / "user"
    project_root = tmp_path / "project"
    _write(
        user_dir / "commands" / "git" / "log.md",
        "---\n"
        "description: 用户版本日志\n"
        "aliases: [gl]\n"
        "argument-hint: <range>\n"
        "---\n\n用户日志 $ARGUMENTS\n",
    )
    _write(
        project_root / ".assistant" / "commands" / "git" / "log.md",
        "---\n"
        "description: 项目版本日志\n"
        "---\n\n项目日志\n",
    )
    _write(
        project_root / ".assistant" / "commands" / "plain.md",
        "# 标题\n\n正文第一行作为描述\n",
    )

    commands = {
        command.name: command
        for command in load_user_commands(project_root, user_dir=user_dir)
    }

    assert commands["git:log"].description == "项目版本日志"
    assert commands["git:log"].source == "user"
    assert commands["plain"].description == "正文第一行作为描述"


async def test_user_command_handler_substitutes_arguments(tmp_path):
    project_root = tmp_path / "project"
    _write(
        project_root / ".assistant" / "commands" / "echo.md",
        "---\ndescription: 回显\n---\n\n前缀 $ARGUMENTS\n",
    )
    registry = _registry()
    for command in load_user_commands(project_root, user_dir=tmp_path / "user"):
        registry.register(command)

    result, controller = await _dispatch(
        "/echo 你好",
        registry=registry,
    )

    assert result.handled is True
    assert result.prompt_started is True
    assert controller.sent == ["前缀 你好"]


async def test_user_command_handler_appends_when_no_placeholder(tmp_path):
    project_root = tmp_path / "project"
    _write(
        project_root / ".assistant" / "commands" / "note.md",
        "---\ndescription: 记录\n---\n\n固定正文\n",
    )
    registry = _registry()
    for command in load_user_commands(project_root, user_dir=tmp_path / "user"):
        registry.register(command)

    _result, controller = await _dispatch(
        "/note 附加内容",
        registry=registry,
    )

    assert "固定正文" in controller.sent[0]
    assert "## User Request" in controller.sent[0]
    assert "附加内容" in controller.sent[0]


# ---------------------------------------------------------------------------
# 内置命令分发
# ---------------------------------------------------------------------------


async def test_help_lists_commands_and_details():
    result, controller = await _dispatch("/help")
    assert result.is_error is False
    text = "\n".join(controller.system_messages)
    assert "内置命令" in text
    assert "/status" in text

    detail, detail_controller = await _dispatch("/help plan")
    detail_text = "\n".join(detail_controller.system_messages)
    assert detail.is_error is False
    assert "/plan" in detail_text
    assert "用法:" in detail_text

    unknown, unknown_controller = await _dispatch("/help ghost")
    assert unknown.is_error is True
    assert "未知命令" in unknown_controller.system_messages[0]


async def test_plan_do_compact_clear_and_session_commands():
    plan, controller = await _dispatch("/plan 重构认证")
    assert controller.mode == "plan"
    assert controller.sent == ["重构认证"]
    assert plan.state_changed is True
    assert plan.prompt_started is True

    do, do_controller = await _dispatch("/do")
    assert do_controller.mode == "default"
    assert do.state_changed is True

    compact, compact_controller = await _dispatch("/compact 保留报错")
    assert compact_controller.compacted == ["保留报错"]
    assert "压缩完成" in compact_controller.system_messages[0]
    assert compact.state_changed is True

    _clear, clear_controller = await _dispatch("/clear")
    assert clear_controller.cleared is True

    listed, list_controller = await _dispatch("/session")
    assert "SESSIONS" in list_controller.system_messages[0]

    created, created_controller = await _dispatch("/session new")
    assert created_controller.created is True
    assert "new-session" in created_controller.system_messages[0]
    assert created.state_changed is True

    loaded, loaded_controller = await _dispatch("/session load abc")
    assert loaded_controller.loaded == ["abc"]
    assert "loaded:abc" in loaded_controller.system_messages[0]

    deleted_cur, del_cur_ctrl = await _dispatch("/session delete")
    assert del_cur_ctrl.deleted_sessions == [""]
    assert deleted_cur.state_changed is True
    assert "deleted:current" in del_cur_ctrl.system_messages[0]

    deleted_id, del_id_ctrl = await _dispatch("/session delete abc")
    assert del_id_ctrl.deleted_sessions == ["abc"]
    assert deleted_id.state_changed is True
    assert "deleted:abc" in del_id_ctrl.system_messages[0]

    invalid, invalid_controller = await _dispatch("/session wat")
    assert invalid.is_error is True
    assert "用法" in invalid_controller.system_messages[0]


async def test_memory_permission_status_skills_hooks_commands(tmp_path):
    _result, controller = await _dispatch("/memory")
    assert controller.system_messages == ["MEMORY"]

    _result, controller = await _dispatch("/permission")
    assert controller.system_messages == ["PERMISSIONS"]

    switched, switched_controller = await _dispatch("/permission plan")
    assert switched_controller.mode == "plan"
    assert switched.state_changed is True

    invalid, invalid_controller = await _dispatch("/permission strict")
    assert invalid.is_error is True
    assert "可用权限模式" in invalid_controller.system_messages[0]

    _result, controller = await _dispatch("/status")
    assert controller.system_messages == ["STATUS"]

    loader = SkillLoader(
        tmp_path,
        user_skills_dir=tmp_path / "user-skills",
        project_skills_dir=tmp_path / "project-skills",
    )
    executor = FakeSkillExecutor()
    _result, controller = await _dispatch(
        "/skills",
        skill_loader=loader,
        skill_executor=executor,
    )
    assert "summarize-learnings" in controller.system_messages[0]

    reloaded, reload_controller = await _dispatch("/skills reload")
    assert "skills reloaded" in reload_controller.system_messages[0]
    assert reloaded.state_changed is True

    engine = HookEngine(
        load_hooks(
            [
                {
                    "id": "demo",
                    "event": "turn_start",
                    "action": {"type": "prompt", "message": "m"},
                }
            ]
        )
    )
    _result, controller = await _dispatch("/hooks", hook_engine=engine)
    assert "demo" in controller.system_messages[0]

    _result, controller = await _dispatch("/hooks reload")
    assert "hooks reloaded" in controller.system_messages[0]


async def test_mcp_command_status_reload_and_invalid_argument():
    _result, controller = await _dispatch("/mcp")
    assert controller.system_messages == ["MCP STATUS"]

    reloaded, reload_controller = await _dispatch("/mcp reload")
    assert "MCP RELOADED" in reload_controller.system_messages[0]
    assert reloaded.state_changed is True

    invalid, invalid_controller = await _dispatch("/mcp bad")
    assert invalid.is_error is True
    assert "用法" in invalid_controller.system_messages[0]


async def test_tasks_command_list_cancel_and_validation():
    _result, controller = await _dispatch("/tasks")
    assert controller.system_messages == ["TASKS"]

    cancelled, cancel_controller = await _dispatch("/tasks cancel task-1")
    assert cancel_controller.cancelled_tasks == ["task-1"]
    assert cancel_controller.system_messages == ["cancelled:task-1"]
    assert cancelled.is_error is False

    for text in ("/tasks cancel", "/tasks unknown"):
        result, ctrl = await _dispatch(text)
        assert result.is_error is True
        assert "用法" in ctrl.system_messages[0]


async def test_worktree_command_list_create_remove_and_validation():
    _result, controller = await _dispatch("/worktree")
    assert controller.system_messages == ["WORKTREES"]

    _result, alias_controller = await _dispatch("/wt list")
    assert alias_controller.system_messages == ["WORKTREES"]

    created, create_controller = await _dispatch(
        "/worktree create feat/demo"
    )
    assert create_controller.worktree_calls == [("create", "feat/demo")]
    assert created.state_changed is True
    assert create_controller.system_messages == ["WT:create:feat/demo"]

    removed, remove_controller = await _dispatch(
        "/worktree remove feat/demo --force"
    )
    assert remove_controller.worktree_calls == [
        ("remove", "feat/demo --force")
    ]
    assert removed.state_changed is True

    for text in (
        "/worktree create",
        "/worktree remove",
        "/worktree remove a b",
        "/worktree wat",
    ):
        result, ctrl = await _dispatch(text)
        assert result.is_error is True
        assert "用法" in ctrl.system_messages[0]


async def test_unknown_and_empty_command_errors():
    unknown, controller = await _dispatch("/nope")
    assert unknown.is_error is True
    assert "未知命令" in controller.system_messages[0]

    empty, empty_controller = await _dispatch("/")
    assert empty.is_error is False
    assert "/help" in empty_controller.system_messages[0]

    not_command = await dispatch_command(
        "普通消息",
        _registry(),
        FakeController(),
    )
    assert not_command.handled is False


async def test_handler_exception_is_reported_not_raised():
    registry = _registry()

    async def boom(ctx) -> None:
        raise RuntimeError("handler boom")

    registry.register(
        Command(
            name="boom",
            description="异常命令",
            type=CommandType.LOCAL,
            handler=boom,
        )
    )
    result, controller = await _dispatch("/boom", registry=registry)
    assert result.is_error is True
    assert "执行失败" in controller.system_messages[0]


# ---------------------------------------------------------------------------
# Skill 短命令
# ---------------------------------------------------------------------------


def test_register_skill_commands_skips_builtin_collision(tmp_path):
    user_dir = tmp_path / "user-skills"
    _write(
        user_dir / "help.md",
        "---\nname: help\ndescription: 冲突\n---\n\nBODY\n",
    )
    _write(
        user_dir / "demo.md",
        "---\nname: demo\ndescription: 演示\n---\n\nBODY\n",
    )
    loader = SkillLoader(tmp_path, user_skills_dir=user_dir)
    registry = _registry()

    skipped = register_skill_commands(registry, loader)

    assert "help" in skipped
    assert registry.find("help").source == "builtin"
    assert registry.find("demo").source == "skill"


async def test_skill_command_inline_activates_and_prompts(tmp_path):
    user_dir = tmp_path / "user-skills"
    _write(
        user_dir / "inline-demo.md",
        "---\n"
        "name: inline-demo\n"
        "description: 内联技能\n"
        "mode: inline\n"
        "---\n\n执行 $ARGUMENTS\n",
    )
    loader = SkillLoader(tmp_path, user_skills_dir=user_dir)
    executor = FakeSkillExecutor()
    registry = _registry()
    register_skill_commands(registry, loader)

    result, controller = await _dispatch(
        "/inline-demo 任务A",
        registry=registry,
        skill_loader=loader,
        skill_executor=executor,
    )

    assert result.prompt_started is True
    assert "inline-demo" in executor.active_skills
    assert controller.sent == ["任务A"]


async def test_skill_command_fork_routes_to_controller(tmp_path):
    user_dir = tmp_path / "user-skills"
    _write(
        user_dir / "fork-demo.md",
        "---\n"
        "name: fork-demo\n"
        "description: 隔离技能\n"
        "mode: fork\n"
        "---\n\n审查 $ARGUMENTS\n",
    )
    loader = SkillLoader(tmp_path, user_skills_dir=user_dir)
    registry = _registry()
    register_skill_commands(registry, loader)

    result, controller = await _dispatch(
        "/fork-demo core",
        registry=registry,
        skill_loader=loader,
        skill_executor=FakeSkillExecutor(),
    )

    assert result.fork_result == "FORK:fork-demo:core"
    assert result.prompt_started is False
    assert "FORK:fork-demo:core" in controller.system_messages[0]

"""内置斜杠命令、Skill 短命令与统一分发入口。"""

from __future__ import annotations

from typing import Any

from assistant.core.commands.parser import parse_command
from assistant.core.commands.registry import (
    Command,
    CommandContext,
    CommandController,
    CommandError,
    CommandRegistry,
    CommandResult,
    CommandType,
)
from assistant.core.permissions.modes import PermissionMode
from assistant.core.skills.loader import SkillLoader

PERMISSION_MODES = tuple(mode.value for mode in PermissionMode)
_SOURCE_LABELS = {
    "builtin": "内置命令",
    "skill": "Skill 命令",
    "user": "自定义命令",
}


async def _help(ctx: CommandContext) -> None:
    if ctx.args:
        name = ctx.args.strip().lstrip("/").lower()
        command = ctx.registry.find(name)
        if command is None:
            raise CommandError(
                f"未知命令: /{name}，输入 /help 查看所有可用命令"
            )
        lines = [
            f"/{command.name}",
            f"说明: {command.description}",
            f"用法: {command.usage or f'/{command.name}'}",
            f"类型: {command.type.value}  来源: {command.source}",
        ]
        if command.aliases:
            lines.append(
                "别名: " + ", ".join(f"/{alias}" for alias in command.aliases)
            )
        if command.arg_prompt:
            lines.append(f"参数提示: {command.arg_prompt}")
        await ctx.controller.emit_system_message("\n".join(lines))
        return

    lines: list[str] = []
    for source in ("builtin", "skill", "user"):
        commands = [
            command
            for command in ctx.registry.list_commands()
            if command.source == source
        ]
        if not commands:
            continue
        lines.append(f"## {_SOURCE_LABELS[source]}")
        for command in commands:
            lines.append(f"/{command.name} — {command.description}")
    if not lines:
        lines.append("暂无可用命令")
    await ctx.controller.emit_system_message("\n".join(lines))


async def _plan(ctx: CommandContext) -> None:
    await ctx.controller.set_mode("plan")
    ctx.controller.mark_state_changed()
    await ctx.controller.emit_system_message("已切换到计划（只读）模式。")
    if ctx.args:
        await ctx.controller.send_user_message(ctx.args)


async def _do(ctx: CommandContext) -> None:
    await ctx.controller.set_mode("default")
    ctx.controller.mark_state_changed()
    await ctx.controller.emit_system_message("已切换回执行模式。")
    if ctx.args:
        await ctx.controller.send_user_message(ctx.args)


async def _compact(ctx: CommandContext) -> None:
    message = await ctx.controller.compact_context(focus=ctx.args)
    ctx.controller.mark_state_changed()
    await ctx.controller.emit_system_message(message)


async def _clear(ctx: CommandContext) -> None:
    await ctx.controller.clear_session()
    ctx.controller.mark_state_changed()
    await ctx.controller.emit_system_message("已清空当前会话。")


async def _session(ctx: CommandContext) -> None:
    args = ctx.args.strip()
    lowered = args.lower()

    if not args or lowered == "list":
        await ctx.controller.emit_system_message(
            await ctx.controller.list_sessions_text()
        )
        return

    if lowered == "new":
        session_id = await ctx.controller.create_new_session()
        ctx.controller.mark_state_changed()
        await ctx.controller.emit_system_message(
            f"已新建会话: {session_id}"
        )
        return

    if lowered.startswith("load "):
        session_id = args.split(maxsplit=1)[1].strip()
        if not session_id:
            raise CommandError("用法: /session load <session_id>")
        message = await ctx.controller.load_session_by_id(session_id)
        ctx.controller.mark_state_changed()
        await ctx.controller.emit_system_message(message)
        return

    if lowered == "delete" or lowered.startswith("delete "):
        parts = args.split(maxsplit=1)
        session_id = parts[1].strip() if len(parts) > 1 else ""
        message = await ctx.controller.delete_session_by_id(session_id)
        ctx.controller.mark_state_changed()
        await ctx.controller.emit_system_message(message)
        return

    raise CommandError(
        "用法: /session [list|new|load <session_id>|delete [session_id]]"
    )


async def _memory(ctx: CommandContext) -> None:
    await ctx.controller.emit_system_message(
        await ctx.controller.get_memory_text()
    )


async def _permission(ctx: CommandContext) -> None:
    mode = ctx.args.strip().lower()
    if not mode:
        await ctx.controller.emit_system_message(
            await ctx.controller.get_permissions_text()
        )
        return
    if mode not in PERMISSION_MODES:
        raise CommandError(
            "可用权限模式: " + ", ".join(PERMISSION_MODES)
        )
    await ctx.controller.set_mode(mode)  # type: ignore[arg-type]
    ctx.controller.mark_state_changed()
    await ctx.controller.emit_system_message(f"权限模式已切换为 {mode}。")


async def _status(ctx: CommandContext) -> None:
    await ctx.controller.emit_system_message(
        await ctx.controller.get_status_text()
    )


WORKTREE_USAGE = (
    "用法: /worktree [list|create <slug>|remove <slug> [--force]]"
)


async def _tasks(ctx: CommandContext) -> None:
    args = ctx.args.strip()
    if not args:
        await ctx.controller.emit_system_message(
            await ctx.controller.list_tasks_text()
        )
        return

    parts = args.split()
    if len(parts) == 2 and parts[0].lower() == "cancel":
        await ctx.controller.emit_system_message(
            await ctx.controller.cancel_task_by_id(parts[1])
        )
        return

    raise CommandError("用法: /tasks [cancel <task_id>]")


async def _worktree(ctx: CommandContext) -> None:
    args = ctx.args.strip()
    if not args or args.lower() == "list":
        await ctx.controller.emit_system_message(
            await ctx.controller.list_worktrees_text()
        )
        return

    action, _, remainder = args.partition(" ")
    action = action.lower()
    remainder = remainder.strip()

    if action == "create":
        if len(remainder.split()) != 1:
            raise CommandError("用法: /worktree create <slug>")
        message = await ctx.controller.manage_worktree("create", remainder)
    elif action == "remove":
        tokens = remainder.split()
        valid = (
            len(tokens) == 1
            and not tokens[0].startswith("-")
        ) or (
            len(tokens) == 2
            and not tokens[0].startswith("-")
            and tokens[1] == "--force"
        )
        if not valid:
            raise CommandError(
                "用法: /worktree remove <slug> [--force]"
            )
        message = await ctx.controller.manage_worktree("remove", remainder)
    else:
        raise CommandError(WORKTREE_USAGE)

    ctx.controller.mark_state_changed()
    await ctx.controller.emit_system_message(message)


async def _skills(ctx: CommandContext) -> None:
    action = ctx.args.strip().lower()
    if action == "reload":
        message = await ctx.controller.reload_skills()
        ctx.controller.mark_state_changed()
        await ctx.controller.emit_system_message(message)
        return
    if action:
        raise CommandError("用法: /skills [reload]")

    loader = ctx.skill_loader
    if loader is None:
        await ctx.controller.emit_system_message("当前未配置 Skill 加载器。")
        return

    active = (
        set(ctx.skill_executor.active_skills.keys())
        if ctx.skill_executor is not None
        else set()
    )
    lines = ["## 可用 Skills"]
    for skill in loader.list_skills():
        tools = ",".join(skill.allowed_tools) if skill.allowed_tools else "-"
        suffix = "  [已激活]" if skill.name in active else ""
        lines.append(
            f"- {skill.name} [{skill.mode}/{skill.context}] "
            f"tools={tools} source={skill.source}{suffix}"
        )
    if active:
        lines.append("\n已激活: " + ", ".join(sorted(active)))
    await ctx.controller.emit_system_message("\n".join(lines))


async def _hooks(ctx: CommandContext) -> None:
    action = ctx.args.strip().lower()
    if action == "reload":
        message = await ctx.controller.reload_hooks()
        ctx.controller.mark_state_changed()
        await ctx.controller.emit_system_message(message)
        return
    if action:
        raise CommandError("用法: /hooks [reload]")

    engine = ctx.hook_engine
    if engine is None or not engine.hooks:
        await ctx.controller.emit_system_message("当前没有已加载的 Hook。")
        return

    lines = ["## 已加载 Hooks"]
    for hook in engine.hooks:
        flags = []
        if hook.reject:
            flags.append("reject")
        if hook.once:
            flags.append("once")
        if hook.async_exec:
            flags.append("async")
        suffix = f" [{'/'.join(flags)}]" if flags else ""
        lines.append(
            f"- {hook.id} [{hook.event}] action={hook.action.type}{suffix}"
        )
    await ctx.controller.emit_system_message("\n".join(lines))


async def _mcp(ctx: CommandContext) -> None:
    action = ctx.args.strip().lower()
    if not action:
        await ctx.controller.emit_system_message(
            await ctx.controller.get_mcp_text()
        )
        return
    if action == "reload":
        message = await ctx.controller.reload_mcp()
        ctx.controller.mark_state_changed()
        await ctx.controller.emit_system_message(message)
        return
    raise CommandError("用法: /mcp [reload]")


BUILTIN_COMMANDS: tuple[Command, ...] = (
    Command(
        name="help",
        description="列出所有可用命令，或查看某个命令的详细用法。",
        type=CommandType.LOCAL,
        handler=_help,
        aliases=("?", "h"),
        usage="/help [command]",
    ),
    Command(
        name="plan",
        description="切换到只读计划模式；可附带任务描述直接规划。",
        type=CommandType.LOCAL_UI,
        handler=_plan,
        usage="/plan [task]",
    ),
    Command(
        name="do",
        description="切回默认执行模式；可附带任务描述直接执行。",
        type=CommandType.LOCAL_UI,
        handler=_do,
        aliases=("default",),
        usage="/do [task]",
    ),
    Command(
        name="compact",
        description="手动压缩上下文，保留近期原文与恢复快照。",
        type=CommandType.LOCAL_UI,
        handler=_compact,
        usage="/compact [focus]",
    ),
    Command(
        name="clear",
        description="清空当前会话历史、激活 Skill、会话放行与压缩状态。",
        type=CommandType.LOCAL_UI,
        handler=_clear,
    ),
    Command(
        name="session",
        description="列出、新建、加载或删除历史会话。",
        type=CommandType.LOCAL_UI,
        handler=_session,
        aliases=("sessions",),
        usage="/session [list|new|load <id>|delete [id]]",
    ),
    Command(
        name="memory",
        description="查看当前自动记忆条目与索引摘要。",
        type=CommandType.LOCAL,
        handler=_memory,
        aliases=("mem",),
    ),
    Command(
        name="permission",
        description="查看或切换权限模式。",
        type=CommandType.LOCAL_UI,
        handler=_permission,
        aliases=("perm", "mode"),
        usage="/permission [plan|default|accept_edits|bypass]",
    ),
    Command(
        name="status",
        description="查看会话、模型、权限、上下文与用量状态。",
        type=CommandType.LOCAL,
        handler=_status,
    ),
    Command(
        name="tasks",
        description="列出后台 SubAgent 任务与最近 Trace；cancel 取消指定任务。",
        type=CommandType.LOCAL,
        handler=_tasks,
        usage="/tasks [cancel <task_id>]",
    ),
    Command(
        name="worktree",
        description="列出、创建或移除受管 Git Worktree。",
        type=CommandType.LOCAL,
        handler=_worktree,
        aliases=("wt",),
        usage=(
            "/worktree [list|create <slug>|remove <slug> [--force]]"
        ),
    ),
    Command(
        name="skills",
        description="列出可用 Skill 与激活状态；reload 热重载。",
        type=CommandType.LOCAL,
        handler=_skills,
        aliases=("skill",),
        usage="/skills [reload]",
    ),
    Command(
        name="hooks",
        description="列出已加载 Hook；reload 重新加载三层 YAML。",
        type=CommandType.LOCAL,
        handler=_hooks,
        aliases=("hook",),
        usage="/hooks [reload]",
    ),
    Command(
        name="mcp",
        description="查看 MCP Server 脱敏状态与延迟工具数量；reload 重连。",
        type=CommandType.LOCAL,
        handler=_mcp,
        usage="/mcp [reload]",
    ),
)


def register_builtin_commands(registry: CommandRegistry) -> None:
    for command in BUILTIN_COMMANDS:
        registry.register(command)


def _make_skill_handler(skill_name: str):
    async def handler(ctx: CommandContext) -> None:
        if ctx.skill_loader is None:
            raise CommandError("当前未配置 Skill 加载器")
        skill = ctx.skill_loader.get(skill_name)
        if skill is None:
            raise CommandError(f"Skill 不存在或已被移除: {skill_name}")

        if skill.mode == "fork":
            output = await ctx.controller.run_fork_skill(skill, ctx.args)
            await ctx.controller.emit_system_message(output)
            return

        if ctx.skill_executor is None:
            raise CommandError("当前未配置 Skill 执行器")
        ctx.skill_executor.execute_inline(skill, ctx.args)
        prompt = ctx.args.strip() or (
            f"请按已激活的 Skill `{skill.name}` 的 SOP 执行。"
        )
        await ctx.controller.send_user_message(prompt)

    return handler


def register_skill_commands(
    registry: CommandRegistry,
    skill_loader: SkillLoader,
) -> list[str]:
    commands = [
        Command(
            name=skill.name,
            description=skill.description,
            type=CommandType.PROMPT,
            handler=_make_skill_handler(skill.name),
            usage=f"/{skill.name} [args]",
            arg_prompt="输入 Skill 参数（可选）",
            source="skill",
        )
        for skill in skill_loader.list_skills()
    ]
    return registry.replace_by_source("skill", commands)


def _sync_result(
    result: CommandResult,
    controller: CommandController,
) -> CommandResult:
    result.system_messages = list(
        getattr(controller, "system_messages", []) or []
    )
    result.state_changed = bool(
        getattr(controller, "state_changed", False)
    )
    result.prompt_started = bool(
        getattr(controller, "prompt_started", False)
    )
    result.dispatched_prompt = str(
        getattr(controller, "dispatched_prompt", "") or ""
    )
    result.fork_result = getattr(controller, "fork_result", None)
    return result


async def dispatch_command(
    text: str,
    registry: CommandRegistry,
    controller: CommandController,
    *,
    skill_loader: SkillLoader | None = None,
    skill_executor: Any | None = None,
    hook_engine: Any | None = None,
) -> CommandResult:
    """统一斜杠命令入口；非命令输入返回 handled=False。"""
    name, args, is_command = parse_command(text)
    if not is_command:
        return CommandResult(handled=False)

    result = CommandResult(command_name=name)
    if not name:
        await controller.emit_system_message(
            "请输入 /help 查看所有可用命令"
        )
        return _sync_result(result, controller)

    command = registry.find(name)
    if command is None:
        result.is_error = True
        await controller.emit_system_message(
            f"未知命令: /{name}，输入 /help 查看所有可用命令"
        )
        return _sync_result(result, controller)

    result.command_name = command.name
    context = CommandContext(
        args=args,
        registry=registry,
        controller=controller,
        skill_loader=skill_loader,
        skill_executor=skill_executor,
        hook_engine=hook_engine,
    )
    try:
        if command.handler is not None:
            await command.handler(context)
    except CommandError as exc:
        result.is_error = True
        await controller.emit_system_message(str(exc))
    except Exception as exc:  # noqa: BLE001 - 命令失败不能击穿服务
        result.is_error = True
        await controller.emit_system_message(
            f"命令 /{command.name} 执行失败: {exc}"
        )
    return _sync_result(result, controller)

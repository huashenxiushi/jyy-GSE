"""load_skill 内置工具：按需热加载 Skill 完整 SOP（支持 fork 隔离执行）。"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

from pydantic import BaseModel

from assistant.core.skills.loader import SkillLoader
from assistant.core.skills.parser import SkillDef, substitute_arguments
from assistant.core.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from assistant.core.conversation import ConversationManager
    from assistant.core.skills.executor import SkillExecutor


class LoadSkillParams(BaseModel):
    name: str
    arguments: str = ""


class LoadSkillTool(Tool):
    name = "load_skill"
    description = (
        "Load the full SOP of an available skill by name. "
        "Use the optional arguments string to fill $ARGUMENTS or append a user request."
    )
    params_model = LoadSkillParams
    category = "read"
    is_concurrency_safe = False

    def __init__(
        self,
        skill_loader: SkillLoader,
        on_activate: Callable[[str, str], None] | None = None,
        work_dir=None,
        on_activate_skill: Callable[[SkillDef, str], None] | None = None,
        skill_executor: "SkillExecutor | None" = None,
        conversation_getter: (
            Callable[[], "ConversationManager | None"] | None
        ) = None,
    ) -> None:
        super().__init__(work_dir)
        self.skill_loader = skill_loader
        self.on_activate = on_activate
        self.on_activate_skill = on_activate_skill
        self.skill_executor = skill_executor
        self.conversation_getter = conversation_getter

    async def execute(self, params: BaseModel) -> ToolResult:
        params = cast(LoadSkillParams, params)
        skill = self.skill_loader.get(params.name)
        if skill is None:
            available = ", ".join(
                name for name, _description in self.skill_loader.get_catalog()
            )
            return ToolResult(
                output=(
                    f"Error: skill '{params.name}' not found. "
                    f"Available skills: {available or '(none)'}"
                ),
                is_error=True,
            )

        if skill.mode == "fork" and self.skill_executor is not None:
            conversation = (
                self.conversation_getter()
                if self.conversation_getter is not None
                else None
            )
            result = await self.skill_executor.execute_fork(
                skill,
                params.arguments,
                conversation=conversation,
            )
            return ToolResult(
                output=(
                    f"[Skill '{skill.name}' fork result]\n\n"
                    f"{result.output}"
                ),
                is_error=result.is_error,
            )

        rendered = substitute_arguments(skill.prompt_body, params.arguments)
        if self.on_activate_skill is not None:
            self.on_activate_skill(skill, rendered)
        if self.on_activate is not None:
            self.on_activate(skill.name, rendered)

        output = rendered
        if skill.is_directory and skill.source_path is not None:
            output += f"\n\n[Skill directory: {skill.source_path.parent}]"
        return ToolResult(output=output)

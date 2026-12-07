"""Skill 双执行模式引擎：inline 激活与 fork 隔离执行。"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal

from assistant.core.conversation import ConversationManager, Message
from assistant.core.events import (
    AgentError,
    AgentLoopComplete,
    AgentPermissionRequest,
    AgentTextDelta,
    AgentToolCallStart,
    AgentToolUse,
    AgentTurnComplete,
    ApprovalDecision,
)
from assistant.core.hooks.engine import HookEngine
from assistant.core.permissions.checker import PermissionChecker
from assistant.core.skills.parser import SkillDef, substitute_arguments
from assistant.core.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from assistant.core.client import LLMClient
    from assistant.core.context import RecoveryState

logger = logging.getLogger(__name__)

FORK_RECENT_COUNT = 5
FORK_DEFAULT_MAX_ITERATIONS = 15
FORK_SUMMARY_SNIPPET_CHARS = 300
FORK_SUMMARY_MAX_CHARS = 6_000
FORK_BRIDGE_ACK = "收到，请继续说明具体任务。"
_FORK_DENY_FEEDBACK = (
    "隔离执行（fork）模式不支持交互审批，请改用只读工具或在结论中建议用户执行"
)


@dataclass(frozen=True)
class SkillForkResult:
    skill_name: str
    output: str
    total_turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    is_error: bool = False


class SkillExecutor:
    """统一执行 inline / fork 两种 Skill 模式。"""

    def __init__(
        self,
        client_getter: Callable[[], "LLMClient"],
        protocol_getter: Callable[[], Literal["openai", "anthropic"]],
        registry: ToolRegistry,
        work_dir: Path,
        active_skills: dict[str, str],
        active_skill_tools: dict[str, tuple[str, ...]] | None = None,
        permission_checker: PermissionChecker | None = None,
        recovery_state_getter: Callable[[], "RecoveryState | None"] | None = None,
        hook_engine: HookEngine | None = None,
        client_resolver: (
            Callable[
                [str],
                tuple[
                    "LLMClient",
                    Literal["openai", "anthropic"],
                    bool,
                ]
                | None,
            ]
            | None
        ) = None,
        context_window_getter: Callable[[], int] | None = None,
    ) -> None:
        self.client_getter = client_getter
        self.protocol_getter = protocol_getter
        self.registry = registry
        self.work_dir = Path(work_dir)
        self.active_skills = active_skills
        self.active_skill_tools = (
            active_skill_tools
            if active_skill_tools is not None
            else {}
        )
        self.permission_checker = permission_checker
        self.recovery_state_getter = recovery_state_getter
        self.hook_engine = hook_engine
        self.client_resolver = client_resolver
        self.context_window_getter = context_window_getter

    def _recovery_state(self) -> "RecoveryState | None":
        if self.recovery_state_getter is None:
            return None
        return self.recovery_state_getter()

    def execute_inline(self, skill: SkillDef, args: str) -> str:
        """inline 模式：渲染 SOP 并激活到主 Agent 上下文。"""
        rendered = substitute_arguments(skill.prompt_body, args)
        self.active_skills[skill.name] = rendered
        self.active_skill_tools[skill.name] = skill.allowed_tools
        recovery = self._recovery_state()
        if recovery is not None:
            recovery.record_skill_invocation(skill.name, rendered)
        return rendered

    def _build_full_context(
        self,
        conversation: ConversationManager | None,
    ) -> str:
        if conversation is None:
            return ""
        messages = [
            message
            for message in conversation.get_messages()
            if message.content.strip() and not message.tool_results
        ]
        if not messages:
            return ""
        lines: list[str] = []
        used = 0
        for message in messages:
            prefix = "User" if message.role == "user" else "Assistant"
            text = message.content.strip()
            if len(text) > FORK_SUMMARY_SNIPPET_CHARS:
                text = text[:FORK_SUMMARY_SNIPPET_CHARS] + "..."
            line = f"{prefix}: {text}"
            if used + len(line) + 2 > FORK_SUMMARY_MAX_CHARS:
                break
            lines.append(line)
            used += len(line) + 2
        if not lines:
            return ""
        return "## Previous Conversation Summary\n\n" + "\n\n".join(lines)

    def _build_recent_messages(
        self,
        conversation: ConversationManager | None,
    ) -> list[Message]:
        if conversation is None:
            return []
        source = [
            Message(role=message.role, content=message.content.strip())
            for message in conversation.get_messages()
            if message.content.strip() and not message.tool_results
        ][-FORK_RECENT_COUNT:]
        while source and source[0].role == "assistant":
            source.pop(0)

        merged: list[Message] = []
        for message in source:
            if merged and merged[-1].role == message.role:
                merged[-1] = Message(
                    role=message.role,
                    content=f"{merged[-1].content}\n\n{message.content}",
                )
            else:
                merged.append(message)
        return merged

    def build_fork_messages(
        self,
        skill: SkillDef,
        rendered: str,
        conversation: ConversationManager | None,
    ) -> list[Message]:
        """构造严格满足协议的角色交替隔离历史。"""
        if skill.context == "none":
            return [Message(role="user", content=rendered)]

        if skill.context == "full":
            summary = self._build_full_context(conversation)
            content = (
                f"{summary}\n\n---\n\n{rendered}" if summary else rendered
            )
            return [Message(role="user", content=content)]

        recent = self._build_recent_messages(conversation)
        if not recent:
            return [Message(role="user", content=rendered)]
        if recent[-1].role == "user":
            recent.append(
                Message(role="assistant", content=FORK_BRIDGE_ACK)
            )
        recent.append(Message(role="user", content=rendered))
        return recent

    def _build_fork_registry(self, skill: SkillDef) -> ToolRegistry:
        fork_registry = ToolRegistry()
        for tool in self.registry.list_tools():
            if tool.name == "load_skill":
                # 永不给 fork 提供 load_skill，防止 Skill 递归自调用死循环。
                continue
            if skill.allowed_tools and tool.name not in skill.allowed_tools:
                continue
            fork_registry.register(tool)
        return fork_registry

    def _clone_permission_checker(self) -> PermissionChecker | None:
        parent = self.permission_checker
        if parent is None:
            return None
        clone = PermissionChecker(
            sandbox=parent.sandbox,
            rule_engine=parent.rule_engine,
            mode=parent.mode,
            detector=parent.detector,
        )
        for item in parent.session_allows:
            clone.add_session_allow(
                item["tool_name"],
                item["pattern"],
            )
        return clone

    def _resolve_client(
        self,
    ) -> tuple["LLMClient", Literal["openai", "anthropic"], bool]:
        client = self.client_getter()
        protocol = self.protocol_getter()
        return client, protocol, False

    async def execute_fork(
        self,
        skill: SkillDef,
        args: str,
        conversation: ConversationManager | None = None,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> SkillForkResult:
        """在隔离 Agent 中执行 Skill，只返回最终摘要。"""
        from assistant.core.agent import Agent

        rendered = substitute_arguments(skill.prompt_body, args)

        fork_conversation = ConversationManager()
        for message in self.build_fork_messages(skill, rendered, conversation):
            if message.role == "user":
                fork_conversation.add_user_message(message.content)
            else:
                fork_conversation.add_assistant_message(message.content)

        fork_registry = self._build_fork_registry(skill)
        fork_checker = self._clone_permission_checker()
        fork_hooks = (
            self.hook_engine.fork_isolated()
            if self.hook_engine is not None
            else None
        )

        client, protocol, close_client = self._resolve_client()
        if skill.model and self.client_resolver is not None:
            try:
                resolved = self.client_resolver(skill.model)
            except Exception as exc:  # noqa: BLE001 - 模型解析失败回退
                logger.warning(
                    "Skill '%s' model '%s' 解析失败，回退主模型: %s",
                    skill.name,
                    skill.model,
                    exc,
                )
                resolved = None
            if resolved is not None:
                client, protocol, close_client = resolved
        elif skill.model:
            logger.warning(
                "Skill '%s' 指定 model=%s 但未提供服务商解析器，使用主模型",
                skill.name,
                skill.model,
            )

        total_turns = 0
        total_in = 0
        total_out = 0
        final_text = ""
        current_parts: list[str] = []
        errors: list[str] = []

        try:
            agent = Agent(
                client=client,
                registry=fork_registry,
                protocol=protocol,
                max_iterations=FORK_DEFAULT_MAX_ITERATIONS,
                work_dir=self.work_dir,
                permission_checker=fork_checker,
                use_structured_prompt=True,
                context_window=(
                    self.context_window_getter()
                    if self.context_window_getter is not None
                    else 128_000
                ),
                enable_context_compression=False,
                hook_engine=fork_hooks,
                active_skills={},
                active_skill_tools={},
            )

            async for event in agent.run(
                fork_conversation,
                cancel_event=cancel_event,
            ):
                if isinstance(event, AgentPermissionRequest):
                    if not event.future.done():
                        event.future.set_result(
                            ApprovalDecision(
                                action="deny",
                                feedback=_FORK_DENY_FEEDBACK,
                            )
                        )
                elif isinstance(event, AgentTextDelta):
                    current_parts.append(event.text)
                elif isinstance(event, (AgentToolCallStart, AgentToolUse)):
                    # 工具轮正文不是最终结论。
                    current_parts.clear()
                    final_text = ""
                elif isinstance(event, AgentTurnComplete):
                    total_turns = event.turn
                    total_in += event.input_tokens
                    total_out += event.output_tokens
                    candidate = "".join(current_parts).strip()
                    if candidate:
                        final_text = candidate
                    current_parts = []
                elif isinstance(event, AgentError):
                    errors.append(event.message)
                elif isinstance(event, AgentLoopComplete):
                    total_turns = event.total_turns or total_turns
        finally:
            if fork_hooks is not None:
                await fork_hooks.aclose()
            if close_client:
                await client.aclose()

        if not final_text:
            for message in reversed(fork_conversation.get_messages()):
                if message.role == "assistant" and message.content.strip():
                    final_text = message.content.strip()
                    break

        output = final_text or "(no output)"
        if errors:
            output = f"{output}\n\n[Error: {'; '.join(errors)}]"

        return SkillForkResult(
            skill_name=skill.name,
            output=output,
            total_turns=total_turns,
            input_tokens=total_in,
            output_tokens=total_out,
            is_error=bool(errors),
        )

"""Hook 生命周期引擎：条件匹配、once 去重、同步/后台执行与拦截。"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from pathlib import Path

from assistant.core.hooks.executors import (
    HookAgentRunner,
    execute_action,
)
from assistant.core.hooks.models import (
    Hook,
    HookContext,
    HookNotification,
    ToolRejectedError,
)

logger = logging.getLogger(__name__)


class HookEngine:
    """管理一组 Hook 并驱动其生命周期执行。"""

    def __init__(
        self,
        hooks: list[Hook] | None = None,
        work_dir: Path | None = None,
        *,
        agent_runner: HookAgentRunner | None = None,
    ) -> None:
        self.hooks: list[Hook] = list(hooks or ())
        self.work_dir = work_dir
        self.agent_runner = agent_runner
        self._prompt_messages: list[str] = []
        self._notifications: list[HookNotification] = []
        self._background_tasks: set[asyncio.Task[None]] = set()

    def has_pre_tool_hooks(self) -> bool:
        """是否存在尚未因 once 失效的 pre_tool_use Hook。"""
        return any(
            hook.event == "pre_tool_use" and hook.should_run()
            for hook in self.hooks
        )

    def find_matching_hooks(
        self,
        event: str,
        ctx: HookContext,
    ) -> list[Hook]:
        matched: list[Hook] = []
        for hook in self.hooks:
            if hook.event != event or not hook.should_run():
                continue
            if hook.condition is not None:
                try:
                    if not hook.condition.evaluate(ctx):
                        continue
                except Exception as exc:  # noqa: BLE001 - 条件异常不阻断
                    logger.warning(
                        "Hook '%s' 条件求值失败: %s", hook.id, exc
                    )
                    continue
            matched.append(hook)
        return matched

    def _record(self, notification: HookNotification) -> HookNotification:
        self._notifications.append(notification)
        return notification

    async def _run_single(
        self,
        hook: Hook,
        ctx: HookContext,
    ) -> HookNotification:
        try:
            result = await execute_action(
                hook.action,
                ctx,
                agent_runner=self.agent_runner,
            )
            if hook.action.type == "prompt" and result.success:
                self._prompt_messages.append(result.output)
            if not result.success:
                logger.warning(
                    "Hook '%s' 执行失败: %s", hook.id, result.output
                )
            return self._record(
                HookNotification(
                    hook_id=hook.id,
                    event=hook.event,
                    output=result.output,
                    success=result.success,
                )
            )
        except Exception as exc:  # noqa: BLE001 - Hook 失败绝不外抛
            logger.warning("Hook '%s' 执行异常: %s", hook.id, exc)
            return self._record(
                HookNotification(
                    hook_id=hook.id,
                    event=hook.event,
                    output=str(exc),
                    success=False,
                )
            )

    def _spawn_background(self, hook: Hook, ctx: HookContext) -> None:
        task = asyncio.create_task(self._run_single(hook, ctx))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def run_hooks(
        self,
        event: str,
        ctx: HookContext,
    ) -> list[HookNotification]:
        """执行命中的 Hook；异步动作托管后台，自身异常不中断主流程。"""
        matched = self.find_matching_hooks(event, ctx)
        results: list[HookNotification] = []
        for hook in matched:
            hook.mark_executed()
            if hook.async_exec:
                self._spawn_background(hook, ctx)
                continue
            results.append(await self._run_single(hook, ctx))
        return results

    async def run_pre_tool_hooks(
        self,
        ctx: HookContext,
    ) -> tuple[ToolRejectedError | None, list[HookNotification]]:
        """顺序执行 pre_tool_use Hook，返回首个拦截与全部通知。"""
        matched = self.find_matching_hooks("pre_tool_use", ctx)
        notifications: list[HookNotification] = []

        for hook in matched:
            hook.mark_executed()
            try:
                result = await execute_action(
                    hook.action,
                    ctx,
                    agent_runner=self.agent_runner,
                )
            except Exception as exc:  # noqa: BLE001 - Hook 失败绝不外抛
                logger.warning("Hook '%s' 执行异常: %s", hook.id, exc)
                notifications.append(
                    self._record(
                        HookNotification(
                            hook_id=hook.id,
                            event="pre_tool_use",
                            output=str(exc),
                            success=False,
                        )
                    )
                )
                continue

            reject = False
            if hook.reject:
                if hook.action.type == "prompt":
                    reject = True
                elif not result.success:
                    reject = True

            notification = self._record(
                HookNotification(
                    hook_id=hook.id,
                    event="pre_tool_use",
                    output=result.output,
                    success=result.success,
                    rejected=reject,
                )
            )
            notifications.append(notification)

            if reject:
                reason = result.output or (
                    f"Hook '{hook.id}' rejected tool execution"
                )
                return (
                    ToolRejectedError(
                        tool=ctx.tool_name,
                        reason=reason,
                        hook_id=hook.id,
                    ),
                    notifications,
                )

            if hook.action.type == "prompt" and result.success:
                self._prompt_messages.append(result.output)

        return None, notifications

    def consume_prompt_messages(self) -> list[str]:
        messages = list(self._prompt_messages)
        self._prompt_messages.clear()
        return messages

    def drain_notifications(self) -> list[HookNotification]:
        notifications = list(self._notifications)
        self._notifications.clear()
        return notifications

    def fork_isolated(self) -> "HookEngine":
        """为 fork 子 Agent 构造隔离副本，不共享 executed 与消息队列。"""
        return HookEngine(
            hooks=[replace(hook, executed=False) for hook in self.hooks],
            work_dir=self.work_dir,
            agent_runner=None,
        )

    async def aclose(self) -> None:
        """取消并等待所有仍在运行的后台 Hook 任务。"""
        tasks = list(self._background_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._background_tasks.clear()

"""SubAgent 后台任务管理与完成通知队列。"""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

TaskStatus = Literal["running", "completed", "failed", "cancelled"]


@dataclass
class BackgroundTask:
    task_id: str
    agent_id: str
    trace_id: str
    agent_type: str
    description: str
    status: TaskStatus = "running"
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    output: str = ""
    error: str = ""
    worktree_path: str = ""
    worktree_branch: str = ""
    worktree_slug: str = ""
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    _asyncio_task: asyncio.Task[None] | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    @property
    def elapsed(self) -> float:
        end = self.finished_at or time.time()
        return max(0.0, end - self.started_at)


@dataclass(frozen=True)
class TaskNotification:
    task_id: str
    agent_type: str
    description: str
    status: TaskStatus
    summary: str
    worktree_path: str = ""
    worktree_branch: str = ""
    elapsed: float = 0.0
    turns: int = 0


class TaskManager:
    def __init__(
        self,
        on_complete: (
            Callable[[TaskNotification], None]
            | Callable[[TaskNotification], Awaitable[None]]
            | None
        ) = None,
    ) -> None:
        self._tasks: dict[str, BackgroundTask] = {}
        self._notifications: list[TaskNotification] = []
        self._on_complete = on_complete

    def spawn(
        self,
        coro_factory: Callable[[], Awaitable[Any]],
        *,
        agent_id: str,
        trace_id: str,
        agent_type: str,
        description: str,
        cancel_event: asyncio.Event | None = None,
    ) -> BackgroundTask:
        task_id = f"task-{uuid.uuid4().hex[:12]}"
        background = BackgroundTask(
            task_id=task_id,
            agent_id=agent_id,
            trace_id=trace_id,
            agent_type=agent_type,
            description=description,
            cancel_event=cancel_event or asyncio.Event(),
        )
        self._tasks[task_id] = background

        async def _run() -> None:
            status: TaskStatus = "running"
            error = ""
            output = ""
            try:
                result = await coro_factory()
                output = getattr(result, "output", None)
                if not isinstance(output, str):
                    output = str(result)
                for attribute in (
                    "turns",
                    "input_tokens",
                    "output_tokens",
                    "worktree_path",
                    "worktree_branch",
                    "worktree_slug",
                ):
                    if hasattr(result, attribute):
                        setattr(
                            background,
                            attribute,
                            getattr(result, attribute),
                        )
                if getattr(result, "is_error", False):
                    status = "failed"
                    error = (
                        getattr(result, "error", "")
                        or "SubAgent execution failed"
                    )
                else:
                    status = "completed"
            except asyncio.CancelledError:
                status = "cancelled"
                raise
            except Exception as exc:  # noqa: BLE001 - 后台失败转通知
                status = "failed"
                error = str(exc)
            finally:
                background.status = status
                background.finished_at = time.time()
                background.output = output
                background.error = error
                notification = TaskNotification(
                    task_id=task_id,
                    agent_type=agent_type,
                    description=description,
                    status=status,
                    summary=(
                        output
                        if status == "completed"
                        else (error or output)
                    )
                    or status,
                    worktree_path=background.worktree_path,
                    worktree_branch=background.worktree_branch,
                    elapsed=background.elapsed,
                    turns=background.turns,
                )
                self._notifications.append(notification)
                if self._on_complete is not None:
                    result = self._on_complete(notification)
                    if inspect.isawaitable(result):
                        await result

        background._asyncio_task = asyncio.create_task(_run())
        return background

    def get(self, task_id: str) -> BackgroundTask | None:
        return self._tasks.get(task_id)

    def list_tasks(self) -> list[BackgroundTask]:
        return sorted(
            self._tasks.values(),
            key=lambda task: task.started_at,
        )

    def cancel(self, task_id: str) -> bool:
        task = self._tasks.get(task_id)
        if task is None or task.status != "running":
            return False
        task.cancel_event.set()
        if task._asyncio_task is not None:
            task._asyncio_task.cancel()
        return True

    def drain_notifications(self) -> list[TaskNotification]:
        notifications = list(self._notifications)
        self._notifications.clear()
        return notifications

    def active_worktree_slugs(self) -> set[str]:
        slugs: set[str] = set()
        for task in self._tasks.values():
            if task.status != "running":
                continue
            if task.worktree_slug:
                slugs.add(task.worktree_slug)
            elif task.worktree_path:
                slugs.add(Path(task.worktree_path).name)
        return slugs

    async def aclose(self) -> None:
        running = [
            task
            for task in self._tasks.values()
            if task.status == "running"
        ]
        for task in running:
            task.cancel_event.set()
            if task._asyncio_task is not None:
                task._asyncio_task.cancel()
        if running:
            await asyncio.gather(
                *(
                    task._asyncio_task
                    for task in running
                    if task._asyncio_task is not None
                ),
                return_exceptions=True,
            )

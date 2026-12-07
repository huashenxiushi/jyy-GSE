"""SubAgent 结果与后台通知的格式化。"""

from __future__ import annotations

from collections.abc import Sequence

from assistant.core.agents.task_manager import TaskNotification
from assistant.core.worktree.models import WorktreeChangeStatus

SUMMARY_LIMIT = 2000


def _truncate(text: str, limit: int = SUMMARY_LIMIT) -> str:
    value = (text or "").strip()
    if len(value) <= limit:
        return value
    return value[:limit] + "\n... [truncated]"


def format_task_notifications(
    notifications: Sequence[TaskNotification],
) -> str:
    lines: list[str] = []
    for item in notifications:
        header = (
            f"- task_id={item.task_id} "
            f"agent={item.agent_type} "
            f"status={item.status} "
            f"turns={item.turns} "
            f"elapsed={item.elapsed:.2f}s"
        )
        if item.worktree_path:
            header += f" worktree={item.worktree_path}"
        lines.append(header)
        if item.description:
            lines.append(f"  description: {item.description}")
        lines.append("  summary:")
        lines.append(_truncate(item.summary))
    return "\n".join(lines) if lines else ""


def format_subagent_result(
    result_text: str,
    *,
    worktree_path: str = "",
    worktree_branch: str = "",
    changes: WorktreeChangeStatus | None = None,
) -> str:
    parts = [result_text.strip() or "(no output)"]
    if worktree_path:
        meta = [
            "## Worktree",
            f"- path: {worktree_path}",
        ]
        if worktree_branch:
            meta.append(f"- branch: {worktree_branch}")
        if changes is not None:
            meta.append(
                "- changes: "
                f"uncommitted={changes.uncommitted_count}, "
                f"untracked={changes.untracked_count}, "
                f"commits_ahead={changes.commits_ahead}"
            )
        parts.append("\n".join(meta))
    return "\n\n".join(parts)

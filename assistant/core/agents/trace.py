"""SubAgent Trace 记录与父子追踪。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

TraceStatus = Literal["running", "completed", "failed", "cancelled"]


@dataclass
class AgentTraceRecord:
    trace_id: str
    agent_id: str
    parent_agent_id: str = ""
    agent_type: str = ""
    description: str = ""
    mode: str = ""
    status: TraceStatus = "running"
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    worktree_path: str = ""
    worktree_branch: str = ""
    error: str = ""


class TraceManager:
    def __init__(self) -> None:
        self._records: dict[str, AgentTraceRecord] = {}

    def start_record(
        self,
        *,
        trace_id: str,
        agent_id: str,
        parent_agent_id: str = "",
        agent_type: str = "",
        description: str = "",
        mode: str = "",
        worktree_path: str = "",
        worktree_branch: str = "",
    ) -> AgentTraceRecord:
        record = AgentTraceRecord(
            trace_id=trace_id,
            agent_id=agent_id,
            parent_agent_id=parent_agent_id,
            agent_type=agent_type,
            description=description,
            mode=mode,
            worktree_path=worktree_path,
            worktree_branch=worktree_branch,
        )
        self._records[agent_id] = record
        return record

    def finish_record(
        self,
        agent_id: str,
        *,
        status: TraceStatus,
        turns: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        error: str = "",
    ) -> AgentTraceRecord | None:
        record = self._records.get(agent_id)
        if record is None:
            return None
        record.status = status
        record.turns = turns
        record.input_tokens = input_tokens
        record.output_tokens = output_tokens
        record.error = error
        record.finished_at = time.time()
        return record

    def get_record(self, agent_id: str) -> AgentTraceRecord | None:
        return self._records.get(agent_id)

    def list_records(
        self,
        trace_id: str | None = None,
    ) -> list[AgentTraceRecord]:
        records = list(self._records.values())
        if trace_id is not None:
            records = [
                record
                for record in records
                if record.trace_id == trace_id
            ]
        return sorted(records, key=lambda record: record.started_at)

    def get_trace_tree(self, trace_id: str) -> list[dict]:
        records = self.list_records(trace_id)
        children: dict[str, list[AgentTraceRecord]] = {}
        roots: list[AgentTraceRecord] = []
        for record in records:
            if record.parent_agent_id:
                children.setdefault(
                    record.parent_agent_id,
                    [],
                ).append(record)
            else:
                roots.append(record)

        def build(record: AgentTraceRecord) -> dict:
            return {
                "agent_id": record.agent_id,
                "agent_type": record.agent_type,
                "status": record.status,
                "children": [
                    build(child)
                    for child in children.get(record.agent_id, [])
                ],
            }

        return [build(root) for root in roots]

    def clear(self) -> None:
        self._records.clear()

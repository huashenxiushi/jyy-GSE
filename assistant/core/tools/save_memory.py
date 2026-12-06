"""save_memory 内置工具：写入持久化记忆并维护索引。"""

from __future__ import annotations

from typing import cast

from pydantic import BaseModel

from assistant.core.memory.store import MemoryStore, MemoryType
from assistant.core.tools.base import Tool, ToolResult


class SaveMemoryParams(BaseModel):
    name: str
    memory_type: MemoryType
    description: str
    content: str


class SaveMemoryTool(Tool):
    name = "save_memory"
    description = (
        "Save a durable memory. Use type user/feedback for user-level preferences, "
        "or project/reference for project-level knowledge. The MEMORY.md index is "
        "updated automatically."
    )
    params_model = SaveMemoryParams
    category = "write"
    is_concurrency_safe = False

    def __init__(
        self,
        memory_store: MemoryStore,
        work_dir=None,
    ) -> None:
        super().__init__(work_dir)
        self.memory_store = memory_store

    async def execute(self, params: BaseModel) -> ToolResult:
        params = cast(SaveMemoryParams, params)
        try:
            entry = self.memory_store.save(
                name=params.name,
                memory_type=params.memory_type,
                description=params.description,
                content=params.content,
            )
        except (OSError, ValueError) as exc:
            return ToolResult(output=f"Error: failed to save memory: {exc}", is_error=True)

        return ToolResult(
            output=(
                f"Saved {entry.type} memory '{entry.name}' to "
                f"{entry.scope} scope: {entry.path}\n"
                "MEMORY.md index updated."
            )
        )

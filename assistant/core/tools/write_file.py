"""write_file 工具：写入 UTF-8 文本文件。"""

from __future__ import annotations

from typing import cast

from pydantic import BaseModel

from assistant.core.tools.base import Tool, ToolResult


class WriteFileParams(BaseModel):
    file_path: str
    content: str


class WriteFileTool(Tool):
    name = "write_file"
    description = (
        "Write UTF-8 text to a file, creating parent directories when needed. "
        "Overwrites the file if it already exists."
    )
    params_model = WriteFileParams
    category = "write"
    is_concurrency_safe = False

    async def execute(self, params: BaseModel) -> ToolResult:
        params = cast(WriteFileParams, params)
        path = self.resolve_path(params.file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(params.content, encoding="utf-8")
        return ToolResult(
            output=f"Successfully wrote {len(params.content)} chars to {params.file_path}"
        )

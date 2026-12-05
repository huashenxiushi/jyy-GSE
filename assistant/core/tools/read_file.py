"""read_file 工具：按行读取 UTF-8 文本文件。"""

from __future__ import annotations

from typing import cast

from pydantic import BaseModel, Field

from assistant.core.tools.base import Tool, ToolResult


class ReadFileParams(BaseModel):
    file_path: str
    start_line: int = Field(default=1, ge=1)
    limit: int = Field(default=200, ge=1, le=2000)


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "Read a UTF-8 text file and return numbered lines. "
        "Use start_line and limit to page through large files."
    )
    params_model = ReadFileParams
    category = "read"
    is_concurrency_safe = True

    async def execute(self, params: BaseModel) -> ToolResult:
        params = cast(ReadFileParams, params)
        path = self.resolve_path(params.file_path)
        if not path.is_file():
            return ToolResult(output=f"Error: file not found: {params.file_path}", is_error=True)

        content = path.read_text(encoding="utf-8", errors="replace")
        if content == "":
            return ToolResult(output="(empty file)")

        lines = content.splitlines()
        start_index = params.start_line - 1
        selected = lines[start_index : start_index + params.limit]
        if not selected:
            return ToolResult(
                output=f"(no lines in requested range; file has {len(lines)} lines)"
            )

        numbered = "\n".join(
            f"{line_number}\t{line}"
            for line_number, line in enumerate(selected, start=params.start_line)
        )
        end_line = params.start_line + len(selected) - 1
        if end_line < len(lines):
            numbered += f"\n\n[showing lines {params.start_line}-{end_line} of {len(lines)}]"
        return ToolResult(output=numbered)

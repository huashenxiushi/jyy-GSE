"""edit_file 工具：唯一匹配的精确文本替换。"""

from __future__ import annotations

import difflib
from typing import cast

from pydantic import BaseModel

from assistant.core.tools.base import Tool, ToolResult


class EditFileParams(BaseModel):
    file_path: str
    old_string: str
    new_string: str


class EditFileTool(Tool):
    name = "edit_file"
    description = (
        "Replace exactly one unique occurrence of old_string with new_string in a UTF-8 file. "
        "Include enough surrounding context to make old_string unique."
    )
    params_model = EditFileParams
    category = "write"
    is_concurrency_safe = False

    async def execute(self, params: BaseModel) -> ToolResult:
        params = cast(EditFileParams, params)
        path = self.resolve_path(params.file_path)
        if not path.is_file():
            return ToolResult(
                output=f"Error: file not found: {params.file_path}", is_error=True
            )
        if params.old_string == "":
            return ToolResult(output="Error: old_string must not be empty", is_error=True)
        if params.old_string == params.new_string:
            return ToolResult(
                output="Error: new_string is identical to old_string", is_error=True
            )

        content = path.read_text(encoding="utf-8")
        count = content.count(params.old_string)
        if count == 0:
            return ToolResult(
                output=(
                    "Error: old_string not found in file. "
                    "Please read the file and verify exact text/whitespace."
                ),
                is_error=True,
            )
        if count > 1:
            return ToolResult(
                output=(
                    f"Error: old_string found {count} times in file, must be unique. "
                    "Include more surrounding context."
                ),
                is_error=True,
            )

        updated = content.replace(params.old_string, params.new_string, 1)
        path.write_text(updated, encoding="utf-8")

        diff = "".join(
            difflib.unified_diff(
                content.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=params.file_path,
                tofile=params.file_path,
            )
        )
        return ToolResult(output=f"Successfully edited {params.file_path}\n\n{diff}".rstrip())

"""glob 工具：按模式查找文件并输出 POSIX 相对路径。"""

from __future__ import annotations

from pathlib import Path
from typing import cast

from pydantic import BaseModel, Field

from assistant.core.tools.base import Tool, ToolResult, is_path_skipped


class GlobParams(BaseModel):
    pattern: str
    path: str = "."
    max_results: int = Field(default=200, ge=1, le=1000)


class GlobTool(Tool):
    name = "glob"
    description = (
        "Find files matching a glob pattern under a directory. "
        "Returns POSIX-style relative paths sorted by modification time (newest first)."
    )
    params_model = GlobParams
    category = "read"
    is_concurrency_safe = True

    async def execute(self, params: BaseModel) -> ToolResult:
        params = cast(GlobParams, params)
        base = self.resolve_path(params.path)
        if not base.is_dir():
            return ToolResult(
                output=f"Error: directory not found: {params.path}", is_error=True
            )

        matches: list[tuple[float, Path]] = []
        for candidate in base.glob(params.pattern):
            if not candidate.is_file() or is_path_skipped(base, candidate):
                continue
            try:
                mtime = candidate.stat().st_mtime
            except OSError:
                continue
            matches.append((mtime, candidate))

        matches.sort(key=lambda item: item[0], reverse=True)
        total = len(matches)
        selected = matches[: params.max_results]
        if not selected:
            return ToolResult(output="No files matched the pattern.")

        lines = [item[1].relative_to(base).as_posix() for item in selected]
        output = "\n".join(lines)
        if total > len(selected):
            output += f"\n\n[truncated: showing {len(selected)} of {total} matches]"
        return ToolResult(output=output)

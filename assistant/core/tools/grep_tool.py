"""grep 工具：按正则搜索目录或单文件。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import cast

from pydantic import BaseModel, Field

from assistant.core.tools.base import Tool, ToolResult, is_path_skipped

MAX_GREP_FILE_BYTES = 2 * 1024 * 1024


class GrepParams(BaseModel):
    pattern: str
    path: str = "."
    include: str = ""
    max_results: int = Field(default=200, ge=1, le=1000)


class GrepTool(Tool):
    name = "grep"
    description = (
        "Search file contents with a regular expression. "
        "path may be a single file or a directory; include filters filenames by glob. "
        "Binary and files larger than 2MB are skipped."
    )
    params_model = GrepParams
    category = "read"
    is_concurrency_safe = True

    def _display_path(self, path: Path) -> str:
        try:
            return path.relative_to(self.work_dir).as_posix()
        except ValueError:
            return path.as_posix()

    async def execute(self, params: BaseModel) -> ToolResult:
        params = cast(GrepParams, params)
        try:
            regex = re.compile(params.pattern)
        except re.error as exc:
            return ToolResult(output=f"Error: invalid regex: {exc}", is_error=True)

        target = self.resolve_path(params.path)
        if not target.exists():
            return ToolResult(output=f"Error: path not found: {params.path}", is_error=True)

        if target.is_file():
            files = [target]
        elif target.is_dir():
            include_pattern = params.include or "**/*"
            if "**/" not in include_pattern:
                include_pattern = "**/" + include_pattern
            files = [
                path
                for path in target.glob(include_pattern)
                if path.is_file() and not is_path_skipped(target, path)
            ]
            files.sort(key=lambda path: path.as_posix())
        else:
            return ToolResult(
                output=f"Error: path is not a file or directory: {params.path}",
                is_error=True,
            )

        results: list[str] = []
        truncated = False

        for file_path in files:
            try:
                if file_path.stat().st_size > MAX_GREP_FILE_BYTES:
                    continue
                data = file_path.read_bytes()
            except OSError:
                continue
            if b"\x00" in data:
                continue

            text = data.decode("utf-8", errors="replace")
            display_path = self._display_path(file_path)
            for line_number, line in enumerate(text.splitlines(), start=1):
                if not regex.search(line):
                    continue
                results.append(f"{display_path}:{line_number}:{line}")
                if len(results) >= params.max_results:
                    truncated = True
                    break
            if truncated:
                break

        if not results:
            return ToolResult(output="No matches found.")

        output = "\n".join(results)
        if truncated:
            output += f"\n\n[truncated: reached max_results={params.max_results}]"
        return ToolResult(output=output)

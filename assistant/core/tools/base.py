"""工具抽象基类与通用常量。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".tox",
        "dist",
        "build",
    }
)
MAX_OUTPUT_CHARS: int = 30_000
DEFAULT_TOOL_TIMEOUT: float = 30.0
ToolCategory = Literal["read", "write", "command"]


@dataclass(frozen=True)
class ToolResult:
    output: str
    is_error: bool = False


def is_path_skipped(base: Path, path: Path) -> bool:
    """判断路径是否位于需要忽略的目录中（相对 base 判断，避免误伤父目录）。"""
    try:
        relative = path.relative_to(base)
    except ValueError:
        relative = path
    return any(part in SKIP_DIRS for part in relative.parts)


class Tool(ABC):
    name: str
    description: str
    params_model: type[BaseModel]
    category: ToolCategory = "read"
    is_concurrency_safe: bool = False
    should_defer: bool = False  # 预留给 Step 10 MCP 工具延迟加载
    requires_approval: bool = False  # 不可逆外部操作必须人工确认（Step 6/7）

    def __init__(self, work_dir: str | Path | None = None) -> None:
        self.work_dir = Path(work_dir).resolve() if work_dir is not None else Path.cwd().resolve()

    @property
    def is_read_only(self) -> bool:
        return self.category == "read"

    def get_input_schema(self) -> dict[str, Any]:
        schema = self.params_model.model_json_schema()
        schema.pop("title", None)
        return schema

    def resolve_path(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path.resolve()
        return (self.work_dir / path).resolve()

    @abstractmethod
    async def execute(self, params: BaseModel) -> ToolResult:
        raise NotImplementedError

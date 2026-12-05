"""Layer 2：符号链接安全的路径沙箱与敏感文件保护。"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SandboxAction = Literal["read", "write"]


@dataclass(frozen=True)
class SandboxCheckResult:
    allowed: bool
    reason: str = ""
    hard_deny: bool = False


class PathSandbox:
    """限制文件工具只能访问工作区，并保护敏感配置文件。"""

    DEFAULT_PROTECTED_PATHS: tuple[str, ...] = (
        "config.yaml",
        ".env",
        ".assistant/permissions.local.yaml",
    )
    DEFAULT_PROTECTED_PREFIXES: tuple[str, ...] = (".env.",)

    def __init__(
        self,
        project_root: str | Path,
        extra_allowed: list[str | Path] | None = None,
        protected_paths: list[str | Path] | None = None,
        allow_temp: bool = True,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.allowed_roots: list[Path] = [self.project_root]

        if allow_temp:
            temp_root = Path(tempfile.gettempdir()).resolve()
            if temp_root not in self.allowed_roots:
                self.allowed_roots.append(temp_root)

        for extra in extra_allowed or []:
            resolved = self._resolve_candidate(Path(extra).expanduser())
            if resolved not in self.allowed_roots:
                self.allowed_roots.append(resolved)

        protected: list[Path] = [
            self._resolve_candidate(self.project_root / item)
            for item in self.DEFAULT_PROTECTED_PATHS
        ]
        for item in protected_paths or []:
            protected.append(self._resolve_candidate(Path(item).expanduser()))

        self.protected: tuple[Path, ...] = tuple(dict.fromkeys(protected))

    def _resolve_candidate(self, path: Path) -> Path:
        """解析路径；目标不存在时回溯到最近存在的祖先目录，防止父级符号链接逃逸。"""
        if not path.is_absolute():
            path = self.project_root / path

        if path.exists():
            return path.resolve(strict=True)

        missing_parts: list[str] = []
        current = path
        while not current.exists():
            missing_parts.append(current.name)
            parent = current.parent
            if parent == current:
                break
            current = parent

        try:
            base = current.resolve(strict=True)
        except OSError:
            base = current.resolve()
        return base.joinpath(*reversed(missing_parts))

    def resolve_real_path(self, raw_path: str) -> Path:
        return self._resolve_candidate(Path(raw_path).expanduser())

    def _is_protected(self, real_path: Path) -> bool:
        if real_path.name.startswith(self.DEFAULT_PROTECTED_PREFIXES):
            return True

        for protected in self.protected:
            if real_path == protected:
                return True
            try:
                real_path.relative_to(protected)
                return True
            except ValueError:
                continue
        return False

    def _within_allowed_roots(self, real_path: Path) -> bool:
        for root in self.allowed_roots:
            if real_path == root:
                return True
            try:
                real_path.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def check(self, raw_path: str, action: SandboxAction = "read") -> SandboxCheckResult:
        real_path = self.resolve_real_path(raw_path)

        if self._is_protected(real_path):
            return SandboxCheckResult(
                allowed=False,
                reason=f"敏感文件受保护，禁止访问: {raw_path}",
                hard_deny=True,
            )

        if self._within_allowed_roots(real_path):
            return SandboxCheckResult(allowed=True)

        if action == "write":
            return SandboxCheckResult(
                allowed=False,
                reason=f"写入路径超出工作区沙箱: {raw_path}",
                hard_deny=True,
            )

        return SandboxCheckResult(
            allowed=False,
            reason=f"读取路径超出工作区沙箱: {raw_path}",
            hard_deny=False,
        )

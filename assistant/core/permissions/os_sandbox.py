"""Layer 4：可插拔 OS 级沙箱接口（Linux/WSL bwrap，Windows 降级）。"""

from __future__ import annotations

import shlex
import shutil
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class SandboxConfig:
    allow_write: list[str] = field(default_factory=list)
    deny_write: list[str] = field(default_factory=list)
    network_enabled: bool = False


class OSSandbox(ABC):
    """OS 级隔离抽象；不可用时由调用方保持原命令。"""

    @abstractmethod
    def available(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def wrap(self, command: str, config: SandboxConfig) -> str:
        raise NotImplementedError


class NoopSandbox(OSSandbox):
    """Windows 或无 bwrap 环境下的空沙箱。"""

    def available(self) -> bool:
        return False

    def wrap(self, command: str, config: SandboxConfig) -> str:
        return command


class BwrapSandbox(OSSandbox):
    """基于 bubblewrap 的只读根文件系统隔离。"""

    def available(self) -> bool:
        return shutil.which("bwrap") is not None

    def wrap(self, command: str, config: SandboxConfig) -> str:
        parts = [
            "bwrap",
            "--unshare-user",
            "--unshare-pid",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
        ]

        if not config.network_enabled:
            parts.append("--unshare-net")

        # 先放开可写目录，再用只读绑定覆盖禁写目录（后挂载覆盖先挂载）。
        for path in config.allow_write:
            quoted = shlex.quote(path)
            parts.extend(["--bind", quoted, quoted])
        for path in config.deny_write:
            quoted = shlex.quote(path)
            parts.extend(["--ro-bind", quoted, quoted])

        parts.extend(["--", "bash", "-lc", shlex.quote(command)])
        return " ".join(parts)


def create_os_sandbox() -> OSSandbox:
    if sys.platform == "win32":
        return NoopSandbox()

    sandbox = BwrapSandbox()
    return sandbox if sandbox.available() else NoopSandbox()

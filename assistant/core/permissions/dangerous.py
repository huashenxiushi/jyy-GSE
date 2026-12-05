"""Layer 1：高危命令黑名单与严格只读安全命令白名单。"""

from __future__ import annotations

import re

DEFAULT_DANGEROUS_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        r"\brm\s+-[a-z]+\s+(?:/|~|/\*)(?:\s|$)",
        "递归删除根目录或用户主目录",
    ),
    (r"\bmkfs(?:\.[a-z0-9]+)?\b", "格式化文件系统"),
    (r"\bdd\b[^\n]*\bof=/dev/", "向块设备写入数据"),
    (r"\bchmod\s+-R\s+777\s+/", "递归放开根目录权限"),
    (r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", "Fork 炸弹"),
    (
        r"\b(?:curl|wget)\b[^\n]*\|\s*(?:sudo\s+)?"
        r"(?:sh|bash|zsh|dash|python[0-9.]*|perl|ruby)\b",
        "从网络下载并直接执行脚本",
    ),
    (r">\s*/dev/sd[a-z]", "直接覆盖块设备"),
    (
        r"\bRemove-Item\b[^\n]*-Recurse[^\n]*\b[a-z]:\\\*?(?:\s|$|[\"'])",
        "递归删除盘符根目录",
    ),
    (
        r"\b(?:rd|rmdir)\b[^\n]*\s/s\b[^\n]*\b[a-z]:\\\*?(?:\s|$|[\"'])",
        "递归删除盘符根目录",
    ),
    (r"\bFormat-Volume\b", "格式化磁盘卷"),
    (r"\bformat\s+[a-z]:", "格式化盘符"),
    (
        r"\bdel\b[^\n]*\s/[fsq]\b[^\n]*\b[a-z]:\\\*?(?:\s|$|[\"'])",
        "强制递归删除盘符根目录",
    ),
    (
        r"(?:\bInvoke-Expression\b|\biex\b)[^\n]*"
        r"(?:\bInvoke-WebRequest\b|\birm\b|\biwr\b)",
        "执行远程下载的脚本",
    ),
    (
        r"(?:\bInvoke-WebRequest\b|\birm\b|\biwr\b)[^\n]*"
        r"\|\s*(?:\bInvoke-Expression\b|\biex\b)",
        "执行远程下载的脚本",
    ),
)

_SAFE_SIMPLE_COMMANDS = frozenset(
    {
        "ls",
        "dir",
        "pwd",
        "get-location",
        "gl",
        "get-childitem",
        "gci",
        "whoami",
        "hostname",
    }
)

_SAFE_GIT_SUBCOMMANDS = frozenset(
    {
        "status",
        "log",
        "diff",
        "show",
        "branch",
        "rev-parse",
    }
)

_GIT_BRANCH_DENY_FLAGS = frozenset(
    {
        "-d",
        "-D",
        "-m",
        "-M",
        "--delete",
        "--move",
        "-f",
        "--force",
    }
)

_VERSION_COMMANDS = frozenset({"python", "python3", "uv", "pytest"})


class DangerousCommandDetector:
    """跨平台高危命令检测器；默认规则不可通过配置放开。"""

    def __init__(
        self,
        extra_patterns: list[tuple[str, str]] | None = None,
    ) -> None:
        patterns = list(DEFAULT_DANGEROUS_PATTERNS)
        if extra_patterns:
            patterns.extend(extra_patterns)
        self._patterns = [
            (re.compile(pattern, re.IGNORECASE), reason)
            for pattern, reason in patterns
        ]

    def detect(self, command: str) -> tuple[bool, str]:
        if not command or not command.strip():
            return False, ""
        for regex, reason in self._patterns:
            if regex.search(command):
                return True, f"高危命令已被拦截：{reason}"
        return False, ""


def is_safe_command(command: str) -> bool:
    """仅放行真正无副作用、且不含复合/重定向/子命令的只读命令。"""
    if not command or not command.strip():
        return False

    if any(
        token in command
        for token in ("|", ";", "&&", "||", ">", "<", "$(", "`", "\n", "\r")
    ):
        return False

    parts = command.strip().split()
    if not parts:
        return False

    first = parts[0].lower()
    if first in _SAFE_SIMPLE_COMMANDS:
        return True

    if first == "date":
        return len(parts) == 1

    if first == "git":
        if len(parts) < 2:
            return False
        subcommand = parts[1].lower()
        if subcommand not in _SAFE_GIT_SUBCOMMANDS:
            return False
        if subcommand == "branch" and any(
            flag in _GIT_BRANCH_DENY_FLAGS for flag in parts[2:]
        ):
            return False
        return True

    if first in _VERSION_COMMANDS:
        return len(parts) == 2 and parts[1].lower() in {
            "--version",
            "-v",
            "-V",
        }

    return False

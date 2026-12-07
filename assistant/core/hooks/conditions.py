"""Hook 条件表达式：字段锚定解析 + 引号/正则感知的逻辑切分。"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from assistant.core.hooks.models import HookContext

_CONDITION_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_.]*)\s*(==|!=|=~|~=)\s*(.+)$",
    re.DOTALL,
)


class ConditionParseError(ValueError):
    """Hook 条件语法或正则非法。"""


def _strip_outer_quotes(value: str) -> str:
    if (
        len(value) >= 2
        and value[0] == value[-1]
        and value[0] in ("'", '"')
    ):
        return value[1:-1]
    return value


def _strip_regex_delimiters(value: str) -> str:
    if len(value) >= 2 and value.startswith("/") and value.endswith("/"):
        return value[1:-1]
    return value


@dataclass(frozen=True)
class Condition:
    """单条 `field operator value` 条件。"""

    field: str
    operator: str
    value: str
    regex: re.Pattern[str] | None = field(
        default=None,
        compare=False,
        repr=False,
    )

    def evaluate(self, ctx: "HookContext") -> bool:
        actual = ctx.get_field(self.field)
        if self.operator == "==":
            return actual == self.value
        if self.operator == "!=":
            return actual != self.value
        if self.operator == "=~":
            if self.regex is None:
                return False
            return self.regex.search(actual) is not None
        if self.operator == "~=":
            return fnmatch.fnmatchcase(actual, self.value)
        return False

    def __str__(self) -> str:
        if self.operator == "=~":
            if (
                len(self.value) >= 2
                and self.value.startswith("/")
                and self.value.endswith("/")
            ):
                return f"{self.field} =~ {self.value}"
            return f"{self.field} =~ /{self.value}/"
        escaped = self.value.replace('"', '\\"')
        return f'{self.field} {self.operator} "{escaped}"'


@dataclass(frozen=True)
class ConditionGroup:
    """同一 Hook 内多条条件的组合（&& 或 ||，不允许混用）。"""

    conditions: tuple[Condition, ...] = ()
    logic: str = "and"

    def evaluate(self, ctx: "HookContext") -> bool:
        if not self.conditions:
            return True
        if self.logic == "or":
            return any(condition.evaluate(ctx) for condition in self.conditions)
        return all(condition.evaluate(ctx) for condition in self.conditions)

    def __str__(self) -> str:
        joiner = " || " if self.logic == "or" else " && "
        return joiner.join(str(condition) for condition in self.conditions)


def _regex_starts_here(current: list[str]) -> bool:
    """判断当前累积文本是否刚写完 `=~`（下一字符为正则起始 `/`）。"""
    text = "".join(current).rstrip()
    return text.endswith("=~")


def _split_logic(expr: str) -> tuple[list[str], str]:
    """按顶层 `&&` / `||` 切分，绝不切到引号或 `/.../` 正则内部。"""
    parts: list[str] = []
    current: list[str] = []
    quote: str | None = None
    in_regex = False
    operators: set[str] = set()
    index = 0
    length = len(expr)

    while index < length:
        char = expr[index]

        if in_regex:
            current.append(char)
            if char == "\\" and index + 1 < length:
                current.append(expr[index + 1])
                index += 2
                continue
            if char == "/":
                in_regex = False
            index += 1
            continue

        if quote is not None:
            current.append(char)
            if char == "\\" and index + 1 < length:
                current.append(expr[index + 1])
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue

        if char in ("'", '"'):
            quote = char
            current.append(char)
            index += 1
            continue

        if char == "/" and _regex_starts_here(current):
            in_regex = True
            current.append(char)
            index += 1
            continue

        if expr.startswith("&&", index):
            parts.append("".join(current).strip())
            operators.add("and")
            current = []
            index += 2
            continue

        if expr.startswith("||", index):
            parts.append("".join(current).strip())
            operators.add("or")
            current = []
            index += 2
            continue

        current.append(char)
        index += 1

    parts.append("".join(current).strip())

    if "and" in operators and "or" in operators:
        raise ConditionParseError(
            "不能在同一条 Hook 条件中混用 '&&' 和 '||'，请拆分为多条 Hook"
        )
    return parts, ("or" if "or" in operators else "and")


def _parse_single(expr: str) -> Condition:
    match = _CONDITION_RE.match(expr.strip())
    if match is None:
        raise ConditionParseError(f"无法解析条件表达式: {expr!r}")

    field_name, operator, raw_value = match.groups()
    value = _strip_outer_quotes(raw_value.strip())

    regex: re.Pattern[str] | None = None
    if operator == "=~":
        pattern = _strip_regex_delimiters(value)
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ConditionParseError(
                f"非法正则表达式 {pattern!r}: {exc}"
            ) from exc

    return Condition(
        field=field_name,
        operator=operator,
        value=value,
        regex=regex,
    )


def parse_condition(expr: str | None) -> ConditionGroup | None:
    """解析条件表达式；空表达式返回 None。"""
    if expr is None or not str(expr).strip():
        return None

    parts, logic = _split_logic(str(expr).strip())
    if not parts or any(not part for part in parts):
        raise ConditionParseError(f"条件表达式包含空子句: {expr!r}")

    conditions = tuple(_parse_single(part) for part in parts)
    return ConditionGroup(conditions=conditions, logic=logic)

"""轻量 Skill 能力包加载器（两阶段目录 + 热加载 + 白名单校验）。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from assistant.core.skills.parser import (
    SkillDef,
    SkillSource,
    parse_skill_file,
    validate_skill_tools,
)

if TYPE_CHECKING:
    from assistant.core.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_READ_ONLY_TOOLS = ("read_file", "glob", "grep", "run_shell")

_BUILTIN_SUMMARIZE_LEARNINGS = SkillDef(
    name="summarize-learnings",
    description="总结本次会话的关键结论、用户纠正与可复用规则，并按需沉淀记忆。",
    prompt_body=(
        "# 总结本次会话的学习点\n\n"
        "请回顾当前会话，提炼：\n"
        "1. 已经完成的关键结论；\n"
        "2. 用户明确纠正过的偏好或错误；\n"
        "3. 下次可以复用的规则或流程。\n\n"
        "如果存在长期有效的用户偏好或项目知识，调用 save_memory 记录；"
        "否则直接用简洁的 Markdown 总结输出。"
    ),
    source="builtin",
    source_path=None,
    is_directory=False,
)

_BUILTIN_COMMIT = SkillDef(
    name="commit",
    description="审查工作区改动并生成安全、规范的 Git 提交信息。",
    prompt_body=(
        "# Commit 变更\n\n"
        "请按以下步骤准备一次安全的 Git 提交：\n"
        "1. 运行 `git status` 与 `git diff`，逐个文件审查改动；\n"
        "2. 确认没有包含 config.yaml、.env、API Key、密码、Cookie 等敏感文件；\n"
        "3. 检查是否混入无关改动，必要时建议拆分提交；\n"
        "4. 生成符合 Conventional Commits 的提交信息（feat/fix/chore/refactor/test/docs）；\n"
        "5. 只有在用户明确要求时才执行 git commit，并解释每个文件的变化。\n\n"
        "用户附加要求：$ARGUMENTS"
    ),
    source="builtin",
    source_path=None,
    is_directory=False,
    mode="inline",
    context="full",
    allowed_tools=_READ_ONLY_TOOLS,
)

_BUILTIN_REVIEW = SkillDef(
    name="review",
    description="在隔离只读上下文中审查代码/文档，返回结构化问题清单与修复建议。",
    prompt_body=(
        "# 只读代码审查\n\n"
        "你正在一个隔离的 fork 上下文中执行只读审查。请：\n"
        "1. 先明确审查范围（用户参数，或最近对话涉及的文件/目录）；\n"
        "2. 使用 read_file / glob / grep / run_shell 收集事实；\n"
        "3. 从正确性、安全性、可维护性、性能与测试覆盖五个维度列出问题；\n"
        "4. 每条问题标注文件路径、行号、严重级别与修复建议；\n"
        "5. 不要修改任何文件，最终只输出审查报告。\n\n"
        "审查目标：$ARGUMENTS"
    ),
    source="builtin",
    source_path=None,
    is_directory=False,
    mode="fork",
    context="recent",
    allowed_tools=_READ_ONLY_TOOLS,
)

_BUILTIN_TEST = SkillDef(
    name="test",
    description="定位相关测试、运行 uv run python -m pytest 并诊断失败原因。",
    prompt_body=(
        "# 定位并运行测试\n\n"
        "请按以下步骤工作：\n"
        "1. 先阅读相关源码与测试，定位本次改动对应的测试范围；\n"
        "2. 在项目根目录运行 `uv run python -m pytest`"
        "（Windows/Linux 通用，必要时附加目标测试文件）；\n"
        "3. 如果测试失败，逐条分析根因，优先做最小修复并重新运行；\n"
        "4. 最终给出测试结果摘要、失败原因与修复说明。\n\n"
        "用户附加要求：$ARGUMENTS"
    ),
    source="builtin",
    source_path=None,
    is_directory=False,
    mode="inline",
    context="full",
    allowed_tools=(
        "read_file",
        "write_file",
        "edit_file",
        "glob",
        "grep",
        "run_shell",
    ),
)

BUILTIN_SKILLS: dict[str, SkillDef] = {
    skill.name: skill
    for skill in (
        _BUILTIN_SUMMARIZE_LEARNINGS,
        _BUILTIN_COMMIT,
        _BUILTIN_REVIEW,
        _BUILTIN_TEST,
    )
}


class SkillLoader:
    """项目 > 用户 > 内置的技能加载优先级。"""

    def __init__(
        self,
        project_root: str | Path,
        user_skills_dir: str | Path | None = None,
        project_skills_dir: str | Path | None = None,
    ) -> None:
        root = Path(project_root).resolve()
        self.project_root = root
        self.user_skills_dir = (
            Path(user_skills_dir).expanduser().resolve()
            if user_skills_dir is not None
            else (Path.home() / ".assistant" / "skills").resolve()
        )
        self.project_skills_dir = (
            Path(project_skills_dir).expanduser().resolve()
            if project_skills_dir is not None
            else (root / ".assistant" / "skills").resolve()
        )
        self._cache: dict[str, SkillDef] | None = None
        self._signature: tuple[tuple[str, float], ...] = ()

    def _load_skill_safely(
        self,
        path: Path,
        source: SkillSource,
    ) -> SkillDef | None:
        try:
            return parse_skill_file(path, source)
        except Exception as exc:  # noqa: BLE001 - 单个坏文件不能阻断整体
            logger.warning("跳过非法 Skill 文件 %s: %s", path, exc)
            return None

    def _scan_directory(
        self,
        directory: Path,
        source: SkillSource,
    ) -> list[SkillDef]:
        if not directory.is_dir():
            return []

        skills: list[SkillDef] = []
        for path in sorted(directory.glob("*.md")):
            skill = self._load_skill_safely(path, source)
            if skill is not None:
                skills.append(skill)

        for child in sorted(directory.iterdir()):
            if not child.is_dir():
                continue
            skill_file = child / "SKILL.md"
            if skill_file.is_file():
                skill = self._load_skill_safely(skill_file, source)
                if skill is not None:
                    skills.append(skill)
        return skills

    def _build_cache(self) -> dict[str, SkillDef]:
        loaded: dict[str, SkillDef] = dict(BUILTIN_SKILLS)
        for skill in self._scan_directory(self.user_skills_dir, "user"):
            loaded[skill.name] = skill
        for skill in self._scan_directory(self.project_skills_dir, "project"):
            loaded[skill.name] = skill
        return loaded

    def _scan_signature(self) -> tuple[tuple[str, float], ...]:
        entries: list[tuple[str, float]] = []
        for directory in (self.user_skills_dir, self.project_skills_dir):
            if not directory.is_dir():
                continue
            try:
                entries.append((str(directory), directory.stat().st_mtime))
                for path in sorted(directory.glob("*.md")):
                    entries.append((str(path), path.stat().st_mtime))
                for child in sorted(directory.iterdir()):
                    if not child.is_dir():
                        continue
                    entries.append((str(child), child.stat().st_mtime))
                    skill_file = child / "SKILL.md"
                    if skill_file.is_file():
                        entries.append(
                            (str(skill_file), skill_file.stat().st_mtime)
                        )
            except OSError:
                continue
        return tuple(entries)

    def load_all(self) -> dict[str, SkillDef]:
        self._cache = self._build_cache()
        self._signature = self._scan_signature()
        return dict(self._cache)

    def _ensure_loaded(self) -> dict[str, SkillDef]:
        if self._cache is None:
            return self.load_all()
        return self._cache

    def needs_reload(self) -> bool:
        """目录或文件发生变化时返回 True（仅在已有缓存时比较）。"""
        if self._cache is None:
            return True
        return self._scan_signature() != self._signature

    def reload(
        self,
        registry: "ToolRegistry | None" = None,
    ) -> dict[str, SkillDef]:
        """重新加载；若传入 registry，白名单校验失败时保留旧缓存。"""
        candidate = self._build_cache()
        if registry is not None:
            validate_skill_tools(candidate.values(), registry)
        self._cache = candidate
        self._signature = self._scan_signature()
        return dict(candidate)

    def validate_tools(self, registry: "ToolRegistry") -> None:
        validate_skill_tools(self.list_skills(), registry)

    def get(self, name: str) -> SkillDef | None:
        cache = self._ensure_loaded()
        cached = cache.get(name)
        if cached is None:
            return None
        if cached.source_path is not None and cached.source_path.is_file():
            reloaded = self._load_skill_safely(cached.source_path, cached.source)
            if reloaded is not None:
                cache[reloaded.name] = reloaded
                if reloaded.name != name:
                    cache.pop(name, None)
                return reloaded
        return cached

    def get_catalog(self) -> list[tuple[str, str]]:
        cache = self._ensure_loaded()
        return [
            (skill.name, skill.description)
            for skill in sorted(cache.values(), key=lambda item: item.name)
        ]

    def list_skills(self) -> list[SkillDef]:
        cache = self._ensure_loaded()
        return sorted(cache.values(), key=lambda item: item.name)

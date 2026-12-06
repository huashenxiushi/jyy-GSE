"""轻量 Skill 能力包加载器（两阶段目录 + 热加载）。"""

from __future__ import annotations

import logging
from pathlib import Path

from assistant.core.skills.parser import SkillDef, SkillSource, parse_skill_file

logger = logging.getLogger(__name__)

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

BUILTIN_SKILLS: dict[str, SkillDef] = {
    _BUILTIN_SUMMARIZE_LEARNINGS.name: _BUILTIN_SUMMARIZE_LEARNINGS,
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

    def load_all(self) -> dict[str, SkillDef]:
        loaded: dict[str, SkillDef] = dict(BUILTIN_SKILLS)
        for skill in self._scan_directory(self.user_skills_dir, "user"):
            loaded[skill.name] = skill
        for skill in self._scan_directory(self.project_skills_dir, "project"):
            loaded[skill.name] = skill
        self._cache = loaded
        return dict(loaded)

    def _ensure_loaded(self) -> dict[str, SkillDef]:
        if self._cache is None:
            return self.load_all()
        return self._cache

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

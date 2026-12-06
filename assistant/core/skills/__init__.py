"""两阶段 Skill 能力包解析与加载。"""

from assistant.core.skills.loader import BUILTIN_SKILLS, SkillLoader
from assistant.core.skills.parser import (
    VALID_SKILL_NAME_RE,
    SkillDef,
    SkillParseError,
    SkillSource,
    parse_skill_file,
    substitute_arguments,
)

__all__ = [
    "BUILTIN_SKILLS",
    "VALID_SKILL_NAME_RE",
    "SkillDef",
    "SkillLoader",
    "SkillParseError",
    "SkillSource",
    "parse_skill_file",
    "substitute_arguments",
]

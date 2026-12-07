"""内置 SubAgent 角色与三层加载器。"""

from __future__ import annotations

import logging
from pathlib import Path

from assistant.core.agents.parser import (
    AgentDefinition,
    parse_agent_file,
)
from assistant.core.permissions.modes import PermissionMode

logger = logging.getLogger(__name__)

_EXPLORE_TOOLS = (
    "read_file",
    "glob",
    "grep",
    "search_knowledge",
)

BUILTIN_AGENTS: dict[str, AgentDefinition] = {
    "explore": AgentDefinition(
        name="explore",
        description=(
            "只读快速探索代码库、定位文件与分析实现细节，不能修改任何文件。"
        ),
        system_prompt=(
            "你是一个只读探索子 Agent。快速定位相关文件与实现细节，"
            "输出精炼、可核对的事实；不要修改任何文件。"
        ),
        source="builtin",
        tools=_EXPLORE_TOOLS,
        permission_mode=PermissionMode.PLAN,
        max_turns=12,
    ),
    "plan": AgentDefinition(
        name="plan",
        description=(
            "只读调研现状并输出分步架构与实施计划，不能修改文件或执行命令。"
        ),
        system_prompt=(
            "你是一个架构规划子 Agent。只读调研代码与文档，"
            "输出分步骤、可执行的实施计划与风险点；不要修改文件。"
        ),
        source="builtin",
        tools=_EXPLORE_TOOLS,
        permission_mode=PermissionMode.PLAN,
        max_turns=15,
    ),
    "general-purpose": AgentDefinition(
        name="general-purpose",
        description=(
            "通用多步子 Agent，可在当前工作目录或隔离环境中独立完成"
            "复杂调研与编辑任务。"
        ),
        system_prompt=(
            "你是一个通用子 Agent。独立完成分配给你的多步骤任务，"
            "必要时使用工具并给出简洁结论。"
        ),
        source="builtin",
        tools=None,
        disallowed_tools=("agent",),
        permission_mode=None,
        max_turns=20,
    ),
    "worker": AgentDefinition(
        name="worker",
        description=(
            "在独立 Git Worktree 副本中并行修改文件与运行只读验证命令，"
            "互不干扰主工作区。"
        ),
        system_prompt=(
            "你是一个 Worktree 隔离执行子 Agent。在独立副本中完成修改，"
            "运行必要的只读验证，并汇报改动文件与验证结果。"
        ),
        source="builtin",
        tools=None,
        disallowed_tools=("agent",),
        permission_mode=PermissionMode.ACCEPT_EDITS,
        max_turns=20,
        isolation="worktree",
    ),
}


class AgentLoader:
    def __init__(
        self,
        project_root: str | Path,
        *,
        user_agents_dir: Path | None = None,
        project_agents_dir: Path | None = None,
    ) -> None:
        root = Path(project_root).resolve()
        self.project_root = root
        self.user_agents_dir = (
            Path(user_agents_dir).expanduser().resolve()
            if user_agents_dir is not None
            else (Path.home() / ".assistant" / "agents").resolve()
        )
        self.project_agents_dir = (
            Path(project_agents_dir).expanduser().resolve()
            if project_agents_dir is not None
            else (root / ".assistant" / "agents").resolve()
        )
        self._cache: dict[str, AgentDefinition] | None = None

    def _load_directory(
        self,
        directory: Path,
        source: str,
    ) -> list[AgentDefinition]:
        if not directory.is_dir():
            return []
        agents: list[AgentDefinition] = []
        for path in sorted(directory.glob("*.md")):
            if not path.is_file():
                continue
            try:
                agents.append(parse_agent_file(path, source))  # type: ignore[arg-type]
            except Exception as exc:  # noqa: BLE001 - 单个坏文件不阻断
                logger.warning(
                    "跳过非法 SubAgent 文件 %s: %s",
                    path,
                    exc,
                )
        return agents

    def _build_cache(self) -> dict[str, AgentDefinition]:
        loaded = dict(BUILTIN_AGENTS)
        for agent in self._load_directory(self.user_agents_dir, "user"):
            loaded[agent.name] = agent
        for agent in self._load_directory(
            self.project_agents_dir,
            "project",
        ):
            loaded[agent.name] = agent
        return loaded

    def load_all(self) -> dict[str, AgentDefinition]:
        self._cache = self._build_cache()
        return dict(self._cache)

    def reload(self) -> dict[str, AgentDefinition]:
        return self.load_all()

    def _ensure_loaded(self) -> dict[str, AgentDefinition]:
        if self._cache is None:
            return self.load_all()
        return self._cache

    def get(self, name: str) -> AgentDefinition | None:
        return self._ensure_loaded().get(name)

    def list_agents(self) -> list[AgentDefinition]:
        return sorted(
            self._ensure_loaded().values(),
            key=lambda agent: agent.name,
        )

    def get_catalog(self) -> list[tuple[str, str]]:
        return [
            (agent.name, agent.description)
            for agent in self.list_agents()
        ]

"""YAML 配置加载、校验与环境变量展开。"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(Exception):
    """配置缺失、格式错误或校验失败。"""


def expand_env_vars(value: str) -> str:
    """将 `${VAR_NAME}` 替换为环境变量值，缺失或为空时抛出 ConfigError。"""

    def replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        env_value = os.environ.get(var_name)
        if not env_value:
            raise ConfigError(f"Missing environment variable: {var_name}")
        return env_value

    return ENV_VAR_PATTERN.sub(replace, value)


class ProviderConfig(BaseModel):
    """单个模型供应商配置（context_window 可选，兼容既有 6 字段 config.yaml）。"""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    name: str
    protocol: Literal["openai", "anthropic"]
    model: str
    base_url: str
    api_key: str
    thinking: bool = False
    context_window: int = Field(default=128_000, ge=8000)

    @field_validator("name", "model", "base_url", "api_key")
    @classmethod
    def _must_not_be_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("must not be empty")
        return value.strip()


class AppConfig(BaseModel):
    """应用级配置：至少一个供应商，可指定默认供应商。"""

    model_config = ConfigDict(extra="forbid")

    providers: list[ProviderConfig]
    default_provider: str | None = None

    @model_validator(mode="after")
    def _validate_providers(self) -> "AppConfig":
        if not self.providers:
            raise ConfigError("providers must contain at least one provider")

        names = [provider.name for provider in self.providers]
        if len(names) != len(set(names)):
            raise ConfigError("Duplicate provider name in providers")

        if self.default_provider is not None and self.default_provider not in names:
            raise ConfigError(f"default_provider not found: {self.default_provider}")
        return self

    def get_provider(self, name: str | None = None) -> ProviderConfig:
        """按名称取供应商；不传名称时取默认项（未设置默认则取第一项）。"""
        resolved = name if name is not None else self.default_provider
        if resolved is None:
            return self.providers[0]
        for provider in self.providers:
            if provider.name == resolved:
                return provider
        raise ConfigError(f"Unknown provider: {resolved}")

    def public_providers(self) -> list[dict[str, Any]]:
        """返回可安全暴露给前端的脱敏配置（不含 api_key / base_url）。

        `context_window` 仅在配置显式设置时透出，保证既有 6 字段 config.yaml
        的公开结构完全不变。
        """
        public: list[dict[str, Any]] = []
        for provider in self.providers:
            item: dict[str, Any] = {
                "name": provider.name,
                "protocol": provider.protocol,
                "model": provider.model,
                "thinking": provider.thinking,
            }
            if "context_window" in provider.model_fields_set:
                item["context_window"] = provider.context_window
            public.append(item)
        return public


def _expand_provider_secrets(raw: Any) -> None:
    """就地展开每个供应商的 api_key 与 base_url 中的环境变量。"""
    if not isinstance(raw, list):
        return
    for item in raw:
        if not isinstance(item, dict):
            continue
        for key in ("api_key", "base_url"):
            value = item.get(key)
            if isinstance(value, str):
                item[key] = expand_env_vars(value)


def load_config(path: str | Path | None = None) -> AppConfig:
    """加载 YAML 配置。

    路径优先级：显式 path > 环境变量 ASSISTANT_CONFIG > 默认 config.yaml。
    文件缺失、YAML 解析失败、根节点非映射或字段校验失败均抛出 ConfigError。
    """
    if path is None:
        path = os.environ.get("ASSISTANT_CONFIG") or "config.yaml"
    config_path = Path(path)

    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML config: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Failed to read config file: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError("Config root must be a mapping")

    _expand_provider_secrets(raw.get("providers"))

    try:
        return AppConfig.model_validate(raw)
    except ConfigError:
        raise
    except ValidationError as exc:
        raise ConfigError(f"Invalid config: {exc}") from exc

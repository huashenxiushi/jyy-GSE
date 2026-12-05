"""配置加载与校验测试。"""

from __future__ import annotations

import textwrap

import pytest

from assistant.core.config import ConfigError, expand_env_vars, load_config

VALID_CONFIG = """
default_provider: primary
providers:
  - name: primary
    protocol: openai
    model: gpt-test
    base_url: https://api.example.com/v1
    api_key: ${PRIMARY_API_KEY}
    thinking: false
  - name: backup
    protocol: anthropic
    model: claude-test
    base_url: https://api.anthropic.com
    api_key: ${BACKUP_API_KEY}
    thinking: true
"""


def _write_config(tmp_path, content: str):
    path = tmp_path / "config.yaml"
    path.write_text(textwrap.dedent(content), encoding="utf-8")
    return path


def _set_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIMARY_API_KEY", "sk-primary")
    monkeypatch.setenv("BACKUP_API_KEY", "sk-backup")


def test_load_valid_config_all_six_fields(tmp_path, monkeypatch):
    _set_api_keys(monkeypatch)
    config = load_config(_write_config(tmp_path, VALID_CONFIG))

    assert config.default_provider == "primary"
    assert len(config.providers) == 2

    primary = config.providers[0]
    assert primary.name == "primary"
    assert primary.protocol == "openai"
    assert primary.model == "gpt-test"
    assert primary.base_url == "https://api.example.com/v1"
    assert primary.api_key == "sk-primary"
    assert primary.thinking is False

    backup = config.providers[1]
    assert backup.thinking is True
    assert config.get_provider("backup") == backup
    assert config.get_provider() == primary


def test_expand_env_vars_replaces_value(monkeypatch):
    monkeypatch.setenv("SOME_KEY", "secret-value")
    assert expand_env_vars("prefix-${SOME_KEY}-suffix") == "prefix-secret-value-suffix"


def test_missing_env_var_raises(monkeypatch):
    monkeypatch.delenv("MISSING_KEY", raising=False)
    with pytest.raises(ConfigError, match="Missing environment variable: MISSING_KEY"):
        expand_env_vars("${MISSING_KEY}")


def test_empty_env_var_raises(monkeypatch):
    monkeypatch.setenv("EMPTY_KEY", "")
    with pytest.raises(ConfigError, match="Missing environment variable: EMPTY_KEY"):
        expand_env_vars("${EMPTY_KEY}")


def test_missing_env_var_in_config_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("PRIMARY_API_KEY", raising=False)
    monkeypatch.setenv("BACKUP_API_KEY", "sk-backup")
    with pytest.raises(ConfigError, match="Missing environment variable: PRIMARY_API_KEY"):
        load_config(_write_config(tmp_path, VALID_CONFIG))


def test_invalid_protocol_raises(tmp_path, monkeypatch):
    _set_api_keys(monkeypatch)
    content = VALID_CONFIG.replace("protocol: openai", "protocol: gemini")
    with pytest.raises(ConfigError):
        load_config(_write_config(tmp_path, content))


def test_empty_providers_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_config(_write_config(tmp_path, "providers: []"))


def test_duplicate_provider_names_raise(tmp_path, monkeypatch):
    _set_api_keys(monkeypatch)
    content = VALID_CONFIG.replace("  - name: backup", "  - name: primary")
    with pytest.raises(ConfigError):
        load_config(_write_config(tmp_path, content))


def test_unknown_default_provider_raises(tmp_path, monkeypatch):
    _set_api_keys(monkeypatch)
    content = VALID_CONFIG.replace("default_provider: primary", "default_provider: ghost")
    with pytest.raises(ConfigError):
        load_config(_write_config(tmp_path, content))


def test_public_providers_never_leak_secrets(tmp_path, monkeypatch):
    _set_api_keys(monkeypatch)
    config = load_config(_write_config(tmp_path, VALID_CONFIG))
    public = config.public_providers()

    assert public == [
        {
            "name": "primary",
            "protocol": "openai",
            "model": "gpt-test",
            "thinking": False,
        },
        {
            "name": "backup",
            "protocol": "anthropic",
            "model": "claude-test",
            "thinking": True,
        },
    ]
    for item in public:
        assert "api_key" not in item
        assert "base_url" not in item


def test_missing_config_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="Config file not found"):
        load_config(tmp_path / "absent.yaml")


def test_config_root_must_be_mapping(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="root must be a mapping"):
        load_config(path)

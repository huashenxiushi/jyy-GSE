"""OS 级沙箱接口单元测试。"""

from __future__ import annotations

from assistant.core.permissions.os_sandbox import (
    BwrapSandbox,
    NoopSandbox,
    SandboxConfig,
    create_os_sandbox,
)


def test_noop_sandbox_is_unavailable_and_passthrough():
    sandbox = NoopSandbox()
    assert sandbox.available() is False
    assert sandbox.wrap("echo hi", SandboxConfig()) == "echo hi"


def test_bwrap_wrap_builds_readonly_root_and_overrides():
    sandbox = BwrapSandbox()
    config = SandboxConfig(
        allow_write=["/tmp/work"],
        deny_write=["/tmp/work/secret"],
        network_enabled=False,
    )

    wrapped = sandbox.wrap("echo hi", config)

    assert "--ro-bind / /" in wrapped
    assert "--bind /tmp/work /tmp/work" in wrapped
    assert "--ro-bind /tmp/work/secret /tmp/work/secret" in wrapped
    assert "--unshare-net" in wrapped
    assert wrapped.index("--bind /tmp/work /tmp/work") < wrapped.index(
        "--ro-bind /tmp/work/secret /tmp/work/secret"
    )
    assert "bash -lc 'echo hi'" in wrapped


def test_bwrap_wrap_enables_network_when_requested():
    wrapped = BwrapSandbox().wrap(
        "curl https://example.com",
        SandboxConfig(network_enabled=True),
    )

    assert "--unshare-net" not in wrapped
    assert "curl https://example.com" in wrapped


def test_bwrap_wrap_quotes_paths_with_spaces():
    wrapped = BwrapSandbox().wrap(
        "echo hi",
        SandboxConfig(
            allow_write=["/tmp/work dir"],
            deny_write=["/tmp/work dir/secret file"],
        ),
    )

    assert "--bind '/tmp/work dir' '/tmp/work dir'" in wrapped
    assert (
        "--ro-bind '/tmp/work dir/secret file' '/tmp/work dir/secret file'"
        in wrapped
    )


def test_create_os_sandbox_returns_supported_instance():
    sandbox = create_os_sandbox()
    assert isinstance(sandbox, (BwrapSandbox, NoopSandbox))
    assert isinstance(sandbox.available(), bool)

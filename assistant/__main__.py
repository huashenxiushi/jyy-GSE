"""`assistant` 命令行入口（交互式 Textual TUI / `-p` 非交互模式 / `--web` Web 模式）。"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from assistant.core.config import ConfigError
from assistant.core.permissions import PermissionMode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="assistant",
        description="会成长的个人助手 — 交互式终端 Coding Agent 与 Web 助手",
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in PermissionMode],
        default="default",
        help="权限模式：default / plan / accept_edits / bypass（默认 default）",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="指定使用的 LLM Provider 名称（默认读取 config.yaml 的 default_provider）",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="指定工作目录（默认当前终端目录）",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="指定配置文件路径（默认读取 config.yaml）",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="恢复指定的历史会话 ID",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        metavar="PROMPT",
        default=None,
        help="非交互单次执行模式：执行提示词并将结果打印到 stdout",
    )
    parser.add_argument(
        "--output-format",
        choices=["text", "stream-json"],
        default="text",
        help="-p 模式的输出格式：text（默认纯文本）或 stream-json（NDJSON 事件流）",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        default=False,
        help="启动 FastAPI Web 界面（默认监听 127.0.0.1:8000）",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        default=False,
        help="启动远程 Web 界面（监听 0.0.0.0:8000，供手机或局域网访问）",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Web 模式监听地址（配合 --web / --remote 使用）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Web 模式监听端口（默认 8000）",
    )
    parser.add_argument(
        "--alt-screen",
        action="store_true",
        default=False,
        help="TUI 使用备用屏（默认保留主终端滚动回看历史）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    work_dir = Path(args.work_dir).expanduser().resolve() if args.work_dir else Path.cwd().resolve()

    if args.web or args.remote:
        import uvicorn

        from assistant.core.config import load_config
        from assistant.core.tools.registry import create_default_registry
        from assistant.server.app import create_app

        try:
            config = load_config(args.config)
        except ConfigError as exc:
            print(f"配置错误: {exc}", file=sys.stderr)
            return 1

        host = args.host or ("0.0.0.0" if args.remote else "127.0.0.1")
        app = create_app(
            config=config,
            tool_registry=create_default_registry(work_dir=work_dir),
        )
        uvicorn.run(app, host=host, port=args.port)
        return 0

    log_dir = work_dir / ".assistant"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(name)s %(message)s",
            filename=str(log_dir / "cli-debug.log"),
            filemode="w",
        )
    except OSError:
        pass

    from assistant.cli.runtime import CLIRuntime, run_prompt

    try:
        runtime = CLIRuntime(
            config_path=args.config,
            provider_name=args.provider,
            mode=args.mode,
            work_dir=work_dir,
            session_id=args.session,
        )
    except (ConfigError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"启动失败: {exc}", file=sys.stderr)
        return 1

    if args.prompt is not None:
        return asyncio.run(
            run_prompt(
                runtime,
                args.prompt,
                output_format=args.output_format,
            )
        )

    from assistant.cli.tui import AssistantTUI, NoAltScreenDriver

    driver_cls = None if args.alt_screen else NoAltScreenDriver
    tui = AssistantTUI(runtime, driver_class=driver_cls)
    tui.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

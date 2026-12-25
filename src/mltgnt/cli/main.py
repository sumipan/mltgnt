import argparse
import sys
from typing import Optional, cast

from mltgnt.cli import conversation as conversation_module
from mltgnt.cli import hub as hub_module
from mltgnt.cli import memory as memory_module
from mltgnt.cli import persona as persona_module
from mltgnt.cli import run as run_module
from mltgnt.cli import schedule as schedule_module
from mltgnt.cli import schema as schema_module
from mltgnt.cli import skill as skill_module
from mltgnt.exceptions import ConfigError, DependencyError, MltgntError

USAGE_INVALID = "USAGE_INVALID"


class _ContractParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        print(f"error[{USAGE_INVALID}]: {message}", file=sys.stderr)
        print(f"hint: run '{self.prog} --help'", file=sys.stderr)
        raise SystemExit(2)


def _exit_code_for_mltgnt_error(exc: MltgntError) -> int:
    if isinstance(exc, ConfigError):
        return 2
    if isinstance(exc, DependencyError):
        return 3
    return 1


def _report_mltgnt_error(exc: MltgntError) -> None:
    print(f"error[{exc.code}]: {exc}", file=sys.stderr)
    if exc.hint is not None:
        print(f"hint: {exc.hint}", file=sys.stderr)


def _selected_parser(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.ArgumentParser:
    """Return the deepest subparser selected in ``args`` (or ``parser`` itself)."""
    current = parser
    while True:
        action = next((a for a in current._actions if isinstance(a, argparse._SubParsersAction)), None)
        if action is None:
            return current
        value = getattr(args, action.dest, None)
        if not isinstance(value, str) or value not in action.choices:
            return current
        current = action.choices[value]


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point. Dispatches subcommands via argparse."""
    parser = _ContractParser(
        prog="mltgnt",
        description="mltgnt daemon management",
    )
    subparsers = cast(
        "argparse._SubParsersAction[argparse.ArgumentParser]",
        parser.add_subparsers(dest="subcommand"),
    )

    run_parser = subparsers.add_parser("run", help="Start the mltgnt daemon")
    run_parser.add_argument(
        "--components",
        required=True,
        metavar="MODULE:FUNCTION",
        help="Component factory as 'module.path:function_name'",
    )
    run_parser.add_argument(
        "--pid-file",
        default="/tmp/mltgnt_daemon.pid",
        help="Path to PID file (default: /tmp/mltgnt_daemon.pid)",
    )

    memory_module.register(subparsers)
    conversation_module.register(subparsers)
    hub_module.register(subparsers)
    skill_module.register(subparsers)
    persona_module.register(subparsers)
    schema_module.register(subparsers)
    schedule_module.register(subparsers)

    args, extras = parser.parse_known_args(argv)
    if extras:
        _selected_parser(parser, args).error(f"unrecognized arguments: {' '.join(extras)}")

    if args.subcommand is None:
        parser.print_help()
        raise SystemExit(0)

    try:
        if args.subcommand == "run":
            run_module.execute(args)
            return
        if args.subcommand == "memory":
            raise SystemExit(memory_module.execute(args))
        if args.subcommand == "conversation":
            raise SystemExit(conversation_module.execute(args))
        if args.subcommand == "hub":
            raise SystemExit(hub_module.execute(args))
        if args.subcommand == "skill":
            raise SystemExit(skill_module.execute(args))
        if args.subcommand == "persona":
            raise SystemExit(persona_module.execute(args))
        if args.subcommand == "schema":
            raise SystemExit(schema_module.execute(args))
        if args.subcommand == "schedule":
            raise SystemExit(schedule_module.execute(args))
    except MltgntError as exc:
        _report_mltgnt_error(exc)
        raise SystemExit(_exit_code_for_mltgnt_error(exc)) from exc

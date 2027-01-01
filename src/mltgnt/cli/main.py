import argparse
import json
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


_JSON_COMMANDS = frozenset(
    {
        ("skill", "lint"),
        ("skill", "fence"),
        ("skill", "portable"),
        ("schedule", "run-once"),
    }
)


def _json_requested(argv: Optional[list[str]]) -> bool:
    """Return True when ``argv`` selects a JSON-capable command and passes ``--json``."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    if "--json" not in tokens:
        return False
    positionals = [t for t in tokens if not t.startswith("-")]
    return tuple(positionals[:2]) in _JSON_COMMANDS


class _UsageError(Exception):
    def __init__(self, message: str, hint: str) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class _ContractParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise _UsageError(message, f"run '{self.prog} --help'")


def _exit_code_for_mltgnt_error(exc: MltgntError) -> int:
    if isinstance(exc, ConfigError):
        return 2
    if isinstance(exc, DependencyError):
        return 3
    return 1


def _report_error(code: str, message: str, hint: Optional[str], *, as_json: bool) -> None:
    print(f"error[{code}]: {message}", file=sys.stderr)
    if hint is not None:
        print(f"hint: {hint}", file=sys.stderr)
    if as_json:
        payload = {"error": {"code": code, "message": message, "hint": hint}}
        print(json.dumps(payload, ensure_ascii=False))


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

    try:
        args, extras = parser.parse_known_args(argv)
        if extras:
            _selected_parser(parser, args).error(f"unrecognized arguments: {' '.join(extras)}")
    except _UsageError as exc:
        _report_error(USAGE_INVALID, exc.message, exc.hint, as_json=_json_requested(argv))
        raise SystemExit(2) from exc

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
        _report_error(
            exc.code, str(exc), exc.hint, as_json=bool(getattr(args, "json", False))
        )
        raise SystemExit(_exit_code_for_mltgnt_error(exc)) from exc

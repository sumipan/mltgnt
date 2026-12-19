"""mltgnt.cli.persona — persona fence subcommand (Issue #10420)."""

from __future__ import annotations

import argparse
from pathlib import Path

from mltgnt.persona._fence import check_persona_fence


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    persona_parser = subparsers.add_parser("persona", help="Persona commands")
    persona_sub = persona_parser.add_subparsers(dest="persona_cmd", required=True)

    fence_parser = persona_sub.add_parser(
        "fence",
        help="Check host code for unlisted persona name references",
    )
    fence_parser.add_argument(
        "persona_dir",
        help="Root directory of persona .md files",
    )
    fence_parser.add_argument(
        "--ledger",
        required=True,
        help="Ledger file listing allowed (path, persona) pairs",
    )
    fence_parser.add_argument(
        "--code",
        action="append",
        required=True,
        help="Host code file or directory to scan (repeatable)",
    )
    fence_parser.set_defaults(handler=_fence)


def execute(args: argparse.Namespace) -> int:
    return int(args.handler(args))


def _fence(args: argparse.Namespace) -> int:
    lines = check_persona_fence(
        Path(args.persona_dir),
        Path(args.ledger),
        [Path(p) for p in args.code],
        ledger_ref=args.ledger,
        code_refs=list(args.code),
    )
    for line in lines:
        print(line)
    return 1 if lines else 0

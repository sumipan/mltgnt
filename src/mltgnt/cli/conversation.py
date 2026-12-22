"""mltgnt.cli.conversation — conversation store migration subcommands."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mltgnt.conversation.migrate import (
    CODE_KEY_COLLISION,
    CODE_KEY_UNREADABLE,
    migrate_stores,
)


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    conversation_parser = subparsers.add_parser(
        "conversation", help="Conversation store commands"
    )
    conversation_sub = conversation_parser.add_subparsers(dest="conversation_cmd", required=True)

    migrate_parser = conversation_sub.add_parser(
        "migrate",
        help="Migrate conversation stores to the current on-disk key format",
        description=(
            "Rename queue, session, and thread-index entries to reversible storage "
            "keys. Legacy keys split on the first '-' only; spaces containing '-' "
            "cannot be recovered from the key alone."
        ),
    )
    migrate_parser.add_argument("--queue-dir", required=True, type=Path)
    migrate_parser.add_argument("--sessions-dir", required=True, type=Path)
    migrate_parser.add_argument("--thread-index-dir", required=True, type=Path)
    migrate_parser.add_argument(
        "--dry-run", action="store_true", help="Report planned renames without writing"
    )
    migrate_parser.set_defaults(handler=_migrate)


def execute(args: argparse.Namespace) -> int:
    return int(args.handler(args))


def _migrate(args: argparse.Namespace) -> int:
    report = migrate_stores(
        args.queue_dir,
        args.sessions_dir,
        args.thread_index_dir,
        dry_run=args.dry_run,
    )
    for name in report.unreadable:
        print(f"error[{CODE_KEY_UNREADABLE}]: unreadable: {name}", file=sys.stderr)
    if report.unreadable:
        print(
            "hint: rename or move these entries out of the store directory by hand, "
            "then rerun the command",
            file=sys.stderr,
        )
    for old, new in report.collisions:
        print(f"error[{CODE_KEY_COLLISION}]: collision: {old} -> {new} (exists)", file=sys.stderr)
    if report.collisions:
        print(
            "hint: merge or remove one of the two entries by hand, then rerun the command",
            file=sys.stderr,
        )
    print(f"unchanged: {report.unchanged}")
    print(f"rename: {len(report.renames)}")
    print(f"unreadable: {len(report.unreadable)}")
    print(f"collision: {len(report.collisions)}")
    if report.unreadable or report.collisions:
        return 1
    for old, new, conversation_id in report.renames:
        suffix = f" ({conversation_id})" if conversation_id else ""
        print(f"  {old} -> {new}{suffix}")
    for backup in report.backups:
        print(f"backup: {backup}")
    return 0

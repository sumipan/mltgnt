"""mltgnt.cli.memory — memory dream show/forget and migrate subcommands."""
from __future__ import annotations

import argparse
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mltgnt.exceptions import ConfigError, MltgntError
from mltgnt.memory.dream import DreamSummary, read_dream, write_dream


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    memory_parser = subparsers.add_parser("memory", help="Memory management commands")
    memory_sub = memory_parser.add_subparsers(dest="memory_cmd", required=True)

    dream_parser = memory_sub.add_parser("dream", help="Dream summary commands")
    dream_sub = dream_parser.add_subparsers(dest="dream_cmd", required=True)

    show_parser = dream_sub.add_parser("show", help="Show dream summary for a persona")
    show_parser.add_argument("persona", help="Persona name/stem")
    show_parser.add_argument(
        "--chat-dir",
        required=True,
        help="Parent path of persona directories",
    )
    show_parser.set_defaults(handler=_show)

    forget_parser = dream_sub.add_parser("forget", help="Remove a dream category")
    forget_parser.add_argument("persona", help="Persona name/stem")
    forget_parser.add_argument(
        "--category",
        required=True,
        help="Category name to remove",
    )
    forget_parser.add_argument(
        "--chat-dir",
        required=True,
        help="Parent path of persona directories",
    )
    forget_parser.set_defaults(handler=_forget)

    migrate_parser = memory_sub.add_parser(
        "migrate", help="Migrate a memory store to the current storage format"
    )
    migrate_parser.add_argument(
        "--chat-dir",
        required=True,
        help="Memory store directory (parent of persona memory)",
    )
    migrate_parser.add_argument(
        "--timezone",
        required=True,
        help="IANA timezone for timestamps stored without one (UTC or an Area/City name)",
    )
    migrate_parser.add_argument(
        "--dry-run", action="store_true", help="Report counts without writing"
    )
    migrate_parser.add_argument(
        "--skip-unreadable",
        action="store_true",
        help="Move unreadable lines to <file>.unreadable.jsonl instead of stopping",
    )
    migrate_parser.set_defaults(handler=_migrate)


def execute(args: argparse.Namespace) -> int:
    return int(args.handler(args))


def _persona_dir(chat_dir: str, persona: str) -> Path:
    return Path(chat_dir) / persona


def _show(args: argparse.Namespace) -> int:
    persona_dir = _persona_dir(args.chat_dir, args.persona)
    summary = read_dream(persona_dir)
    if summary is None:
        print(f"No dream summary found for {args.persona}")
        return 0

    for section in summary.sections:
        print(f"=== {section.category} (source_entries: {section.source_entries}) ===")
        print(section.content)
        print()
    return 0


def _forget(args: argparse.Namespace) -> int:
    persona_dir = _persona_dir(args.chat_dir, args.persona)
    summary = read_dream(persona_dir)
    if summary is None:
        raise MltgntError(
            f"no dream summary found for {args.persona}",
            code="DREAM_NOT_FOUND",
            hint=f"check --chat-dir; expected a dream summary under {persona_dir}",
        )

    remaining = [s for s in summary.sections if s.category != args.category]
    if len(remaining) == len(summary.sections):
        raise MltgntError(
            f"category not found: {args.category}",
            code="DREAM_CATEGORY_NOT_FOUND",
            hint="available categories: "
            + ", ".join(s.category for s in summary.sections),
        )

    updated = DreamSummary(
        persona=summary.persona,
        sections=remaining,
        updated_at=summary.updated_at,
    )
    write_dream(persona_dir, updated)
    print(f"Removed category '{args.category}' from dream summary for {args.persona}")
    return 0


def _migrate(args: argparse.Namespace) -> int:
    from mltgnt.memory.migrate import migrate_store

    try:
        tz = ZoneInfo(args.timezone)
    except (ZoneInfoNotFoundError, ValueError, ImportError) as exc:
        raise ConfigError(
            f"unknown timezone: {args.timezone}",
            hint="pass an IANA timezone name: UTC or the Area/City form",
        ) from exc
    try:
        report = migrate_store(
            Path(args.chat_dir),
            tz,
            dry_run=args.dry_run,
            skip_unreadable=args.skip_unreadable,
        )
    except FileNotFoundError as exc:
        raise MltgntError(
            str(exc),
            code="MEMORY_STORE_NOT_FOUND",
            hint="pass an existing memory store directory with --chat-dir",
        ) from exc
    print(report.render())
    return 1 if report.stopped and not report.dry_run else 0

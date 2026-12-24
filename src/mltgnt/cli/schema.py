"""mltgnt.cli.schema — show bundled JSON Schema documents."""

from __future__ import annotations

import argparse
import json
from importlib.resources import files
from typing import Any

from mltgnt.skill.schema import load_schema

_SCHEMA_CHOICES = ("skill-frontmatter", "hub-server-config", "persona-frontmatter", "schedule")


def _load_bundled_schema(name: str) -> dict[str, Any]:
    text = files("mltgnt.schemas").joinpath(f"{name}.schema.json").read_text(encoding="utf-8")
    return json.loads(text)  # type: ignore[no-any-return]


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    schema_parser = subparsers.add_parser("schema", help="Bundled JSON Schema commands")
    schema_sub = schema_parser.add_subparsers(dest="schema_cmd", required=True)

    show_parser = schema_sub.add_parser("show", help="Print a bundled JSON Schema")
    show_parser.add_argument(
        "name",
        choices=_SCHEMA_CHOICES,
        help="Schema name",
    )


def execute(args: argparse.Namespace) -> int:
    if args.schema_cmd == "show" and args.name == "skill-frontmatter":
        print(json.dumps(load_schema(), indent=2, ensure_ascii=False))
        return 0
    if args.schema_cmd == "show" and args.name == "hub-server-config":
        print(json.dumps(_load_bundled_schema("hub-server-config"), indent=2, ensure_ascii=False))
        return 0
    if args.schema_cmd == "show" and args.name == "persona-frontmatter":
        print(json.dumps(_load_bundled_schema("persona-frontmatter"), indent=2, ensure_ascii=False))
        return 0
    if args.schema_cmd == "show" and args.name == "schedule":
        print(json.dumps(_load_bundled_schema("schedule"), indent=2, ensure_ascii=False))
        return 0
    return 1

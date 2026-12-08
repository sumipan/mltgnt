"""Patrol speak-skill reply contract."""
from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Reply:
    targets: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class Violation:
    code: str
    missing: tuple[str, ...] = ()


def parse_reply(
    raw: str,
    eligible_ids: tuple[str, ...],
    text_max_chars: int,
    *,
    cover_all: bool = False,
) -> Reply | Violation:
    if not raw or not raw.strip():
        return Violation("empty")

    lines = raw.splitlines()
    targets_line_idxs = [
        i for i, line in enumerate(lines) if line.startswith("PATROL_TARGETS:")
    ]
    if len(targets_line_idxs) != 1 or targets_line_idxs[0] != 0:
        return Violation("targets_count")

    targets_raw = lines[0][len("PATROL_TARGETS:") :].strip()
    try:
        parsed = json.loads(targets_raw)
    except json.JSONDecodeError:
        return Violation("targets_json")
    if not isinstance(parsed, list):
        return Violation("targets_json")

    target_ids: list[str] = []
    for item in parsed:
        if not isinstance(item, str):
            return Violation("targets_json")
        target_ids.append(item)

    if len(target_ids) != len(set(target_ids)):
        return Violation("targets_duplicate")

    body = "\n".join(lines[1:]).strip()
    eligible = set(eligible_ids)

    if not target_ids:
        if body:
            return Violation("silent_with_text")
        if cover_all and eligible_ids:
            return Violation("targets_incomplete", missing=eligible_ids)
        return Reply(targets=(), text="")

    for tid in target_ids:
        if tid not in eligible:
            return Violation("target_not_allowed")

    if cover_all and eligible_ids:
        missing = tuple(tid for tid in eligible_ids if tid not in set(target_ids))
        if missing:
            return Violation("targets_incomplete", missing=missing)

    if not body:
        return Violation("text_empty")
    if len(body) > text_max_chars:
        return Violation("text_too_long")

    return Reply(targets=tuple(target_ids), text=body)

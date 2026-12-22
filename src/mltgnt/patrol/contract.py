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


_TARGET_SEPARATORS = frozenset(",[]'\"`")
_TARGET_SEPARATOR_CODEPOINTS = frozenset({0x3001})


def _separator_only_remainder(text: str) -> bool:
    return all(
        ch.isspace()
        or ch in _TARGET_SEPARATORS
        or ord(ch) in _TARGET_SEPARATOR_CODEPOINTS
        for ch in text
    )


def _targets_from_candidate_match(
    targets_raw: str, eligible_ids: tuple[str, ...]
) -> tuple[str, ...] | None:
    if not targets_raw:
        return ()
    if not eligible_ids:
        return () if _separator_only_remainder(targets_raw) else None

    order = sorted(
        enumerate(eligible_ids),
        key=lambda pair: (-len(pair[1]), pair[0]),
    )
    spans: list[tuple[int, int, str]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(start < e and end > s for s, e, _ in spans)

    for _, tid in order:
        pos = 0
        while True:
            found = targets_raw.find(tid, pos)
            if found < 0:
                break
            end = found + len(tid)
            if not _overlaps(found, end):
                spans.append((found, end, tid))
            pos = found + 1

    if not spans:
        return () if _separator_only_remainder(targets_raw) else None

    spans.sort(key=lambda item: item[0])
    covered = [False] * len(targets_raw)
    for start, end, _ in spans:
        for i in range(start, end):
            covered[i] = True
    remainder = "".join(
        ch for i, ch in enumerate(targets_raw) if not covered[i]
    )
    if not _separator_only_remainder(remainder):
        return None
    return tuple(tid for _, _, tid in spans)


def parse_reply(
    raw: str,
    eligible_ids: tuple[str, ...],
    text_max_chars: int,
    *,
    cover_all: bool = False,
    proposal_count: int = 0,
) -> Reply | Violation:
    if not raw or not raw.strip():
        return Violation("empty")

    lines = raw.splitlines()
    targets_line_idxs = [
        i for i, line in enumerate(lines) if line.startswith("PATROL_TARGETS:")
    ]
    if len(targets_line_idxs) != 1:
        return Violation("targets_count")

    targets_line_idx = targets_line_idxs[0]
    targets_raw = lines[targets_line_idx][len("PATROL_TARGETS:") :].strip()
    body = "\n".join(lines[targets_line_idx + 1 :]).strip()

    target_ids: list[str]
    try:
        parsed = json.loads(targets_raw)
    except json.JSONDecodeError:
        matched = _targets_from_candidate_match(targets_raw, eligible_ids)
        if matched is None:
            return Violation("targets_json")
        target_ids = list(matched)
    else:
        if not isinstance(parsed, list):
            return Violation("targets_json")
        target_ids = []
        for item in parsed:
            if not isinstance(item, str):
                return Violation("targets_json")
            target_ids.append(item)

    if len(target_ids) != len(set(target_ids)):
        return Violation("targets_duplicate")

    eligible = set(eligible_ids)

    if proposal_count > 1:
        return Violation("approval_count")
    if not target_ids and proposal_count >= 1:
        return Violation("approval_silent")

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

"""mltgnt.memory.reflect_job — episode collection, batching and state for the memory_reflect action."""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from mltgnt._atomic_write import atomic_write_text
from mltgnt.memory._commit import DEFAULT_COMMIT_DEBOUNCE_SEC, schedule_commit
from mltgnt.memory._format import (
    MemoryEntry,
    entry_to_json,
    format_timestamp,
    parse_jsonl,
    parse_timestamp,
    require_store_version,
)

__all__ = [
    "advance_state",
    "collect_new_episodes",
    "load_reflect_state",
    "persona_stems",
    "record_failure",
    "save_reflect_state",
    "select_batch",
]

_REFLECT_STATE_COMMIT_PERSONA = "reflect-state"


_log = logging.getLogger(__name__)


def load_reflect_state(path: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as exc:
        _log.warning(
            "reflect state %s is not valid JSON (%s); ignoring it. "
            "The next save overwrites the file; repair or remove it.",
            path,
            exc,
        )
        return {}
    if not isinstance(data, dict):
        _log.warning(
            "reflect state %s is a JSON %s, not an object; ignoring it. "
            "The next save overwrites the file; repair or remove it.",
            path,
            type(data).__name__,
        )
        return {}
    return data


def save_reflect_state(
    path: Path,
    state: dict[str, dict[str, Any]],
    *,
    commit_debounce_sec: float | None = DEFAULT_COMMIT_DEBOUNCE_SEC,
) -> None:
    atomic_write_text(
        path,
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    schedule_commit(
        path,
        _REFLECT_STATE_COMMIT_PERSONA,
        "reflect",
        debounce_sec=commit_debounce_sec,
    )


def _persona_dirs(memory_dir: Path) -> list[Path]:
    if not memory_dir.is_dir():
        return []
    return sorted(
        d for d in memory_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name != "archive"
    )


def persona_stems(memory_dir: Path) -> list[str]:
    """Persona directory names under the memory store root."""
    return [d.name for d in _persona_dirs(memory_dir)]


def select_batch(
    episodes: Sequence[MemoryEntry],
    max_chars: int,
) -> tuple[list[MemoryEntry], int]:
    """Take oldest episodes up to ``max_chars`` total content length.

    Does not split a same-timestamp group unless it is the first group and
    alone exceeds ``max_chars`` (then the whole first group is taken).
    """
    if not episodes or max_chars <= 0:
        return [], len(episodes)

    groups: list[list[MemoryEntry]] = []
    for entry in episodes:
        if groups and groups[-1][0].ts == entry.ts:
            groups[-1].append(entry)
        else:
            groups.append([entry])

    taken: list[MemoryEntry] = []
    char_total = 0
    for index, group in enumerate(groups):
        group_chars = sum(len(e.content) for e in group)
        if index == 0 and group_chars > max_chars:
            return list(group), len(episodes) - len(group)
        if char_total + group_chars > max_chars:
            break
        taken.extend(group)
        char_total += group_chars

    return taken, len(episodes) - len(taken)


def advance_state(
    persona_state: Mapping[str, Any],
    taken: Sequence[MemoryEntry],
) -> dict[str, Any]:
    """Advance ``last_ts`` / ``last_keys`` after a successful reflection batch."""
    if not taken:
        raise ValueError("taken must not be empty")
    last_instant = max(e.ts for e in taken)
    new_ts = format_timestamp(last_instant)
    keys_at_last = [
        _episode_key(_episode_row(e)) for e in taken if e.ts == last_instant
    ]
    prev_last_ts = persona_state.get("last_ts")
    prev_last_keys = list(persona_state.get("last_keys") or [])
    if prev_last_ts is not None and parse_timestamp(prev_last_ts) == last_instant:
        merged: list[str] = []
        seen: set[str] = set()
        for key in prev_last_keys + keys_at_last:
            if key in seen:
                continue
            seen.add(key)
            merged.append(key)
        new_last_keys = merged
    else:
        new_last_keys = keys_at_last
    return {
        "last_ts": new_ts,
        "last_keys": new_last_keys,
        "failures": 0,
    }


def record_failure(persona_state: Mapping[str, Any]) -> dict[str, Any]:
    """Increment ``failures`` without advancing cursor fields."""
    return {
        "last_ts": persona_state.get("last_ts"),
        "last_keys": list(persona_state.get("last_keys") or []),
        "failures": int(persona_state.get("failures", 0)) + 1,
    }


def _episode_key(entry: Mapping[str, Any]) -> str:
    """Identity of a stored episode row: its ``key``, else a hash of ts/role/content."""
    key = entry.get("key")
    if key:
        return str(key)
    parts = (
        str(entry.get("ts") or ""),
        str(entry.get("role") or ""),
        str(entry.get("content") or ""),
    )
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()


def _episode_row(entry: MemoryEntry) -> dict[str, Any]:
    """JSON-ready stored form of an episode."""
    row: dict[str, Any] = json.loads(entry_to_json(entry))
    return row


def collect_new_episodes(
    persona_dir: Path,
    last_ts: str | None,
    *,
    seen_keys: Collection[str] = (),
) -> list[MemoryEntry]:
    """Episodes after ``last_ts`` (stored form), plus unseen ones at exactly ``last_ts``.

    Times are compared as instants, so ``last_ts`` and the episodes may carry
    different UTC offsets.
    """
    require_store_version(persona_dir.parent)
    all_entries = parse_jsonl(persona_dir / "episodes.jsonl")
    if last_ts is None:
        return all_entries
    last = parse_timestamp(last_ts)
    seen = set(seen_keys)
    return [
        entry
        for entry in all_entries
        if entry.ts > last or entry.ts == last and _episode_key(_episode_row(entry)) not in seen
    ]

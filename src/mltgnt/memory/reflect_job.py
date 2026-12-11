"""mltgnt.memory.reflect_job — deterministic collect / validate / apply steps of the reflection job."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from mltgnt.memory._commit import DEFAULT_COMMIT_DEBOUNCE_SEC, schedule_commit
from mltgnt.memory._format import (
    MemoryEntry,
    entry_to_json,
    format_timestamp,
    parse_jsonl,
    parse_timestamp,
    require_store_version,
    to_storage_datetime,
)
from mltgnt.memory.archive import archive_episodes
from mltgnt.memory.reflection import (
    ReflectionParseError,
    apply_reflection,
    parse_reflection,
)
from mltgnt.memory.semantic import SemanticStore

__all__ = [
    "COLLECT_VERSION",
    "LLM_VERSION",
    "apply_from_payloads",
    "build_collect_payload",
    "collect_new_episodes",
    "load_reflect_state",
    "validate_llm_payload",
]

COLLECT_VERSION = 1
LLM_VERSION = 1

_log = logging.getLogger(__name__)

_REFLECT_STATE_COMMIT_PERSONA = "reflect-state"


def load_reflect_state(path: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def save_reflect_state(
    path: Path,
    state: dict[str, dict[str, Any]],
    *,
    commit_debounce_sec: float | None = DEFAULT_COMMIT_DEBOUNCE_SEC,
) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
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


def build_collect_payload(
    memory_dir: Path,
    *,
    state_file: Path,
    now: datetime,
    persona_filter: Sequence[str] | None = None,
) -> dict[str, Any]:
    require_store_version(memory_dir)
    state = load_reflect_state(state_file)
    items: list[dict[str, Any]] = []
    for persona_dir in _persona_dirs(memory_dir):
        stem = persona_dir.name
        if persona_filter and stem not in persona_filter:
            continue
        archive_episodes(persona_dir, now=now)
        persona_state = state.get(stem) or {}
        last_ts = persona_state.get("last_ts")
        last_keys = persona_state.get("last_keys") or []
        episodes = collect_new_episodes(persona_dir, last_ts, seen_keys=last_keys)
        if not episodes:
            continue
        store = SemanticStore(persona_dir / "semantic.jsonl", persona_stem=stem)
        active = store.active()
        items.append(
            {
                "persona": stem,
                "episodes": [_episode_row(e) for e in episodes],
                "active": [a.to_dict() for a in active],
            }
        )
    return {"version": COLLECT_VERSION, "items": items}


def validate_llm_payload(
    collect: dict[str, Any],
    llm: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    if llm.get("version") != LLM_VERSION:
        raise ValueError("llm version mismatch")
    if collect.get("version") != COLLECT_VERSION:
        raise ValueError("collect version mismatch")

    need = sorted(
        str(i["persona"])
        for i in collect.get("items") or []
        if isinstance(i, dict) and i.get("persona")
    )
    llm_items = llm.get("items")
    if not isinstance(llm_items, list):
        raise ValueError("llm.items must be a list")

    by_persona: dict[str, dict[str, Any]] = {}
    for row in llm_items:
        if not isinstance(row, dict):
            raise ValueError("llm item must be object")
        persona = row.get("persona")
        if not isinstance(persona, str) or not persona:
            raise ValueError("persona required")
        if persona in by_persona:
            raise ValueError(f"duplicate persona: {persona}")
        by_persona[persona] = row

    got = sorted(by_persona)
    if got != need:
        raise ValueError(f"persona set mismatch: expected {need}, got {got}")
    return by_persona


def _apply_one_persona(
    stem: str,
    persona_dir: Path,
    persona_state: dict[str, Any],
    llm_row: dict[str, Any],
    *,
    collect_row: dict[str, Any],
    now: datetime,
    dry_run: bool,
    failure_threshold: int,
    on_failure: Callable[[str, int, str], None] | None,
    commit_debounce_sec: float | None,
) -> tuple[bool, dict[str, Any]]:
    last_ts = persona_state.get("last_ts")
    prev_last_keys = list(persona_state.get("last_keys") or [])
    episodes_raw = collect_row.get("episodes") or []
    if not episodes_raw:
        return True, {
            "last_ts": last_ts,
            "last_keys": prev_last_keys,
            "failures": 0,
        }

    if dry_run:
        _log.info("dry-run: would reflect %d episodes for %s", len(episodes_raw), stem)
        return True, persona_state

    store = SemanticStore(
        persona_dir / "semantic.jsonl",
        persona_stem=stem,
        commit_debounce_sec=commit_debounce_sec,
    )
    ts = to_storage_datetime(now)
    run_id = f"{ts.strftime('%Y%m%dT%H%M')}-{stem}"
    reflection_body = json.dumps(
        {
            "reflection": llm_row.get("reflection", ""),
            "add": llm_row.get("add") or [],
            "supersede": llm_row.get("supersede") or [],
        },
        ensure_ascii=False,
    )

    try:
        reflection = parse_reflection(reflection_body)
        apply_reflection(store, reflection, run_id=run_id, ts=ts)
        prev_last = parse_timestamp(last_ts) if last_ts else None

        ts_keys: list[tuple[datetime, str]] = [
            (parse_timestamp(str(row.get("ts") or "")), _episode_key(row))
            for row in episodes_raw
            if isinstance(row, dict)
        ]

        if not ts_keys:
            _log.info("reflected %s: %d episodes", stem, len(episodes_raw))
            return True, {
                "last_ts": last_ts,
                "last_keys": prev_last_keys,
                "failures": 0,
            }

        new_last = max(t for t, _ in ts_keys)
        new_ts = format_timestamp(new_last)
        keys_at_last = [k for t, k in ts_keys if t == new_last]
        if prev_last is not None and new_last == prev_last:
            merged: list[str] = []
            seen_k: set[str] = set()
            for key in prev_last_keys + keys_at_last:
                if key in seen_k:
                    continue
                seen_k.add(key)
                merged.append(key)
            new_last_keys = merged
        else:
            new_last_keys = keys_at_last

        _log.info("reflected %s: %d episodes", stem, len(episodes_raw))
        return True, {
            "last_ts": new_ts,
            "last_keys": new_last_keys,
            "failures": 0,
        }

    except (ReflectionParseError, Exception) as e:
        failures = int(persona_state.get("failures", 0)) + 1
        err_line = str(e).splitlines()[0] if str(e) else "unknown error"
        _log.error("reflect failed for %s (failures=%d): %s", stem, failures, err_line)
        if failures == failure_threshold and on_failure is not None:
            on_failure(stem, failures, err_line)
        return False, {
            "last_ts": last_ts,
            "last_keys": prev_last_keys,
            "failures": failures,
        }


def apply_from_payloads(
    collect: dict[str, Any],
    llm: dict[str, Any],
    *,
    memory_dir: Path,
    state_file: Path,
    now: datetime,
    dry_run: bool = False,
    failure_threshold: int = 3,
    on_failure: Callable[[str, int, str], None] | None = None,
    commit_debounce_sec: float | None = DEFAULT_COMMIT_DEBOUNCE_SEC,
) -> tuple[bool, str | None]:
    try:
        by_persona = validate_llm_payload(collect, llm)
    except ValueError as e:
        return False, str(e)

    require_store_version(memory_dir)
    state = load_reflect_state(state_file)
    any_failure = False
    collect_by_stem = {
        str(row["persona"]): row
        for row in collect.get("items") or []
        if isinstance(row, dict) and row.get("persona")
    }

    for stem, llm_row in by_persona.items():
        persona_dir = memory_dir / stem
        persona_state = state.get(stem, {"last_ts": None, "failures": 0})
        success, updated = _apply_one_persona(
            stem,
            persona_dir,
            persona_state,
            llm_row,
            collect_row=collect_by_stem[stem],
            now=now,
            dry_run=dry_run,
            failure_threshold=failure_threshold,
            on_failure=on_failure,
            commit_debounce_sec=commit_debounce_sec,
        )
        state[stem] = updated
        if not success:
            any_failure = True

    if not dry_run:
        save_reflect_state(state_file, state, commit_debounce_sec=commit_debounce_sec)

    return not any_failure, None

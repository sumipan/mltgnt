"""mltgnt.memory.reflect_job — deterministic collect / validate / apply steps of the reflection job."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from mltgnt.memory._commit import DEFAULT_COMMIT_DEBOUNCE_SEC, schedule_commit
from mltgnt.memory._format import (
    MemoryEntry,
    format_timestamp,
    parse_jsonl,
    parse_timestamp,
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


def _episode_key(entry: Mapping[str, Any]) -> str:
    dedupe = entry.get("dedupe_key")
    if dedupe:
        return str(dedupe)
    parts = (
        str(entry.get("timestamp") or ""),
        str(entry.get("role") or ""),
        str(entry.get("content") or ""),
    )
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()


def _minute_floor(dt: datetime) -> datetime:
    return dt.replace(second=0, microsecond=0)


def collect_new_episodes(
    persona_dir: Path,
    last_ts: str | None,
    *,
    seen_keys: Collection[str] = (),
) -> list[MemoryEntry]:
    ep_path = persona_dir / "episodes.jsonl"
    if not ep_path.exists():
        return []
    all_entries = parse_jsonl(ep_path)
    if last_ts is None:
        return all_entries
    last_parsed = parse_timestamp(last_ts)
    if last_parsed is None:
        return all_entries

    last_minute = _minute_floor(last_parsed)
    seen = set(seen_keys)
    collected: list[MemoryEntry] = []
    unparseable = 0
    for entry in all_entries:
        ep_parsed = parse_timestamp(entry.timestamp)
        if ep_parsed is None:
            unparseable += 1
            collected.append(entry)
            continue
        ep_minute = _minute_floor(ep_parsed)
        key = _episode_key(asdict(entry))
        if ep_minute > last_minute or ep_minute == last_minute and key not in seen:
            collected.append(entry)
    if unparseable:
        _log.warning(
            "reflect collect: %d episode(s) with unparseable timestamp in %s",
            unparseable,
            persona_dir.name,
        )
    return collected


def build_collect_payload(
    memory_dir: Path,
    *,
    state_file: Path,
    now: datetime,
    persona_filter: Sequence[str] | None = None,
) -> dict[str, Any]:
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
                "episodes": [asdict(e) for e in episodes],
                "active": [asdict(a) for a in active],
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
    local_now = now.astimezone() if now.tzinfo is not None else now
    run_id = f"{local_now.strftime('%Y%m%dT%H%M')}-{stem}"
    ts = local_now.strftime("%Y-%m-%d %H:%M")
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
        prev_last_minute = None
        if last_ts:
            prev_parsed = parse_timestamp(last_ts)
            if prev_parsed is not None:
                prev_last_minute = _minute_floor(prev_parsed)

        minute_keys: list[tuple[datetime, str]] = []
        for row in episodes_raw:
            if not isinstance(row, dict):
                continue
            ep_parsed = parse_timestamp(str(row.get("timestamp") or ""))
            if ep_parsed is None:
                continue
            minute_keys.append((_minute_floor(ep_parsed), _episode_key(row)))

        if not minute_keys:
            _log.info("reflected %s: %d episodes", stem, len(episodes_raw))
            return True, {
                "last_ts": last_ts,
                "last_keys": prev_last_keys,
                "failures": 0,
            }

        new_minute = max(m for m, _ in minute_keys)
        new_ts = format_timestamp(new_minute)
        keys_at_minute = [k for m, k in minute_keys if m == new_minute]
        if prev_last_minute is not None and new_minute == prev_last_minute:
            merged: list[str] = []
            seen_k: set[str] = set()
            for key in prev_last_keys + keys_at_minute:
                if key in seen_k:
                    continue
                seen_k.add(key)
                merged.append(key)
            new_last_keys = merged
        else:
            new_last_keys = keys_at_minute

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

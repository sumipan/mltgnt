"""mltgnt.memory.context — deterministic memory context assembly."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

from mltgnt.config.language import LanguagePack
from mltgnt.memory._format import (
    MemoryEntry,
    assemble_entries_text,
    parse_jsonl,
    parse_timestamp,
)
from mltgnt.memory.core_render import render_core
from mltgnt.memory.semantic import SemanticStore

__all__: list[str] = []

_log = logging.getLogger(__name__)

_DEFAULT_CORE_HEADING = "## Memory (core)"
_DEFAULT_THREAD_TAIL_HEADING = "## Recent turns in this thread"
_DEFAULT_RECENT_HEADING = "## Recent conversations (other threads)"


def _thread_needle(*, space_id: str | None, thread_key: str) -> str:
    if space_id is None:
        return f":{thread_key}:"
    return f":{space_id}:{thread_key}:"


def thread_tail_text(
    episodes_path: Path,
    *,
    space_id: str | None,
    thread_key: str,
    max_entries: int,
) -> str:
    """Return the tail of episodic lines for one thread.

    Matching uses a substring of ``dedupe_key`` that aligns with
    ``mltgnt.memory.turn_records.direct_dedupe_base()`` as
    ``<prefix>:<space_id>:<thread_key>:<message_id>`` (``space_id`` omitted
    when None: ``:<thread_key>:`` only).
    """
    if max_entries <= 0 or not thread_key or not episodes_path.exists():
        return ""
    needle = _thread_needle(space_id=space_id, thread_key=thread_key)
    entries = [e for e in parse_jsonl(episodes_path) if needle in (e.dedupe_key or "")]
    if not entries:
        return ""
    return assemble_entries_text(entries[-max_entries:]).strip()


def _naive_local(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        return dt.astimezone().replace(tzinfo=None)
    return dt


def _thread_group_key(dedupe_key: str | None) -> str:
    return (dedupe_key or "").rsplit(":", 2)[0]


def _cap_entries_per_thread(
    entries: list[MemoryEntry],
    per_thread_entries: int,
) -> list[MemoryEntry]:
    if per_thread_entries <= 0:
        return entries
    counts: dict[str, int] = {}
    kept_rev: list[MemoryEntry] = []
    for entry in reversed(entries):
        group = _thread_group_key(entry.dedupe_key)
        seen = counts.get(group, 0)
        if seen >= per_thread_entries:
            continue
        counts[group] = seen + 1
        kept_rev.append(entry)
    return list(reversed(kept_rev))


def recent_episodes_text(
    episodes_path: Path,
    *,
    since: datetime,
    max_entries: int,
    exclude_thread_key: str | None = None,
    peer: str | None = None,
    per_thread_entries: int = 0,
) -> str:
    """Return recent episodic lines since ``since``, optionally excluding one thread."""
    if max_entries <= 0 or not episodes_path.exists():
        return ""
    exclude_needle = f":{exclude_thread_key}:" if exclude_thread_key else None
    since_local = _naive_local(since)
    selected = []
    skipped_unparseable = 0
    first_skipped: str | None = None
    for entry in parse_jsonl(episodes_path):
        if exclude_needle and exclude_needle in (entry.dedupe_key or ""):
            continue
        parsed = parse_timestamp(entry.timestamp)
        if parsed is None:
            skipped_unparseable += 1
            if first_skipped is None:
                first_skipped = entry.timestamp
            continue
        if parsed < since_local:
            continue
        if peer is not None and (entry.peer is None or entry.peer != peer):
            continue
        selected.append(entry)
    if skipped_unparseable:
        _log.debug(
            "skipped %d episodic entries with unparseable timestamps; first=%r",
            skipped_unparseable,
            first_skipped,
        )
    selected = _cap_entries_per_thread(selected, per_thread_entries)
    if not selected:
        return ""
    return assemble_entries_text(selected[-max_entries:]).strip()


def _resolve_heading(
    explicit: str | None,
    pack: LanguagePack | None,
    pack_attr: str,
    default: str,
) -> str:
    if explicit is not None:
        return explicit
    if pack is not None:
        heading: str = getattr(pack, pack_attr)
        return heading
    return default


def build_memory_context(
    persona_dir: Path,
    *,
    persona_stem: str,
    space_id: str | None,
    thread_key: str | None,
    core_max_bytes: int = 4096,
    thread_tail_entries: int = 5,
    recent_hours: int = 0,
    recent_entries: int = 0,
    recent_peer: str | None = None,
    recent_per_thread_entries: int = 0,
    now: datetime | None = None,
    pack: LanguagePack | None = None,
    core_heading: str | None = None,
    thread_tail_heading: str | None = None,
    recent_heading: str | None = None,
) -> str:
    """Assemble semantic core and optional episodic sections (no LLM)."""
    parts: list[str] = []

    core_heading_resolved = _resolve_heading(
        core_heading, pack, "memory_core_heading", _DEFAULT_CORE_HEADING,
    )
    thread_heading_resolved = _resolve_heading(
        thread_tail_heading, pack, "memory_thread_tail_heading", _DEFAULT_THREAD_TAIL_HEADING,
    )
    recent_heading_resolved = _resolve_heading(
        recent_heading, pack, "memory_recent_heading", _DEFAULT_RECENT_HEADING,
    )

    store = SemanticStore(persona_dir / "semantic.jsonl", persona_stem=persona_stem)
    core = render_core(store.active(), max_bytes=core_max_bytes, heading=core_heading_resolved)
    if core:
        parts.append(core)

    episodes_path = persona_dir / "episodes.jsonl"
    if thread_key and thread_tail_entries > 0:
        tail = thread_tail_text(
            episodes_path,
            space_id=space_id,
            thread_key=thread_key,
            max_entries=thread_tail_entries,
        )
        if tail:
            parts.append(f"{thread_heading_resolved}\n{tail}")

    if recent_hours > 0 and recent_entries > 0:
        anchor = now or datetime.now()
        recent = recent_episodes_text(
            episodes_path,
            since=anchor - timedelta(hours=recent_hours),
            max_entries=recent_entries,
            exclude_thread_key=thread_key,
            peer=recent_peer,
            per_thread_entries=recent_per_thread_entries,
        )
        if recent:
            parts.append(f"{recent_heading_resolved}\n{recent}")

    if not parts:
        return ""
    return "\n\n".join(parts)

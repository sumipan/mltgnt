"""mltgnt.memory.context — deterministic memory context assembly."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

from mltgnt.config.language import LanguagePack
from mltgnt.memory._format import (
    MemoryEntry,
    assemble_entries_text,
    entry_matches_thread,
    parse_jsonl,
    require_store_version,
    thread_group_key,
)
from mltgnt.memory.core_render import render_core
from mltgnt.memory.semantic import SemanticStore

__all__: list[str] = []

_log = logging.getLogger(__name__)


def _chat_memory_dir_for_episodes(episodes_path: Path) -> Path:
    if episodes_path.name == "episodes.jsonl":
        return episodes_path.parent.parent
    return episodes_path.parent


_DEFAULT_CORE_HEADING = "## Memory (core)"
_DEFAULT_THREAD_TAIL_HEADING = "## Recent turns in this thread"
_DEFAULT_RECENT_HEADING = "## Recent conversations (other threads)"


def thread_tail_text(
    episodes_path: Path,
    *,
    space_id: str | None,
    thread_key: str,
    max_entries: int,
) -> str:
    """Return the tail of episodic lines for one thread (``ref`` equality)."""
    if max_entries <= 0 or not thread_key or not episodes_path.exists():
        return ""
    require_store_version(_chat_memory_dir_for_episodes(episodes_path))
    entries = [
        e
        for e in parse_jsonl(episodes_path)
        if entry_matches_thread(e, space_id=space_id, thread_key=thread_key)
    ]
    if not entries:
        return ""
    return assemble_entries_text(entries[-max_entries:]).strip()


def _cap_entries_per_thread(
    entries: list[MemoryEntry],
    per_thread_entries: int,
) -> list[MemoryEntry]:
    if per_thread_entries <= 0:
        return entries
    counts: dict[str, int] = {}
    kept_rev: list[MemoryEntry] = []
    for entry in reversed(entries):
        group = thread_group_key(entry)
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
    exclude_space_id: str | None = None,
    peer: str | None = None,
    per_thread_entries: int = 0,
) -> str:
    """Return recent episodic lines since ``since``, optionally excluding one thread."""
    if max_entries <= 0 or not episodes_path.exists():
        return ""
    require_store_version(_chat_memory_dir_for_episodes(episodes_path))
    if since.tzinfo is None:
        since = since.replace(tzinfo=datetime.now().astimezone().tzinfo)
    selected = []
    for entry in parse_jsonl(episodes_path):
        if exclude_thread_key and entry_matches_thread(
            entry,
            space_id=exclude_space_id,
            thread_key=exclude_thread_key,
        ):
            continue
        if entry.ts < since:
            continue
        if peer is not None and (entry.peer is None or entry.peer != peer):
            continue
        selected.append(entry)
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
        anchor = now or datetime.now().astimezone()
        if anchor.tzinfo is None:
            anchor = anchor.replace(tzinfo=datetime.now().astimezone().tzinfo)
        recent = recent_episodes_text(
            episodes_path,
            since=anchor - timedelta(hours=recent_hours),
            max_entries=recent_entries,
            exclude_thread_key=thread_key,
            exclude_space_id=space_id,
            peer=recent_peer,
            per_thread_entries=recent_per_thread_entries,
        )
        if recent:
            parts.append(f"{recent_heading_resolved}\n{recent}")

    if not parts:
        return ""
    return "\n\n".join(parts)

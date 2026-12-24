"""
mltgnt.memory.api — path resolve, lock, append, read (CRUD).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
from datetime import datetime
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from mltgnt.config import MemoryConfig

from mltgnt.memory._commit import schedule_commit
from mltgnt.memory._format import (
    MemoryEntry,
    MemoryRef,
    assemble_entries_text,
    entry_to_json,
    format_timestamp,
    parse_jsonl,
    parse_timestamp,
    require_source,
    require_store_version,
    to_storage_datetime,
)

LlmCall = Callable[[str], str]

_log = logging.getLogger(__name__)

MEMORY_DEDUPE_SCAN_LINES = 200
MEMORY_CORRUPT_THRESHOLD_BYTES = 10


def _resolve_memory_dir(config: "MemoryConfig") -> Path:
    if config.chat_memory_dir is not None:
        return config.chat_memory_dir
    return config.chat_dir / "memory"


def memory_file_path(config: "MemoryConfig", persona_stem: str) -> Path:
    """Resolve the episodic memory file of a persona.

    - ``<dir>/<stem>/`` exists -> ``<dir>/<stem>/episodes.jsonl``
    - otherwise -> the flat ``<dir>/<stem>.jsonl`` (legacy layout)

    Callers that write to the returned path directly keep working without
    creating a directory; a persona moves to the directory layout once
    ``<dir>/<stem>/`` is created (e.g. by a migration).
    """
    memory_dir = _resolve_memory_dir(config)
    persona_dir = memory_dir / persona_stem
    if persona_dir.is_dir():
        return persona_dir / "episodes.jsonl"
    return memory_dir / f"{persona_stem}.jsonl"


def _tail_utf8_bytes(s: str, max_bytes: int) -> str:
    b = s.encode("utf-8")
    if len(b) <= max_bytes:
        return s
    cut = b[-max_bytes:]
    return cut.decode("utf-8", errors="replace")


@contextmanager
def persona_memory_lock(
    config: "MemoryConfig",
    persona_stem: str,
    *,
    timeout_sec: float | None = None,
) -> Iterator[bool]:
    if timeout_sec is None:
        timeout_sec = config.lock_timeout_sec
    # Not using ghdag.io.file_lock: this O_EXCL lock needs a timeout and must
    # remove stale lock files left by dead holders, which file_lock does not do.
    lock_path = config.chat_dir / f".lock-memory-{persona_stem}"
    config.chat_dir.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        try:
            st = lock_path.stat()
            if st.st_size == 0:
                age = time.time() - st.st_mtime
                if age > config.lock_stale_threshold_sec:
                    lock_path.unlink(missing_ok=True)
                    _log.warning(
                        "Removed stale lock %s (age=%.0fs, threshold=%.0fs); "
                        "investigate stuck writers if this repeats",
                        lock_path,
                        age,
                        config.lock_stale_threshold_sec,
                    )
        except OSError:
            pass
    deadline = time.monotonic() + timeout_sec
    acquired = False
    while time.monotonic() < deadline:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL, 0o644)
            os.close(fd)
            acquired = True
            break
        except FileExistsError:
            time.sleep(0.05)
        except OSError:
            time.sleep(0.05)
    try:
        yield acquired
    finally:
        if acquired:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass


def _ensure_jsonl(config: "MemoryConfig", persona_stem: str) -> Path:
    """Return the JSONL file path after checking the store format version."""
    require_store_version(_resolve_memory_dir(config))
    return memory_file_path(config, persona_stem)


def read_memory_entries(config: "MemoryConfig", persona_stem: str) -> list[MemoryEntry]:
    """All episodic entries of a persona in file order (format version 2 only)."""
    return parse_jsonl(_ensure_jsonl(config, persona_stem))


def _scan_tail_for_dedupe_key(path: Path, dedupe_key: str) -> bool:
    """Whether dedupe_key appears near the end of the JSONL file."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return False
    lines = text.splitlines()
    tail_lines = lines[-MEMORY_DEDUPE_SCAN_LINES:] if len(lines) > MEMORY_DEDUPE_SCAN_LINES else lines
    for line in tail_lines:
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            if isinstance(data, dict) and data.get("key") == dedupe_key:
                return True
        except (json.JSONDecodeError, TypeError):
            pass
    return False


def _resolve_storage_timestamp(
    timestamp: str | None,
    at: datetime | None,
) -> datetime:
    """Storage time from ``at`` or a stored-form ``timestamp`` string.

    ``timestamp`` must be timezone-aware ISO with seconds; any other form raises
    ``MemoryFormatError``.
    """
    if (timestamp is None) == (at is None):
        raise ValueError("exactly one of timestamp or at is required")
    if at is not None:
        if at.tzinfo is None:
            raise ValueError("at must be timezone-aware")
        return to_storage_datetime(at)
    assert timestamp is not None
    return parse_timestamp(timestamp)


def _chroma_entry_id(entry: MemoryEntry) -> str:
    if entry.key:
        return entry.key
    digest = hashlib.sha256(
        f"{format_timestamp(entry.ts)}:{entry.content}".encode("utf-8")
    ).hexdigest()
    return digest[:32]


def _sync_chroma_entry(
    config: "MemoryConfig", persona_stem: str, entry: MemoryEntry
) -> None:
    """Upsert to Chroma after JSONL append. Warning only on failure."""
    from mltgnt.memory._chroma import get_collection, upsert_entry

    memory_dir = _resolve_memory_dir(config)
    collection = get_collection(memory_dir, persona_stem)
    if collection is None:
        return
    try:
        text = assemble_entries_text(
            [entry],
            preferences_heading=config.preferences_section_name,
        ).strip()
        upsert_entry(collection, _chroma_entry_id(entry), text)
    except Exception as exc:
        _log.debug(
            "append_memory_entry: Chroma upsert failed (JSONL write succeeded): %s",
            exc,
        )


def append_memory_entry(
    config: "MemoryConfig",
    persona_stem: str,
    role: str,
    content: str,
    timestamp: str | None = None,
    *,
    at: datetime | None = None,
    source_tag: str,
    dedupe_key: str | None = None,
    under_lock: bool = False,
    peer: str | None = None,
    tool_trace: str | None = None,
    ref: MemoryRef | None = None,
) -> bool:
    """Append an entry in JSONL form (format version 2).

    ``timestamp`` must be timezone-aware ISO with seconds and ``source_tag`` a
    bare source name (``^[a-z0-9-]+$``); otherwise ``MemoryFormatError`` is
    raised before anything is written. A store that is not format version 2
    also raises ``MemoryFormatError``.
    When dedupe_key is non-empty and already near the end, skip (idempotent, True).
    Lock failure (under_lock False) returns False.
    """
    entry = MemoryEntry(
        ts=_resolve_storage_timestamp(timestamp, at),
        role=role,
        content=content.strip(),
        source=require_source(source_tag),
        key=dedupe_key,
        ref=ref,
        peer=peer,
        tool_trace=tool_trace,
    )
    memory_dir = _resolve_memory_dir(config)
    memory_dir.mkdir(parents=True, exist_ok=True)
    require_store_version(memory_dir)

    def _write() -> None:
        mp = memory_file_path(config, persona_stem)
        mp.parent.mkdir(parents=True, exist_ok=True)
        line = entry_to_json(entry) + "\n"
        with mp.open("a", encoding="utf-8") as f:
            f.write(line)
        _sync_chroma_entry(config, persona_stem, entry)
        schedule_commit(mp, persona_stem, "append", debounce_sec=config.commit_debounce_sec)

    mp = memory_file_path(config, persona_stem)

    if mp.exists():
        try:
            sz = mp.stat().st_size
        except OSError:
            sz = -1
        if 0 < sz <= MEMORY_CORRUPT_THRESHOLD_BYTES:
            _log.error(
                "append_memory_entry: %s is only %d bytes — likely corrupted, "
                "refusing to append (threshold=%d)",
                mp, sz, MEMORY_CORRUPT_THRESHOLD_BYTES,
            )
            return False

    if dedupe_key and mp.exists() and _scan_tail_for_dedupe_key(mp, dedupe_key):
        return True

    if under_lock:
        _write()
        return True

    with persona_memory_lock(config, persona_stem) as ok:
        if not ok:
            return False
        if dedupe_key and mp.exists() and _scan_tail_for_dedupe_key(mp, dedupe_key):
            return True
        _write()
    return True


def read_memory_preferences(
    config: "MemoryConfig",
    persona_stem: str,
    *,
    max_bytes: int | None = None,
) -> str:
    """Extract source="preferences" entries from JSONL."""
    if max_bytes is None:
        max_bytes = config.preferences_max_bytes
    entries = read_memory_entries(config, persona_stem)
    prefs_entries = [e for e in entries if e.source == "preferences"]
    if not prefs_entries:
        return ""
    text = assemble_entries_text(
        prefs_entries,
        preferences_heading=config.preferences_section_name,
    )
    text = text.strip()
    if not text:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="replace")


def read_memory_tail_text(
    config: "MemoryConfig",
    persona_stem: str,
    *,
    max_bytes: int,
    max_entries: int,
) -> str:
    """Return up to max_entries from the end of a JSONL file."""
    if max_bytes == 0:
        return ""
    entries = read_memory_entries(config, persona_stem)
    if not entries:
        return ""
    selected = entries[-max_entries:] if len(entries) > max_entries else entries
    text = assemble_entries_text(
        selected,
        preferences_heading=config.preferences_section_name,
    )
    if not text.strip():
        return ""
    return _tail_utf8_bytes(text, max_bytes)

"""
mltgnt.memory._format — the memory storage format (version 2).

One episodic line::

    {"ts": "2026-12-10T09:25:19+09:00", "role": "user", "content": "...",
     "source": "slack", "key": "...", "ref": {"space": "...", "thread": "...",
     "message": "..."}, "peer": "...", "tool_trace": "..."}

The memory store directory holds ``.memory-format.json`` (``{"version": 2}``).
Only this module turns lines into ``MemoryEntry`` and back, and only this module
reads or writes timestamps of the stored form.

Design: Issue #823 (JSONL unification), #9386 (format version 2)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from mltgnt._atomic_write import atomic_write_text
from mltgnt._jsonl_lines import numbered_jsonl_lines
from mltgnt._source_markers import strip_leading_source_marker
from mltgnt.exceptions import MltgntError
from mltgnt.memory.turn_records import RESULT_LINE_PREFIX, TOOL_LINE_PREFIX

__all__ = [
    "CODE_RECORD_INVALID",
    "MemoryEntry",
    "MemoryFormatError",
    "MemoryRef",
    "STORE_VERSION",
    "assemble_entries_text",
    "entry_from_json",
    "entry_to_json",
    "format_timestamp",
    "parse_jsonl",
    "parse_timestamp",
    "read_store_version",
    "require_source",
    "require_store_version",
    "source_label",
    "strip_legacy_tool_trace_paragraphs",
    "to_storage_datetime",
    "write_store_marker",
]

STORE_VERSION = 2
STORE_MARKER_NAME = ".memory-format.json"

CODE_OUTDATED = "MEMORY_FORMAT_OUTDATED"
CODE_RECORD_INVALID = "MEMORY_RECORD_INVALID"

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$")
SOURCE_RE = re.compile(r"^[a-z0-9-]+$")

_OPTIONAL_STR_FIELDS = ("key", "peer", "tool_trace")
_ENTRY_FIELDS = frozenset({"ts", "role", "content", "source", "ref", *_OPTIONAL_STR_FIELDS})
_REF_FIELDS = ("space", "thread", "message")


class MemoryFormatError(MltgntError, ValueError):
    """The memory store or one of its records is not in format version 2.

    ``code`` is ``MEMORY_FORMAT_OUTDATED`` for a store without the version 2
    marker, ``MEMORY_RECORD_INVALID`` for a record that is not version 2.
    """

    code = CODE_OUTDATED


def _record_error(reason: str) -> MemoryFormatError:
    return MemoryFormatError(reason, code=CODE_RECORD_INVALID)


# -- timestamps --------------------------------------------------------------


def to_storage_datetime(dt: datetime) -> datetime:
    """Return ``dt`` as a timezone-aware datetime truncated to seconds.

    A naive ``dt`` is taken as a time in the process timezone.
    """
    aware = dt if dt.tzinfo is not None else dt.astimezone()
    return aware.replace(microsecond=0)


def format_timestamp(dt: datetime) -> str:
    """Format a datetime in the stored form (timezone-aware ISO, seconds).

    A naive ``dt`` is taken as a time in the process timezone.
    """
    return to_storage_datetime(dt).isoformat(timespec="seconds")


def parse_timestamp(ts: str) -> datetime:
    """Parse a stored timestamp. Raises ``MemoryFormatError`` for any other form."""
    if not isinstance(ts, str) or not _TS_RE.match(ts):
        raise _record_error(f"timestamp is not timezone-aware ISO with seconds: {ts!r}")
    try:
        return datetime.fromisoformat(ts)
    except ValueError as exc:
        raise _record_error(f"invalid timestamp {ts!r}: {exc}") from exc


def require_source(source: str) -> str:
    """Return ``source`` when it is a bare source name (``^[a-z0-9-]+$``)."""
    if not isinstance(source, str) or not SOURCE_RE.match(source):
        raise _record_error(f"source must match ^[a-z0-9-]+$: {source!r}")
    return source


# -- entries -----------------------------------------------------------------


@dataclass(frozen=True)
class MemoryRef:
    """Where a conversation turn happened: space, thread and message ids."""

    space: str
    thread: str
    message: str


@dataclass
class MemoryEntry:
    ts: datetime
    role: str
    content: str
    source: str
    key: str | None = None
    ref: MemoryRef | None = None
    peer: str | None = None
    tool_trace: str | None = None


def entry_to_json(entry: MemoryEntry) -> str:
    """Convert a MemoryEntry to one JSON line. Omit null fields."""
    d: dict[str, Any] = {
        "ts": format_timestamp(entry.ts),
        "role": entry.role,
        "content": entry.content,
        "source": entry.source,
    }
    if entry.key is not None:
        d["key"] = entry.key
    if entry.ref is not None:
        d["ref"] = {name: getattr(entry.ref, name) for name in _REF_FIELDS}
    if entry.peer is not None:
        d["peer"] = entry.peer
    if entry.tool_trace is not None:
        d["tool_trace"] = entry.tool_trace
    return json.dumps(d, ensure_ascii=False)


def _ref_from_json(raw: Any) -> MemoryRef:
    if not isinstance(raw, dict) or set(raw) != set(_REF_FIELDS):
        raise _record_error(f"ref must have exactly {list(_REF_FIELDS)}")
    if not all(isinstance(raw[name], str) for name in _REF_FIELDS):
        raise _record_error("ref fields must be strings")
    return MemoryRef(space=raw["space"], thread=raw["thread"], message=raw["message"])


def entry_from_json(line: str) -> MemoryEntry:
    """Parse one version 2 line. Raises ``MemoryFormatError`` for anything else."""
    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        raise _record_error(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise _record_error("record must be a JSON object")
    unknown = sorted(set(data) - _ENTRY_FIELDS)
    if unknown:
        raise _record_error(f"unknown fields: {unknown}")
    for name in ("ts", "role", "content", "source"):
        if not isinstance(data.get(name), str):
            raise _record_error(f"{name} must be a string")
    for name in _OPTIONAL_STR_FIELDS:
        if data.get(name) is not None and not isinstance(data[name], str):
            raise _record_error(f"{name} must be a string")
    ref = _ref_from_json(data["ref"]) if data.get("ref") is not None else None
    return MemoryEntry(
        ts=parse_timestamp(data["ts"]),
        role=data["role"],
        content=data["content"],
        source=require_source(data["source"]),
        key=data.get("key"),
        ref=ref,
        peer=data.get("peer"),
        tool_trace=data.get("tool_trace"),
    )


def parse_jsonl(path: Path) -> list[MemoryEntry]:
    """Read a version 2 JSONL file. A missing file is empty.

    Raises ``MemoryFormatError`` (``MEMORY_RECORD_INVALID``) naming the file
    and line number for the first line that is not version 2.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    entries: list[MemoryEntry] = []
    for lineno, line in numbered_jsonl_lines(text):
        if not line.strip():
            continue
        try:
            entries.append(entry_from_json(line))
        except MemoryFormatError as exc:
            raise _record_error(f"{path}:{lineno}: {exc}") from exc
    return entries


# -- store version -----------------------------------------------------------


def migrate_hint(chat_memory_dir: Path) -> str:
    return (
        f"mltgnt memory migrate --chat-dir {chat_memory_dir} --timezone <IANA name>"
    )


def write_store_marker(chat_memory_dir: Path) -> None:
    """Write ``.memory-format.json`` with the current version."""
    marker = chat_memory_dir / STORE_MARKER_NAME
    atomic_write_text(marker, json.dumps({"version": STORE_VERSION}) + "\n", encoding="utf-8")


def read_store_version(chat_memory_dir: Path) -> int | None:
    """Version in the store marker, or None when there is no marker."""
    marker = chat_memory_dir / STORE_MARKER_NAME
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        return -1
    version = data.get("version") if isinstance(data, dict) else None
    return version if isinstance(version, int) else -1


def require_store_version(chat_memory_dir: Path) -> None:
    """Check that the memory store is format version 2.

    - marker present with version 2: ok
    - no marker and no ``*.jsonl`` under the directory: a new store; write the marker
    - otherwise: ``MemoryFormatError`` (``MEMORY_FORMAT_OUTDATED``) with the
      ``mltgnt memory migrate`` command

    A directory that does not exist yet is not checked (nothing to read).
    """
    chat_memory_dir = Path(chat_memory_dir)
    version = read_store_version(chat_memory_dir)
    if version == STORE_VERSION:
        return
    if version is None:
        if not chat_memory_dir.is_dir():
            return
        if next(chat_memory_dir.rglob("*.jsonl"), None) is None:
            write_store_marker(chat_memory_dir)
            return
        found = "no format marker"
    else:
        found = f"format version {version}"
    hint = migrate_hint(chat_memory_dir)
    raise MemoryFormatError(
        f"memory store {chat_memory_dir} has {found}, expected version {STORE_VERSION}; "
        f"migrate it with: {hint}",
        code=CODE_OUTDATED,
        hint=hint,
    )


# -- display -----------------------------------------------------------------


def strip_legacy_tool_trace_paragraphs(content: str) -> str:
    """Drop leading paragraphs whose first line starts with `[tool: ` or `[result: `.

    These are tool traces stored in content by older releases. Used by display
    and by `mltgnt memory migrate`; later paragraphs stay.
    """
    paragraphs = content.split("\n\n")
    while paragraphs:
        first_line = paragraphs[0].splitlines()[0] if paragraphs[0].splitlines() else ""
        if first_line.startswith(TOOL_LINE_PREFIX) or first_line.startswith(RESULT_LINE_PREFIX):
            paragraphs.pop(0)
            continue
        break
    return "\n\n".join(paragraphs)


def _strip_leading_markers(content: str) -> str:
    """Drop legacy tool-trace paragraphs and a leading standalone source-tag line."""
    text = strip_legacy_tool_trace_paragraphs(content)
    text = strip_leading_source_marker(text)
    return text.strip()


def source_label(source: str) -> str:
    """Display form of a source name (``[slack]``)."""
    return f"[{source}]"


_PREFS_HEADING = "User’s preferences and tendencies"


def assemble_entries_text(
    entries: list[MemoryEntry],
    *,
    preferences_heading: str = _PREFS_HEADING,
) -> str:
    """Convert a MemoryEntry list to display text.

    Entries with source="preferences" use a `## {preferences_heading}` heading;
    others use `## {ts} — {role} [{source}]`. Entries are separated by `---`.
    """
    parts: list[str] = []
    for entry in entries:
        if entry.source == "preferences":
            parts.append(f"## {preferences_heading}\n\n{entry.content.strip()}")
            continue
        heading = f"## {format_timestamp(entry.ts)} — {entry.role} {source_label(entry.source)}"
        body = _strip_leading_markers(entry.content)
        parts.append(f"{heading}\n\n{body}" if body else heading)
    if not parts:
        return ""
    return "\n\n---\n\n".join(parts) + "\n"

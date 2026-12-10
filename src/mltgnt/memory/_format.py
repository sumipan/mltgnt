"""
mltgnt.memory._format — episodic memory format (store version 2).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from mltgnt._source_markers import strip_leading_source_marker
from mltgnt.exceptions import MltgntError
from mltgnt.memory.turn_records import RESULT_LINE_PREFIX, TOOL_LINE_PREFIX

__all__ = [
    "MEMORY_FORMAT_MARKER",
    "STORE_VERSION",
    "MemoryEntry",
    "MemoryFormatError",
    "MemoryRef",
    "assemble_entries_text",
    "display_entry_minute",
    "entry_from_json",
    "entry_to_json",
    "ensure_store_version",
    "format_timestamp",
    "parse_jsonl",
    "parse_timestamp",
    "require_store_version",
    "serialize_entry",
]

MEMORY_FORMAT_MARKER = ".memory-format.json"
STORE_VERSION = 2
_MIGRATE_CMD = "mltgnt memory migrate --chat-dir <dir> --timezone <IANA>"
_SOURCE_RE = re.compile(r"^[a-z0-9-]+$")
_V2_TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?"
    r"([+-]\d{2}:\d{2}|Z)$"
)


class MemoryFormatError(MltgntError):
    """Invalid memory store version or episodic record."""

    code = "MEMORY_FORMAT_ERROR"


@dataclass(frozen=True)
class MemoryRef:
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


def _process_tz() -> ZoneInfo:
    return datetime.now().astimezone().tzinfo or ZoneInfo("UTC")  # type: ignore[return-value]


def format_timestamp(dt: datetime) -> str:
    """Format episodic ``ts`` for storage (timezone-aware ISO, seconds)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_process_tz())
    return dt.isoformat(timespec="seconds")


def parse_timestamp(ts: str) -> datetime:
    """Parse a version-2 episodic timestamp string."""
    text = ts.strip()
    if not text or not _V2_TS_RE.match(text):
        raise MemoryFormatError(f"invalid episodic timestamp: {ts!r}", code="MEMORY_RECORD_INVALID")
    normalized = text.replace("Z", "+00:00") if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise MemoryFormatError(
            f"invalid episodic timestamp: {ts!r}",
            code="MEMORY_RECORD_INVALID",
        ) from exc
    if parsed.tzinfo is None:
        raise MemoryFormatError(
            f"episodic timestamp must include timezone: {ts!r}",
            code="MEMORY_RECORD_INVALID",
        )
    return parsed


def _validate_source(source: str) -> None:
    if not _SOURCE_RE.match(source):
        raise MemoryFormatError(
            f"invalid source name: {source!r}",
            code="MEMORY_RECORD_INVALID",
        )


def _ref_from_mapping(data: dict[str, Any]) -> MemoryRef | None:
    raw = data.get("ref")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise MemoryFormatError("ref must be an object", code="MEMORY_RECORD_INVALID")
    space = raw.get("space")
    thread = raw.get("thread")
    message = raw.get("message")
    if not isinstance(space, str) or not isinstance(thread, str) or not isinstance(message, str):
        raise MemoryFormatError("ref requires space, thread, message", code="MEMORY_RECORD_INVALID")
    return MemoryRef(space=space, thread=thread, message=message)


def entry_from_json(line: str, *, line_no: int | None = None) -> MemoryEntry:
    """Parse one JSONL line into a version-2 ``MemoryEntry``."""
    loc = f" (line {line_no})" if line_no is not None else ""
    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        raise MemoryFormatError(
            f"invalid JSON{loc}",
            code="MEMORY_RECORD_INVALID",
        ) from exc
    if not isinstance(data, dict):
        raise MemoryFormatError(f"episode line must be a JSON object{loc}", code="MEMORY_RECORD_INVALID")
    legacy = {"timestamp", "source_tag", "dedupe_key", "layer"} & set(data)
    if legacy:
        names = ", ".join(sorted(legacy))
        raise MemoryFormatError(
            f"legacy field(s) not allowed in version 2: {names}{loc}",
            code="MEMORY_RECORD_INVALID",
        )
    for key in data:
        if key not in {"ts", "role", "content", "source", "key", "ref", "peer", "tool_trace"}:
            raise MemoryFormatError(f"unknown field {key!r}{loc}", code="MEMORY_RECORD_INVALID")
    raw_ts = data.get("ts")
    if not isinstance(raw_ts, str):
        raise MemoryFormatError(f"missing ts{loc}", code="MEMORY_RECORD_INVALID")
    ts = parse_timestamp(raw_ts)
    role = data.get("role")
    content = data.get("content")
    source = data.get("source")
    if not isinstance(role, str) or not isinstance(content, str) or not isinstance(source, str):
        raise MemoryFormatError(f"missing role, content, or source{loc}", code="MEMORY_RECORD_INVALID")
    _validate_source(source)
    key = data.get("key")
    if key is not None and not isinstance(key, str):
        raise MemoryFormatError(f"invalid key{loc}", code="MEMORY_RECORD_INVALID")
    peer = data.get("peer")
    if peer is not None and not isinstance(peer, str):
        raise MemoryFormatError(f"invalid peer{loc}", code="MEMORY_RECORD_INVALID")
    tool_trace = data.get("tool_trace")
    if tool_trace is not None and not isinstance(tool_trace, str):
        raise MemoryFormatError(f"invalid tool_trace{loc}", code="MEMORY_RECORD_INVALID")
    ref = _ref_from_mapping(data)
    return MemoryEntry(
        ts=ts,
        role=role,
        content=content,
        source=source,
        key=key,
        ref=ref,
        peer=peer,
        tool_trace=tool_trace,
    )


def entry_to_json(entry: MemoryEntry) -> str:
    """Serialize one ``MemoryEntry`` to a JSON line (omit null optionals)."""
    d: dict[str, Any] = {
        "ts": format_timestamp(entry.ts),
        "role": entry.role,
        "content": entry.content,
        "source": entry.source,
    }
    if entry.key is not None:
        d["key"] = entry.key
    if entry.ref is not None:
        d["ref"] = {
            "space": entry.ref.space,
            "thread": entry.ref.thread,
            "message": entry.ref.message,
        }
    if entry.peer is not None:
        d["peer"] = entry.peer
    if entry.tool_trace is not None:
        d["tool_trace"] = entry.tool_trace
    return json.dumps(d, ensure_ascii=False)


serialize_entry = entry_to_json


def parse_jsonl(path: Path) -> list[MemoryEntry]:
    """Read a JSONL episodic file; invalid lines raise ``MemoryFormatError``."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    entries: list[MemoryEntry] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        entries.append(entry_from_json(line, line_no=idx))
    return entries


def store_has_memory_files(chat_memory_dir: Path) -> bool:
    """Whether the store directory contains episodic or semantic memory files."""
    root = Path(chat_memory_dir)
    if not root.exists():
        return False
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        name = path.name
        if name.endswith(".jsonl"):
            return True
        if name == ".reflect-state.json":
            return True
    return False


def _read_store_version(chat_memory_dir: Path) -> int | None:
    marker = Path(chat_memory_dir) / MEMORY_FORMAT_MARKER
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    version = data.get("version")
    return int(version) if isinstance(version, int) else None


def write_store_version_marker(chat_memory_dir: Path) -> None:
    marker = Path(chat_memory_dir) / MEMORY_FORMAT_MARKER
    chat_memory_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps({"version": STORE_VERSION}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def ensure_store_version(chat_memory_dir: Path) -> None:
    """Ensure the memory store is version 2 (create marker for empty stores)."""
    root = Path(chat_memory_dir)
    version = _read_store_version(root)
    if version == STORE_VERSION:
        return
    if version is not None and version != STORE_VERSION:
        raise MemoryFormatError(
            f"memory store format version {version} is outdated",
            code="MEMORY_FORMAT_OUTDATED",
            hint=f"{_MIGRATE_CMD}",
        )
    if store_has_memory_files(root):
        raise MemoryFormatError(
            "memory store has data but no version marker",
            code="MEMORY_FORMAT_OUTDATED",
            hint=f"{_MIGRATE_CMD}",
        )
    write_store_version_marker(root)


def require_store_version(chat_memory_dir: Path) -> None:
    """Like ``ensure_store_version`` but never creates a marker implicitly on read."""
    ensure_store_version(chat_memory_dir)


def validate_timestamp_arg(timestamp: str) -> str:
    """Validate an API ``timestamp`` string (timezone-aware ISO only)."""
    return format_timestamp(parse_timestamp(timestamp))


def validate_source_tag(source_tag: str) -> str:
    """Validate API ``source_tag`` (bracketless name) for storage as ``source``."""
    if source_tag.startswith("[") or source_tag.endswith("]"):
        raise MemoryFormatError(
            f"source_tag must be bracketless, got {source_tag!r}",
            code="MEMORY_RECORD_INVALID",
        )
    _validate_source(source_tag)
    return source_tag


def entry_matches_thread(
    entry: MemoryEntry,
    *,
    space_id: str | None,
    thread_key: str,
) -> bool:
    if entry.ref is None:
        return False
    if space_id is None:
        return entry.ref.thread == thread_key
    return entry.ref.space == space_id and entry.ref.thread == thread_key


def thread_group_key(entry: MemoryEntry) -> str:
    if entry.ref is not None:
        return f"{entry.ref.space}\x00{entry.ref.thread}"
    return entry.key or id(entry).__format__("x")


def display_source_label(source: str) -> str:
    return source


def _strip_legacy_tool_trace_paragraphs(content: str) -> str:
    paragraphs = content.split("\n\n")
    while paragraphs:
        first_line = paragraphs[0].splitlines()[0] if paragraphs[0].splitlines() else ""
        if first_line.startswith(TOOL_LINE_PREFIX) or first_line.startswith(RESULT_LINE_PREFIX):
            paragraphs.pop(0)
            continue
        break
    return "\n\n".join(paragraphs)


def _strip_leading_markers(content: str) -> str:
    text = _strip_legacy_tool_trace_paragraphs(content)
    text = strip_leading_source_marker(text)
    return text.strip()


def display_entry_minute(entry: MemoryEntry) -> str:
    """Minute-resolution label for UI bullets (owned by memory)."""
    local = entry.ts.astimezone()
    return local.strftime("%Y-%m-%d %H:%M")


def _heading_ts(entry: MemoryEntry) -> str:
    return display_entry_minute(entry)


_PREFS_HEADING = "User’s preferences and tendencies"


def assemble_entries_text(
    entries: list[MemoryEntry],
    *,
    preferences_heading: str = _PREFS_HEADING,
) -> str:
    """Convert entries to display text (source shown with brackets in headings)."""
    parts: list[str] = []
    for entry in entries:
        if entry.source == "preferences":
            parts.append(f"## {preferences_heading}\n\n{entry.content.strip()}")
        else:
            label = display_source_label(entry.source)
            heading = f"## {_heading_ts(entry)} — {entry.role} [{label}]"
            body = _strip_leading_markers(entry.content)
            if body:
                parts.append(f"{heading}\n\n{body}")
            else:
                parts.append(heading)
    if not parts:
        return ""
    return "\n\n---\n\n".join(parts) + "\n"

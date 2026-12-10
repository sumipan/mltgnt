"""
mltgnt.memory._format — parse and format memory files.

Design: Issue #823 (JSONL unification)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from mltgnt._source_markers import strip_leading_source_marker
from mltgnt.memory.turn_records import RESULT_LINE_PREFIX, TOOL_LINE_PREFIX

__all__: list[str] = []


def parse_timestamp(ts: str) -> datetime | None:
    """Parse an episodic timestamp string into a naive local datetime."""
    text = ts.strip()
    if not text:
        return None
    normalized = text.replace("Z", "+00:00") if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        return parsed.astimezone().replace(tzinfo=None)
    return parsed


def format_timestamp(dt: datetime) -> str:
    """Format a datetime as the episodic storage minute form."""
    local = dt.astimezone() if dt.tzinfo is not None else dt
    return local.replace(tzinfo=None).strftime("%Y-%m-%d %H:%M")


@dataclass
class MemoryEntry:
    timestamp: str
    role: str
    content: str
    source_tag: str
    layer: str | None = None
    dedupe_key: str | None = None
    peer: str | None = None
    tool_trace: str | None = None


def serialize_entry(entry: MemoryEntry) -> str:
    """Convert a MemoryEntry to one JSON line. Omit null fields."""
    d: dict[str, Any] = {
        "timestamp": entry.timestamp,
        "role": entry.role,
        "content": entry.content,
        "source_tag": entry.source_tag,
    }
    if entry.layer is not None:
        d["layer"] = entry.layer
    if entry.dedupe_key is not None:
        d["dedupe_key"] = entry.dedupe_key
    if entry.peer is not None:
        d["peer"] = entry.peer
    if entry.tool_trace is not None:
        d["tool_trace"] = entry.tool_trace
    return json.dumps(d, ensure_ascii=False)


def parse_jsonl(path: Path) -> list[MemoryEntry]:
    """Convert a JSONL file to a MemoryEntry list. Skip bad lines."""
    entries: list[MemoryEntry] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return entries
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            entries.append(
                MemoryEntry(
                    timestamp=data.get("timestamp", ""),
                    role=data.get("role", ""),
                    content=data.get("content", ""),
                    source_tag=data.get("source_tag", ""),
                    layer=data.get("layer"),
                    dedupe_key=data.get("dedupe_key"),
                    peer=data.get("peer"),
                    tool_trace=data.get("tool_trace"),
                )
            )
        except (json.JSONDecodeError, TypeError):
            pass
    return entries


def _source_tag_label(source_tag: str) -> str:
    label = source_tag
    while label.startswith("["):
        label = label[1:]
    while label.endswith("]"):
        label = label[:-1]
    return label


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
    """Drop legacy tool-trace paragraphs and a leading standalone source-tag line."""
    text = _strip_legacy_tool_trace_paragraphs(content)
    text = strip_leading_source_marker(text)
    return text.strip()


_PREFS_HEADING = "User’s preferences and tendencies"


def assemble_entries_text(
    entries: list[MemoryEntry],
    *,
    preferences_heading: str = _PREFS_HEADING,
) -> str:
    """Convert a MemoryEntry list to display text.

    Entries with source_tag="preferences" use a `## {preferences_heading}` heading;
    others use `## {timestamp} — {role}` with an optional `[label]` from source_tag.
    Entries are separated by `---`.
    """
    parts: list[str] = []
    for entry in entries:
        if entry.source_tag == "preferences":
            parts.append(f"## {preferences_heading}\n\n{entry.content.strip()}")
        else:
            label = _source_tag_label(entry.source_tag)
            if label:
                heading = f"## {entry.timestamp} — {entry.role} [{label}]"
            else:
                heading = f"## {entry.timestamp} — {entry.role}"
            body = _strip_leading_markers(entry.content)
            if body:
                parts.append(f"{heading}\n\n{body}")
            else:
                parts.append(heading)
    if not parts:
        return ""
    return "\n\n---\n\n".join(parts) + "\n"

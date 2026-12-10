"""Tests for mltgnt.memory._format display assembly (Issue #8824)."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from mltgnt.memory._format import (
    MemoryEntry,
    assemble_entries_text,
    format_timestamp,
    parse_jsonl,
    parse_timestamp,
    serialize_entry,
)


def test_parse_timestamp_reads_all_stored_forms() -> None:
    """Issue #9370 AC-1: episodic timestamp strings round-trip through parse_timestamp."""
    assert parse_timestamp("2026-12-10 09:25") == datetime(2026, 12, 10, 9, 25)
    assert parse_timestamp("2026-12-10T09:25:19") == datetime(2026, 12, 10, 9, 25, 19)
    expected_utc_local = (
        datetime(2026, 12, 10, 0, 25, 19, tzinfo=UTC).astimezone().replace(tzinfo=None)
    )
    assert parse_timestamp("2026-12-10T00:25:19+00:00") == expected_utc_local
    assert parse_timestamp("2026-12-10T00:25:19Z") == expected_utc_local
    assert parse_timestamp("") is None
    assert parse_timestamp("not-a-date") is None


def test_format_timestamp_writes_local_minute_form() -> None:
    """Issue #9370 AC-2: format_timestamp uses the local minute form."""
    assert format_timestamp(datetime(2026, 12, 10, 9, 25, 19)) == "2026-12-10 09:25"
    aware = datetime(2026, 12, 10, 0, 25, 19, tzinfo=UTC)
    assert format_timestamp(aware) == aware.astimezone().strftime("%Y-%m-%d %H:%M")


def test_assemble_entries_text_puts_single_bracket_tag_in_heading() -> None:
    """Issue #8824 AC-1: source tag appears once in the heading, not doubled in the body."""
    entries = [
        MemoryEntry(
            timestamp="2030-01-01 12:00",
            role="assistant",
            content="hello",
            source_tag="[slack]",
        ),
    ]
    result = assemble_entries_text(entries)
    assert "## 2030-01-01 12:00 — assistant [slack]" in result
    assert "[[slack]]" not in result
    assert "hello" in result
    body_after_heading = result.split("\n\n", 1)[1]
    assert not body_after_heading.startswith("[slack]")


def test_assemble_entries_text_strips_leading_tag_line() -> None:
    """Issue #8824 AC-2: a leading marker-only line is removed from stored content."""
    entries = [
        MemoryEntry(
            timestamp="2030-01-01 12:00",
            role="user",
            content="[[slack]]\nbody",
            source_tag="[slack]",
        ),
    ]
    result = assemble_entries_text(entries)
    assert "[[slack]]" not in result
    assert "body" in result


def test_assemble_entries_text_keeps_non_tag_brackets() -> None:
    """Issue #8824 AC-3: bracket lines that are not standalone markers stay in the body."""
    cases = [
        ("[Note 1] body", "[Note 1] body"),
        ("[slack] body", "[slack] body"),
        ("see [slack] here", "see [slack] here"),
        (" [slack] \nbody", "[slack]"),
    ]
    for content, expected_fragment in cases:
        entries = [
            MemoryEntry(
                timestamp="2030-01-01 12:00",
                role="user",
                content=content,
                source_tag="file",
            ),
        ]
        result = assemble_entries_text(entries)
        assert expected_fragment in result


def test_assemble_entries_text_omits_tool_trace_field() -> None:
    """Issue #8824 AC-5: tool_trace on the entry is not echoed into prompt text."""
    entries = [
        MemoryEntry(
            timestamp="2030-01-01 12:00",
            role="assistant",
            content="done",
            source_tag="[slack]",
            tool_trace="[tool: search(q='x')]\n[result: ok]",
        ),
    ]
    result = assemble_entries_text(entries)
    assert "[tool:" not in result
    assert "[result:" not in result
    assert "done" in result


def test_assemble_entries_text_strips_legacy_tool_trace_prefix() -> None:
    """Issue #8824 AC-6: legacy tool-trace paragraphs and tag lines in content are stripped."""
    entries = [
        MemoryEntry(
            timestamp="2030-01-01 12:00",
            role="assistant",
            content="[tool: search(q='x')]\n[result: ok]\n\n[[slack]]\ndone",
            source_tag="[slack]",
        ),
    ]
    result = assemble_entries_text(entries)
    assert "[tool:" not in result
    assert "[result:" not in result
    assert "[[slack]]" not in result
    body = result.split("\n\n", 1)[1].strip()
    assert body == "done"


def test_tool_trace_round_trips_and_is_omitted_when_none(tmp_path: Path) -> None:
    """Issue #8824 AC-7: tool_trace serializes to JSONL and is omitted when unset."""
    with_trace = MemoryEntry(
        timestamp="2030-01-01 12:00",
        role="assistant",
        content="done",
        source_tag="[slack]",
        tool_trace="[tool: search(q='x')]\n[result: ok]",
    )
    line = serialize_entry(with_trace)
    assert json.loads(line)["tool_trace"] == "[tool: search(q='x')]\n[result: ok]"
    path = tmp_path / "one.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    round_tripped = serialize_entry(parse_jsonl(path)[0])
    assert round_tripped == line

    without = MemoryEntry(
        timestamp="2030-01-01 12:00",
        role="user",
        content="hi",
        source_tag="file",
    )
    bare = json.loads(serialize_entry(without))
    assert "tool_trace" not in bare

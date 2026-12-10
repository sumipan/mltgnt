"""Tests for mltgnt.memory._format: storage format version 2 (Issue #8824, #9386)."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory import MemoryFormatError, MemoryRef, append_memory_entry, read_memory_tail_text
from mltgnt.memory._format import (
    MemoryEntry,
    assemble_entries_text,
    entry_from_json,
    entry_to_json,
    format_timestamp,
    parse_jsonl,
    parse_timestamp,
)

JST = timezone(timedelta(hours=9))
TS = datetime(2030, 1, 1, 12, 0, tzinfo=JST)


def _entry(**overrides: object) -> MemoryEntry:
    fields: dict[str, object] = {"ts": TS, "role": "user", "content": "hi", "source": "slack"}
    fields.update(overrides)
    return MemoryEntry(**fields)  # type: ignore[arg-type]


def _config(tmp_path: Path) -> MemoryConfig:
    return MemoryConfig(chat_dir=tmp_path, chat_memory_dir=tmp_path / "memory", commit_debounce_sec=None)


# -- timestamps --------------------------------------------------------------


def test_parse_timestamp_reads_only_aware_iso_with_seconds() -> None:
    """Issue #9386: the stored form is timezone-aware ISO with seconds, nothing else."""
    assert parse_timestamp("2026-12-10T09:25:19+09:00") == datetime(2026, 12, 10, 9, 25, 19, tzinfo=JST)
    for old in ("2026-12-10 09:25", "2026-12-10T09:25:19", "2026-12-10T00:25:19Z", "", "x"):
        with pytest.raises(MemoryFormatError):
            parse_timestamp(old)


def test_format_timestamp_writes_aware_iso_and_attaches_local_zone_to_naive() -> None:
    """Issue #9386: naive clocks get the process timezone so turn records are not lost."""
    assert format_timestamp(datetime(2026, 12, 10, 0, 25, 19, 500, tzinfo=UTC)) == "2026-12-10T00:25:19+00:00"
    naive = datetime(2026, 12, 10, 9, 25, 19)
    formatted = format_timestamp(naive)
    assert parse_timestamp(formatted) == naive.astimezone()


# -- records -----------------------------------------------------------------


def test_entry_round_trips_through_json_with_ref() -> None:
    """Issue #9386: entry_to_json / entry_from_json keep every field."""
    entry = _entry(
        key="k1",
        ref=MemoryRef(space="s:1", thread="t:1", message="m:1"),
        peer="U1",
        tool_trace="[tool: x()]",
    )
    assert entry_from_json(entry_to_json(entry)) == entry


def test_entry_to_json_omits_unset_optional_fields() -> None:
    """Issue #8824 AC-7: optional fields are omitted when unset."""
    data = json.loads(entry_to_json(_entry()))
    assert set(data) == {"ts", "role", "content", "source"}


def test_entry_from_json_rejects_version_1_rows() -> None:
    """Issue #9386: version 1 rows (timestamp / source_tag / layer) are not read."""
    v1 = {"timestamp": "2030-01-01 12:00", "role": "user", "content": "hi", "source_tag": "[slack]"}
    with pytest.raises(MemoryFormatError) as excinfo:
        entry_from_json(json.dumps(v1))
    assert excinfo.value.code == "MEMORY_RECORD_INVALID"
    bracketed = json.loads(entry_to_json(_entry()))
    bracketed["source"] = "[slack]"
    with pytest.raises(MemoryFormatError):
        entry_from_json(json.dumps(bracketed))


# -- store version -----------------------------------------------------------


def test_store_without_marker_but_with_memory_files_is_outdated(tmp_path: Path) -> None:
    """Issue #9386: an unmarked store with data stops reads and writes with the migrate hint."""
    cfg = _config(tmp_path)
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "alice.jsonl").write_text(
        json.dumps({"timestamp": "2030-01-01 12:00", "role": "user", "content": "x", "source_tag": "[slack]"}) + "\n",
        encoding="utf-8",
    )
    for call in (
        lambda: read_memory_tail_text(cfg, "alice", max_bytes=1000, max_entries=5),
        lambda: append_memory_entry(cfg, "alice", "user", "y", at=TS, source_tag="slack"),
    ):
        with pytest.raises(MemoryFormatError) as excinfo:
            call()
        assert excinfo.value.code == "MEMORY_FORMAT_OUTDATED"
        assert "mltgnt memory migrate" in str(excinfo.value)


def test_store_with_version_1_marker_is_outdated(tmp_path: Path) -> None:
    """Issue #9386: a marker with another version stops reads and writes."""
    cfg = _config(tmp_path)
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / ".memory-format.json").write_text('{"version": 1}', encoding="utf-8")
    for call in (
        lambda: read_memory_tail_text(cfg, "alice", max_bytes=1000, max_entries=5),
        lambda: append_memory_entry(cfg, "alice", "user", "y", at=TS, source_tag="slack"),
    ):
        with pytest.raises(MemoryFormatError) as excinfo:
            call()
        assert excinfo.value.code == "MEMORY_FORMAT_OUTDATED"
        assert "mltgnt memory migrate" in str(excinfo.value)


def test_writing_to_empty_store_creates_version_2_marker(tmp_path: Path) -> None:
    """Issue #9386: a new store gets the version 2 marker."""
    cfg = _config(tmp_path)
    assert append_memory_entry(cfg, "alice", "user", "hello", at=TS, source_tag="slack")
    marker = tmp_path / "memory" / ".memory-format.json"
    assert json.loads(marker.read_text(encoding="utf-8")) == {"version": 2}
    assert "hello" in read_memory_tail_text(cfg, "alice", max_bytes=1000, max_entries=5)


def test_naive_ts_line_in_version_2_store_fails_with_line_number(tmp_path: Path) -> None:
    """Issue #9386: a non-version-2 line is not skipped silently."""
    cfg = _config(tmp_path)
    append_memory_entry(cfg, "alice", "user", "first", at=TS, source_tag="slack")
    path = tmp_path / "memory" / "alice.jsonl"
    bad = json.loads(entry_to_json(_entry()))
    bad["ts"] = "2030-01-01T12:00:00"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(bad) + "\n")
    with pytest.raises(MemoryFormatError) as excinfo:
        read_memory_tail_text(cfg, "alice", max_bytes=1000, max_entries=5)
    assert excinfo.value.code == "MEMORY_RECORD_INVALID"
    assert f"{path}:2" in str(excinfo.value)
    with pytest.raises(MemoryFormatError):
        parse_jsonl(path)


# -- display -----------------------------------------------------------------


def test_assemble_entries_text_puts_single_bracket_tag_in_heading() -> None:
    """Issue #8824 AC-1 / #9386: the owner adds the brackets around the source once."""
    result = assemble_entries_text([_entry(role="assistant", content="hello")])
    assert f"## {format_timestamp(TS)} — assistant [slack]" in result
    assert "[[slack]]" not in result
    body_after_heading = result.split("\n\n", 1)[1]
    assert body_after_heading.startswith("hello")


def test_assemble_entries_text_strips_leading_tag_line() -> None:
    """Issue #8824 AC-2: a leading marker-only line is removed from stored content."""
    result = assemble_entries_text([_entry(content="[[slack]]\nbody")])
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
        result = assemble_entries_text([_entry(content=content, source="file")])
        assert expected_fragment in result


def test_assemble_entries_text_omits_tool_trace_field() -> None:
    """Issue #8824 AC-5: tool_trace on the entry is not echoed into prompt text."""
    entry = _entry(role="assistant", content="done", tool_trace="[tool: search(q='x')]\n[result: ok]")
    result = assemble_entries_text([entry])
    assert "[tool:" not in result
    assert "[result:" not in result
    assert "done" in result


def test_assemble_entries_text_strips_legacy_tool_trace_prefix() -> None:
    """Issue #8824 AC-6: tool-trace paragraphs and tag lines in content are stripped."""
    entry = _entry(role="assistant", content="[tool: search(q='x')]\n[result: ok]\n\n[[slack]]\ndone")
    result = assemble_entries_text([entry])
    body = result.split("\n\n", 1)[1].strip()
    assert body == "done"

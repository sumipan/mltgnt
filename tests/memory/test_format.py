"""Tests for mltgnt.memory._format (Issue #9386)."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt.memory.context import thread_tail_text
from mltgnt.memory._format import (
    MEMORY_FORMAT_MARKER,
    MemoryEntry,
    MemoryFormatError,
    assemble_entries_text,
    ensure_store_version,
    entry_from_json,
    entry_to_json,
    format_timestamp,
    parse_jsonl,
    parse_timestamp,
    require_store_version,
    write_store_version_marker,
)


def _entry(**overrides: object) -> MemoryEntry:
    base = MemoryEntry(
        ts=datetime(2030, 1, 1, 12, 0, tzinfo=ZoneInfo("Asia/Tokyo")),
        role="assistant",
        content="hello",
        source="slack",
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def test_parse_and_format_timestamp_use_timezone_aware_iso() -> None:
    """Issue #9386: episodic timestamps are timezone-aware ISO."""
    aware = datetime(2026, 12, 10, 9, 25, 19, tzinfo=ZoneInfo("Asia/Tokyo"))
    text = format_timestamp(aware)
    assert text == "2026-12-10T09:25:19+09:00"
    round_tripped = parse_timestamp(text)
    assert round_tripped == aware
    naive = datetime(2026, 12, 10, 9, 25, 19)
    assert format_timestamp(naive).endswith("+09:00") or format_timestamp(naive).endswith("+00:00")


def test_assemble_entries_text_adds_brackets_to_source_in_heading() -> None:
    """Issue #8824 / #9386: bracketless source is shown with brackets once."""
    result = assemble_entries_text([_entry()])
    assert "## 2030-01-01 12:00 — assistant [slack]" in result
    assert "hello" in result


def test_entry_round_trip_omits_optional_fields(tmp_path: Path) -> None:
    """Issue #9386: JSONL uses ts/source/key fields."""
    entry = _entry(tool_trace="[tool: x]\n[result: y]")
    line = entry_to_json(entry)
    payload = json.loads(line)
    assert payload["ts"].startswith("2030-01-01T12:00:00")
    assert payload["source"] == "slack"
    path = tmp_path / "episodes.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    assert entry_to_json(parse_jsonl(path)[0]) == line


def test_ensure_store_version_writes_marker_for_empty_store(tmp_path: Path) -> None:
    """Issue #9386 AC."""
    root = tmp_path / "memory"
    root.mkdir()
    ensure_store_version(root)
    marker = json.loads((root / MEMORY_FORMAT_MARKER).read_text(encoding="utf-8"))
    assert marker == {"version": 2}


def test_ensure_store_version_rejects_legacy_store_without_marker(tmp_path: Path) -> None:
    """Issue #9386 AC."""
    root = tmp_path / "memory"
    root.mkdir()
    (root / "p.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(MemoryFormatError) as exc:
        ensure_store_version(root)
    assert exc.value.code == "MEMORY_FORMAT_OUTDATED"
    assert "mltgnt memory migrate" in (exc.value.hint or "")


def test_entry_from_json_rejects_legacy_fields() -> None:
    """Issue #9386 AC."""
    legacy = json.dumps(
        {
            "timestamp": "2026-12-10T09:00:00+09:00",
            "role": "user",
            "content": "x",
            "source_tag": "slack",
        }
    )
    with pytest.raises(MemoryFormatError) as exc:
        entry_from_json(legacy, line_no=3)
    assert exc.value.code == "MEMORY_RECORD_INVALID"


def test_require_store_version_rejects_version_one_marker(tmp_path: Path) -> None:
    """Issue #9386: version-1 marker blocks reads before migrate."""
    root = tmp_path / "memory"
    root.mkdir()
    (root / MEMORY_FORMAT_MARKER).write_text('{"version": 1}\n', encoding="utf-8")
    (root / "p.jsonl").write_text(
        json.dumps(
            {
                "ts": "2026-12-10T10:00:00+09:00",
                "role": "user",
                "content": "x",
                "source": "chat",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(MemoryFormatError) as exc:
        require_store_version(root)
    assert exc.value.code == "MEMORY_FORMAT_OUTDATED"
    assert "mltgnt memory migrate" in (exc.value.hint or "")
    with pytest.raises(MemoryFormatError) as exc_read:
        thread_tail_text(root / "p.jsonl", space_id="S", thread_key="T", max_entries=5)
    assert exc_read.value.code == "MEMORY_FORMAT_OUTDATED"


def test_entry_from_json_rejects_naive_ts_in_v2_store(tmp_path: Path) -> None:
    """Issue #9386 AC."""
    write_store_version_marker(tmp_path)
    bad = json.dumps(
        {
            "ts": "2026-12-10 09:25",
            "role": "user",
            "content": "x",
            "source": "slack",
        }
    )
    (tmp_path / "p.jsonl").write_text(bad + "\n", encoding="utf-8")
    with pytest.raises(MemoryFormatError) as exc:
        parse_jsonl(tmp_path / "p.jsonl")
    assert exc.value.code == "MEMORY_RECORD_INVALID"

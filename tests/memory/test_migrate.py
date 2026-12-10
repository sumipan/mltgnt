"""Tests for mltgnt.memory.migrate (Issue #9386)."""
from __future__ import annotations

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt.memory._format import MEMORY_FORMAT_MARKER, parse_jsonl, write_store_version_marker
from mltgnt.memory.context import thread_tail_text
from mltgnt.memory.migrate import migrate_store


def _legacy_mixed_store(chat_dir: Path) -> None:
    chat_dir.mkdir(parents=True)
    lines = [
        {
            "timestamp": "2026-12-10 09:25",
            "role": "user",
            "content": "a",
            "source_tag": "[slack]",
            "dedupe_key": "slack-direct:S1:T1:M1:user",
        },
        {
            "timestamp": "2026-12-10T09:25:00",
            "role": "assistant",
            "content": "b",
            "source_tag": "[scheduled]",
            "dedupe_key": "scheduled:job1:2026-12-10T09:25:00+09:00:assistant",
        },
        {
            "timestamp": "2026-12-10T00:25:00Z",
            "role": "user",
            "content": "c",
            "source_tag": "patrol",
            "dedupe_key": "patrol:job2:post1",
        },
    ]
    (chat_dir / "p.jsonl").write_text(
        "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines),
        encoding="utf-8",
    )


def test_migrate_normalizes_three_timestamp_forms(tmp_path: Path) -> None:
    """Issue #9386 AC."""
    chat_dir = tmp_path / "memory"
    _legacy_mixed_store(chat_dir)
    report = migrate_store(chat_dir, ZoneInfo("Asia/Tokyo"))
    assert not report.has_unreadable
    entries = parse_jsonl(chat_dir / "p.jsonl")
    assert len(entries) == 3
    for entry in entries:
        assert entry.ts.isoformat().startswith("2026-12-10T09:25:00+09:00")


def test_migrate_preserves_thread_tail_grouping(tmp_path: Path) -> None:
    """Issue #9386 AC."""
    chat_dir = tmp_path / "memory"
    _legacy_mixed_store(chat_dir)
    migrate_store(chat_dir, ZoneInfo("Asia/Tokyo"))
    write_store_version_marker(chat_dir)
    tail = thread_tail_text(
        chat_dir / "p.jsonl",
        space_id="S1",
        thread_key="T1",
        max_entries=5,
    )
    assert "a" in tail
    assert "M1" not in tail


def test_migrate_dry_run_leaves_files_unchanged(tmp_path: Path) -> None:
    """Issue #9386 AC."""
    chat_dir = tmp_path / "memory"
    _legacy_mixed_store(chat_dir)
    before = (chat_dir / "p.jsonl").read_bytes()
    report = migrate_store(chat_dir, ZoneInfo("Asia/Tokyo"), dry_run=True)
    assert (chat_dir / "p.jsonl").read_bytes() == before
    assert report.files[0].migrated_lines == 3


def test_migrate_stops_on_unreadable_line(tmp_path: Path) -> None:
    """Issue #9386 AC."""
    chat_dir = tmp_path / "memory"
    chat_dir.mkdir()
    (chat_dir / "p.jsonl").write_text(
        json.dumps(
            {
                "timestamp": "2026-12-10 09:25",
                "role": "user",
                "content": "x",
                "source_tag": "[slack!]",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = migrate_store(chat_dir, ZoneInfo("Asia/Tokyo"))
    assert report.has_unreadable
    assert report.files[0].unreadable[0].line_no == 1
    assert not (chat_dir / MEMORY_FORMAT_MARKER).exists()


def test_migrate_skip_unreadable_quarantines_line(tmp_path: Path) -> None:
    """Issue #9386 AC."""
    chat_dir = tmp_path / "memory"
    chat_dir.mkdir()
    good = json.dumps(
        {
            "timestamp": "2026-12-10 09:25",
            "role": "user",
            "content": "ok",
            "source_tag": "[slack]",
        }
    )
    bad = json.dumps(
        {
            "timestamp": "2026-12-10 09:25",
            "role": "user",
            "content": "x",
            "source_tag": "[bad!]",
        }
    )
    path = chat_dir / "p.jsonl"
    path.write_text(good + "\n" + bad + "\n", encoding="utf-8")
    migrate_store(chat_dir, ZoneInfo("Asia/Tokyo"), skip_unreadable=True)
    assert len(parse_jsonl(path)) == 1
    unreadable = path.with_suffix(path.suffix + ".unreadable.jsonl")
    assert unreadable.is_file()


def test_migrate_on_version_two_store_is_idempotent(tmp_path: Path) -> None:
    """Issue #9386 AC."""
    chat_dir = tmp_path / "memory"
    _legacy_mixed_store(chat_dir)
    migrate_store(chat_dir, ZoneInfo("Asia/Tokyo"))
    before = {
        rel: path.read_bytes()
        for rel, path in ((p.name, p) for p in chat_dir.rglob("*") if p.is_file())
    }
    report = migrate_store(chat_dir, ZoneInfo("Asia/Tokyo"))
    after = {
        rel: path.read_bytes()
        for rel, path in ((p.name, p) for p in chat_dir.rglob("*") if p.is_file())
    }
    assert before == after
    assert any(f.note == "already version 2" for f in report.files)

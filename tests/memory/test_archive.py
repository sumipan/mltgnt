"""Tests for mltgnt.memory.archive (Issue #4037, #9386)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mltgnt.memory import MemoryEntry, MemoryFormatError
from mltgnt.memory._format import entry_to_json, write_store_marker
from mltgnt.memory.archive import archive_episodes

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 9, 26, tzinfo=JST)


def _line(ts: datetime, content: str) -> str:
    return entry_to_json(MemoryEntry(ts=ts, role="user", content=content, source="chat"))


def _persona(tmp_path: Path) -> Path:
    persona_dir = tmp_path / "p"
    persona_dir.mkdir()
    write_store_marker(tmp_path)
    return persona_dir


def test_archive_moves_old_lines_by_month(tmp_path: Path) -> None:
    persona_dir = _persona(tmp_path)
    lines = [
        _line(datetime(2026, 5, 10, 9, 0, tzinfo=JST), "may"),
        _line(datetime(2026, 6, 27, 23, 59, tzinfo=JST), "june old"),
        _line(datetime(2026, 6, 28, 0, 0, tzinfo=JST), "june kept"),
        _line(datetime(2026, 9, 20, 12, 0, tzinfo=JST), "recent"),
    ]
    episodes = persona_dir / "episodes.jsonl"
    episodes.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (persona_dir / "episodes").mkdir()
    pre = _line(datetime(2026, 5, 1, tzinfo=JST), "pre")
    (persona_dir / "episodes" / "2026-05.jsonl").write_text(pre + "\n", encoding="utf-8")

    moved = archive_episodes(persona_dir, now=NOW, keep_days=90)

    assert moved == 2
    may = (persona_dir / "episodes" / "2026-05.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["content"] for line in may] == ["pre", "may"]
    june = (persona_dir / "episodes" / "2026-06.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["content"] for line in june] == ["june old"]
    assert episodes.read_text(encoding="utf-8").splitlines() == lines[2:]
    assert not (persona_dir / "episodes.jsonl.tmp").exists()


def test_archive_month_follows_the_line_ts(tmp_path: Path) -> None:
    """Issue #9386: the archive month is the month of the stored ts."""
    persona_dir = _persona(tmp_path)
    line = _line(datetime(2026, 5, 31, 23, 30, tzinfo=JST), "end of may")
    (persona_dir / "episodes.jsonl").write_text(line + "\n", encoding="utf-8")
    assert archive_episodes(persona_dir, now=NOW, keep_days=90) == 1
    assert (persona_dir / "episodes" / "2026-05.jsonl").read_text(encoding="utf-8") == line + "\n"


def test_archive_stops_on_line_that_is_not_version_2(tmp_path: Path) -> None:
    """Issue #9386: unreadable lines raise instead of staying silently."""
    persona_dir = _persona(tmp_path)
    episodes = persona_dir / "episodes.jsonl"
    original = _line(datetime(2026, 5, 10, tzinfo=JST), "may") + "\nnot json\n"
    episodes.write_text(original, encoding="utf-8")
    with pytest.raises(MemoryFormatError):
        archive_episodes(persona_dir, now=NOW, keep_days=90)
    assert episodes.read_text(encoding="utf-8") == original
    assert not (persona_dir / "episodes").exists()


def test_archive_nothing_to_move(tmp_path: Path) -> None:
    persona_dir = _persona(tmp_path)
    episodes = persona_dir / "episodes.jsonl"
    original = _line(datetime(2026, 9, 20, 12, 0, tzinfo=JST), "recent") + "\n"
    episodes.write_text(original, encoding="utf-8")
    assert archive_episodes(persona_dir, now=NOW) == 0
    assert episodes.read_text(encoding="utf-8") == original
    assert not (persona_dir / "episodes").exists()


def test_archive_missing_file(tmp_path: Path) -> None:
    write_store_marker(tmp_path)
    assert archive_episodes(tmp_path / "none", now=NOW) == 0

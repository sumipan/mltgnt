"""Tests for mltgnt.memory.archive (Issue #4037 / #9386)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from mltgnt.memory._format import write_store_version_marker
from mltgnt.memory.archive import archive_episodes

_TZ = ZoneInfo("Asia/Tokyo")


def _line(ts: str, content: str) -> str:
    return json.dumps({"ts": ts, "role": "user", "content": content, "source": "chat"})


def test_archive_moves_old_lines_by_month(tmp_path: Path) -> None:
    write_store_version_marker(tmp_path)
    persona_dir = tmp_path / "p"
    persona_dir.mkdir()
    lines = [
        _line("2026-05-10T09:00:00+09:00", "may"),
        _line("2026-06-27T23:59:00+09:00", "june old"),
        _line("2026-06-28T00:00:00+09:00", "june kept"),
        _line("2026-09-20T12:00:00+09:00", "recent"),
    ]
    episodes = persona_dir / "episodes.jsonl"
    episodes.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (persona_dir / "episodes").mkdir()
    (persona_dir / "episodes" / "2026-05.jsonl").write_text(
        _line("2026-05-01T00:00:00+09:00", "pre") + "\n",
        encoding="utf-8",
    )

    moved = archive_episodes(
        persona_dir,
        now=datetime(2026, 9, 26, 12, 0, tzinfo=_TZ),
        keep_days=90,
    )

    assert moved == 3
    may = (persona_dir / "episodes" / "2026-05.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["content"] for line in may] == ["pre", "may"]
    june = (persona_dir / "episodes" / "2026-06.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["content"] for line in june] == ["june old", "june kept"]
    remaining = episodes.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["content"] for line in remaining] == ["recent"]
    assert not (persona_dir / "episodes.jsonl.tmp").exists()


def test_archive_nothing_to_move(tmp_path: Path) -> None:
    write_store_version_marker(tmp_path)
    persona_dir = tmp_path / "p"
    persona_dir.mkdir()
    episodes = persona_dir / "episodes.jsonl"
    original = _line("2026-09-20T12:00:00+09:00", "recent") + "\n"
    episodes.write_text(original, encoding="utf-8")
    assert archive_episodes(persona_dir, now=datetime(2026, 9, 26, tzinfo=_TZ)) == 0
    assert episodes.read_text(encoding="utf-8") == original
    assert not (persona_dir / "episodes").exists()


def test_archive_missing_file(tmp_path: Path) -> None:
    assert archive_episodes(tmp_path / "none", now=datetime(2026, 9, 26, tzinfo=_TZ)) == 0

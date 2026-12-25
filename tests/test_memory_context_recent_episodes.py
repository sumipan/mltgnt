"""recent_episodes_text: filtering, exclusion, per-thread cap, truncation."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mltgnt.memory import MemoryFormatError
from mltgnt.memory.context import (
    ENTRY_MAX_CHARS,
    TRUNCATED_MARK,
    recent_episodes_text,
)

BASE = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
SINCE = BASE


def _line(minutes: int, content: str, ref: tuple[str, str] | None = None) -> str:
    rec: dict[str, object] = {
        "ts": (BASE + timedelta(minutes=minutes)).isoformat(timespec="seconds"),
        "role": "user",
        "content": content,
        "source": "chat",
    }
    if ref is not None:
        rec["ref"] = {"space": ref[0], "thread": ref[1], "message": "m"}
    return json.dumps(rec)


def _write(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "episodes.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _tokens(text: str) -> list[str]:
    return re.findall(r"msg-\d+", text)


def test_since_filter_and_newest_max_entries(tmp_path: Path) -> None:
    path = _write(tmp_path, [_line(m, f"msg-{m}") for m in (-30, -10, 1, 2, 3, 4)])
    assert _tokens(recent_episodes_text(path, since=SINCE, max_entries=10)) == [
        "msg-1", "msg-2", "msg-3", "msg-4",
    ]
    assert _tokens(recent_episodes_text(path, since=SINCE, max_entries=2)) == [
        "msg-3", "msg-4",
    ]


def test_exclude_thread_in_space_and_across_spaces(tmp_path: Path) -> None:
    path = _write(tmp_path, [
        _line(1, "msg-1", ("s1", "t1")),
        _line(2, "msg-2", ("s2", "t1")),
        _line(3, "msg-3", ("s1", "t2")),
    ])
    scoped = recent_episodes_text(
        path, since=SINCE, max_entries=10,
        exclude_space_id="s1", exclude_thread_key="t1",
    )
    assert _tokens(scoped) == ["msg-2", "msg-3"]
    anywhere = recent_episodes_text(
        path, since=SINCE, max_entries=10, exclude_thread_key="t1",
    )
    assert _tokens(anywhere) == ["msg-3"]


def test_per_thread_entries_cap(tmp_path: Path) -> None:
    path = _write(tmp_path, [
        _line(1, "msg-1", ("s", "a")),
        _line(2, "msg-2"),
        _line(3, "msg-3", ("s", "a")),
        _line(4, "msg-4", ("s", "b")),
        _line(5, "msg-5"),
        _line(6, "msg-6", ("s", "a")),
    ])
    capped = recent_episodes_text(
        path, since=SINCE, max_entries=10, per_thread_entries=2,
    )
    assert _tokens(capped) == ["msg-2", "msg-3", "msg-4", "msg-5", "msg-6"]
    uncapped = recent_episodes_text(path, since=SINCE, max_entries=10)
    assert len(_tokens(uncapped)) == 6


def test_empty_results(tmp_path: Path) -> None:
    missing = tmp_path / "nope.jsonl"
    assert recent_episodes_text(missing, since=SINCE, max_entries=5) == ""
    path = _write(tmp_path, [_line(1, "msg-1", ("s", "t"))])
    assert recent_episodes_text(path, since=SINCE, max_entries=0) == ""
    assert recent_episodes_text(path, since=SINCE, max_entries=-1) == ""
    late = BASE + timedelta(hours=1)
    assert recent_episodes_text(path, since=late, max_entries=5) == ""
    assert recent_episodes_text(
        path, since=SINCE, max_entries=5,
        exclude_space_id="s", exclude_thread_key="t",
    ) == ""


def test_invalid_line_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, [_line(1, "msg-1"), "not json"])
    with pytest.raises(MemoryFormatError):
        recent_episodes_text(path, since=SINCE, max_entries=5)


def test_long_entry_truncated(tmp_path: Path) -> None:
    path = _write(tmp_path, [_line(1, "x" * (ENTRY_MAX_CHARS + 300))])
    out = recent_episodes_text(path, since=SINCE, max_entries=5)
    assert out.endswith("x" * ENTRY_MAX_CHARS + TRUNCATED_MARK)
    assert "x" * (ENTRY_MAX_CHARS + 1) not in out


def test_total_budget_keeps_newest(tmp_path: Path) -> None:
    letters = "abcde"
    path = _write(tmp_path, [_line(i + 1, ch * 600) for i, ch in enumerate(letters)])
    out = recent_episodes_text(path, since=SINCE, max_entries=10)
    for kept in "cde":
        assert kept * 600 in out
    for dropped in "ab":
        assert dropped * 600 not in out

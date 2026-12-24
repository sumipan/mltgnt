"""Turn append and JSONL row append round-trips."""
from __future__ import annotations

from datetime import date

import pytest

from mltgnt.conversation import session_store
from mltgnt.media._core.jsonl_store import JsonlMessageStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(session_store, "sessions_dir", lambda: tmp_path)
    return tmp_path


def test_appended_turns_load_in_order(store):
    session_store.append_turn("s1:t1", "user", "one")
    session_store.append_turn("s1:t1", "assistant", "two", "p1")
    session_store.append_turn("s1:t1", "user", "three")
    turns = session_store.load_turns("s1:t1")
    assert [t["content"] for t in turns] == ["one", "two", "three"]
    assert turns[1]["persona"] == "p1"


def test_read_entries_reports_broken_line_number(store):
    session_store.append_turn("s1:t1", "user", "one")
    path = session_store.session_path("s1:t1")
    with path.open("a", encoding="utf-8") as f:
        f.write("{broken\n")
    session_store.append_turn("s1:t1", "user", "three")
    entries, unreadable = session_store._read_entries(path)
    assert unreadable == [2]
    assert [e["content"] for e in entries] == ["one", "three"]


def test_write_row_read_from_growing_offsets(tmp_path):
    s = JsonlMessageStore(tmp_path)
    day = date(2026, 1, 1)
    s._write_row(day, {"n": 1})
    s._write_row(day, {"n": 2})
    rows, end = s.read_from(day, 0)
    assert [r for _, r in rows] == [{"n": 1}, {"n": 2}]
    offsets = [o for o, _ in rows]
    assert offsets == sorted(offsets) and len(set(offsets)) == 2
    assert end == offsets[-1]
    s._write_row(day, {"n": 3})
    rows2, end2 = s.read_from(day, end)
    assert [r for _, r in rows2] == [{"n": 3}]
    assert end2 > end

"""Tests for mltgnt.memory.semantic (Issue #4037, #9386)."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mltgnt.memory import MemoryFormatError
from mltgnt.memory.semantic import KINDS, SemanticEntry, SemanticStore, validate_entry

JST = timezone(timedelta(hours=9))
TS = datetime(2026, 9, 26, 14, 5, tzinfo=JST)


def _store(tmp_path: Path) -> SemanticStore:
    return SemanticStore(tmp_path / "p" / "semantic.jsonl", persona_stem="p")


def _entry(**overrides: object) -> SemanticEntry:
    base: dict[str, object] = dict(
        id="m_x", ts=TS, kind="fact", content="likes tea", subject="user", source="s"
    )
    base.update(overrides)
    return SemanticEntry(**base)  # type: ignore[arg-type]


def test_kinds_vocabulary() -> None:
    assert KINDS == ("fact", "preference", "commitment", "caveat", "self", "reflection")


@pytest.mark.parametrize(
    "subject",
    ["user", "self", "unresolved", "person:alice", "project:alpha", "skill:review"],
)
def test_validate_entry_accepts_subject_forms(subject: str) -> None:
    assert validate_entry(_entry(subject=subject)) == []


@pytest.mark.parametrize("subject", ["team", "", "person:", "project: x", "User"])
def test_validate_entry_rejects_bad_subject(subject: str) -> None:
    assert "invalid_subject" in validate_entry(_entry(subject=subject))


def test_validate_entry_lists_all_violations() -> None:
    errors = validate_entry(_entry(kind="unknown", subject="team", content="  "))
    assert errors == ["invalid_kind", "invalid_subject", "empty_content"]



def test_append_rejects_invalid_entry(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="invalid_kind"):
        store.append("unknown", "x", "user", "s", ts=TS)
    with pytest.raises(ValueError, match="invalid_subject"):
        store.append("fact", "x", "team", "s", ts=TS)
    assert not store.path.exists()


def test_supersede_marks_status_and_keeps_line(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a = store.append("fact", "likes tea", "user", "s", ts=TS)
    b = store.append("fact", "likes coffee", "user", "s", ts=TS + timedelta(minutes=1), supersedes=a.id)
    assert store.supersede(a.id) is True
    assert store.supersede(a.id) is False
    assert store.supersede("m_missing") is False
    assert [e.id for e in store.active()] == [b.id]
    got = store.get(a.id)
    assert got is not None and got.status == "superseded"
    assert store.get(b.id).supersedes == a.id  # type: ignore[union-attr]
    assert len(store.path.read_text(encoding="utf-8").splitlines()) == 2
    assert not store.path.with_name("semantic.jsonl.tmp").exists()


def test_find_duplicate_normalizes_whitespace_and_case(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a = store.append("fact", "Likes  green\ttea", "user", "s", ts=TS)
    assert store.find_duplicate("likes green tea", "fact", "user") == a
    assert store.find_duplicate("likes green tea", "preference", "user") is None
    assert store.find_duplicate("likes green tea", "fact", "self") is None
    store.supersede(a.id)
    assert store.find_duplicate("likes green tea", "fact", "user") is None


def test_broken_line_raises_with_line_number(tmp_path: Path) -> None:
    """Issue #9386: a line that is not version 2 is not skipped silently."""
    store = _store(tmp_path)
    store.append("fact", "likes tea", "user", "s", ts=TS)
    with store.path.open("a", encoding="utf-8") as f:
        f.write("{broken\n")
    with pytest.raises(MemoryFormatError) as excinfo:
        store.entries()
    assert excinfo.value.code == "MEMORY_RECORD_INVALID"
    assert f"{store.path}:2" in str(excinfo.value)


def test_ts_is_stored_as_aware_iso(tmp_path: Path) -> None:
    """Issue #9386: semantic ts uses the same stored form as episodes."""
    store = _store(tmp_path)
    entry = store.append("fact", "likes tea", "user", "s", ts=TS)
    row = json.loads(store.path.read_text(encoding="utf-8"))
    assert row["ts"] == "2026-09-26T14:05:00+09:00"
    assert entry.id.startswith("m_2026-09-26_")
    assert store.get(entry.id) == entry


def test_concurrent_appends_on_same_day_get_distinct_ids(tmp_path: Path) -> None:
    """Issue #9386: ids are numbered inside the memory lock."""
    store = _store(tmp_path)
    store.append("fact", "seed", "user", "s", ts=TS)
    workers = 2
    barrier = threading.Barrier(workers)
    ids: list[str] = []
    errors: list[BaseException] = []

    def worker(n: int) -> None:
        try:
            other = SemanticStore(store.path, persona_stem="p")
            barrier.wait()
            for i in range(5):
                ids.append(other.append("fact", f"w{n} fact {i}", "user", "s", ts=TS).id)
        except BaseException as exc:  # noqa: BLE001 — surfaced by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(ids) == len(set(ids)) == 10
    stored = [e.id for e in store.entries()]
    assert len(stored) == len(set(stored)) == 11


def test_missing_file_is_empty(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.entries() == []
    assert store.get("m_x") is None

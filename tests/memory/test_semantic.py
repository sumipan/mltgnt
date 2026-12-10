"""Tests for mltgnt.memory.semantic (Issue #4037 / #9386)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from threading import Barrier, Thread
from zoneinfo import ZoneInfo

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory._format import write_store_version_marker
from mltgnt.memory.semantic import KINDS, SemanticEntry, SemanticStore, validate_entry

_TOKYO = ZoneInfo("Asia/Tokyo")


def _store(tmp_path: Path, *, with_lock: bool = False) -> SemanticStore:
    write_store_version_marker(tmp_path)
    config = None
    if with_lock:
        config = MemoryConfig(chat_dir=tmp_path, chat_memory_dir=tmp_path / "memory")
    return SemanticStore(
        tmp_path / "p" / "semantic.jsonl",
        persona_stem="p",
        memory_config=config,
    )


def _dt(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _entry(**overrides: object) -> SemanticEntry:
    base = SemanticEntry(
        id="m_x",
        ts=_dt("2026-09-26T14:05:00+09:00"),
        kind="fact",
        content="likes tea",
        subject="user",
        source="s",
    )
    for key, value in overrides.items():
        object.__setattr__(base, key, value)
    return base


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
    ts = _dt("2026-09-26T14:05:00+09:00")
    with pytest.raises(ValueError, match="invalid_kind"):
        store.append("unknown", "x", "user", "s", ts=ts)
    with pytest.raises(ValueError, match="invalid_subject"):
        store.append("fact", "x", "team", "s", ts=ts)
    assert not store.path.exists()


def test_supersede_marks_status_and_keeps_line(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a = store.append("fact", "likes tea", "user", "s", ts=_dt("2026-09-26T14:05:00+09:00"))
    b = store.append(
        "fact",
        "likes coffee",
        "user",
        "s",
        ts=_dt("2026-09-26T14:06:00+09:00"),
        supersedes=a.id,
    )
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
    a = store.append("fact", "Likes  green\ttea", "user", "s", ts=_dt("2026-09-26T14:05:00+09:00"))
    assert store.find_duplicate("likes green tea", "fact", "user") == a
    assert store.find_duplicate("likes green tea", "preference", "user") is None
    assert store.find_duplicate("likes green tea", "fact", "self") is None
    store.supersede(a.id)
    assert store.find_duplicate("likes green tea", "fact", "user") is None


def test_broken_lines_are_skipped_and_preserved(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a = store.append("fact", "likes tea", "user", "s", ts=_dt("2026-09-26T14:05:00+09:00"))
    with store.path.open("a", encoding="utf-8") as f:
        f.write("{broken\n")
    assert [e.id for e in store.entries()] == [a.id]
    store.supersede(a.id)
    assert "{broken" in store.path.read_text(encoding="utf-8")


def test_missing_file_is_empty(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.entries() == []
    assert store.get("m_x") is None


def test_concurrent_append_assigns_unique_ids(tmp_path: Path) -> None:
    """Issue #9386 AC."""
    store = _store(tmp_path, with_lock=True)
    barrier = Barrier(2)

    def worker(label: str) -> None:
        barrier.wait()
        store.append(
            "fact",
            f"note-{label}",
            "user",
            "s",
            ts=datetime(2026, 1, 1, 12, int(label), tzinfo=_TOKYO),
        )

    threads = [Thread(target=worker, args=(str(i),)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    ids = [entry.id for entry in store.entries()]
    assert len(ids) == len(set(ids))

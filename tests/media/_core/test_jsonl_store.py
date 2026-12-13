"""JsonlMessageStore: extra fields, day rollover, flock append."""

from __future__ import annotations

import inspect
import json
import threading
from datetime import date, datetime, timedelta, timezone, UTC
from pathlib import Path

import pytest

from mltgnt.media._core.jsonl_store import JsonlMessageStore, MemoryMessageStore, _MEMORY_MAX_ROWS
from mltgnt.media.webchat.store import WebChatStore

DAY = date(2026, 1, 5)


class FakeClock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def _store(tmp_path: Path) -> tuple[JsonlMessageStore, FakeClock]:
    clock = FakeClock(datetime(2026, 1, 5, 10, 0, tzinfo=UTC))
    return JsonlMessageStore(tmp_path / "store", clock=clock), clock


def test_append_extra_merged_into_row(tmp_path: Path) -> None:
    store, _clock = _store(tmp_path)
    row = store.append(
        message_id="m1",
        author="host-a/persona-x",
        text="hi",
        extra={"room": "r1", "hop": 2},
    )
    assert row["room"] == "r1"
    assert row["hop"] == 2
    line = json.loads((tmp_path / "store" / "2026-01-05.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["room"] == "r1"
    assert line["hop"] == 2


def test_append_extra_cannot_override_reserved_fields(tmp_path: Path) -> None:
    store, _clock = _store(tmp_path)
    with pytest.raises(ValueError, match="reserved keys"):
        store.append(
            message_id="m1",
            author="host-a/persona-x",
            text="hi",
            extra={"kind": "unknown"},
        )


def test_append_rolls_to_next_day_file(tmp_path: Path) -> None:
    store, clock = _store(tmp_path)
    store.append(message_id="d1", author="u", text="day1")
    clock.now += timedelta(days=1)
    store.append(message_id="d2", author="u", text="day2")
    assert store.days() == [DAY, DAY + timedelta(days=1)]
    assert (tmp_path / "store" / "2026-01-05.jsonl").is_file()
    assert (tmp_path / "store" / "2026-01-06.jsonl").is_file()
    assert [r["message_id"] for r in store.read(DAY)] == ["d1"]
    assert [r["message_id"] for r in store.read(DAY + timedelta(days=1))] == ["d2"]


def test_concurrent_appends_under_flock(tmp_path: Path) -> None:
    store = JsonlMessageStore(tmp_path / "store")

    def writer(prefix: str) -> None:
        for i in range(50):
            store.append(message_id=f"{prefix}{i}", author=prefix, text="x")

    threads = [threading.Thread(target=writer, args=(p,)) for p in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = store.path_for(store.today()).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 100


def test_memory_store_keeps_latest_rows_only(tmp_path: Path) -> None:
    """AC-7: only the latest 100 rows are retained in memory."""
    store, _clock = _store(tmp_path)
    mem = MemoryMessageStore(clock=_clock)
    total = _MEMORY_MAX_ROWS + 1
    for i in range(total):
        mem.append(message_id=f"m{i}", author="u", text="x")
    rows, _offset = mem.read_from(DAY, 0)
    assert len(rows) == _MEMORY_MAX_ROWS
    assert mem.latest("m0") is None
    assert mem.latest(f"m{total - 1}") is not None


def test_memory_read_after_marks_stale_offset_as_reset(tmp_path: Path) -> None:
    """Issue #9946: offsets from a prior boot replay retained rows with reset."""
    store, _clock = _store(tmp_path)
    mem = MemoryMessageStore(clock=_clock)
    for i in range(3):
        mem.append(message_id=f"m{i}", author="u", text="x")
    page = mem.read_after(1)
    assert page.reset is True
    assert len(page.rows) == 3
    assert page.missed == 0


def test_memory_read_after_counts_evicted_rows(tmp_path: Path) -> None:
    """Issue #9946: read_after reports how many rows fell off the buffer."""
    store, _clock = _store(tmp_path)
    mem = MemoryMessageStore(clock=_clock)
    mem.append(message_id="m0", author="u", text="x")
    first_seq = mem.read_from(DAY, 0)[0][0][0]
    for i in range(1, _MEMORY_MAX_ROWS + 51):
        mem.append(message_id=f"m{i}", author="u", text="x")
    page = mem.read_after(first_seq)
    assert page.reset is False
    assert page.missed == 50
    assert len(page.rows) == _MEMORY_MAX_ROWS


def test_next_day_walks_retained_days_then_today(tmp_path: Path) -> None:
    """Issue #9378 AC1."""
    clock = FakeClock(datetime(2026, 1, 5, 10, 0, tzinfo=UTC))
    store = JsonlMessageStore(tmp_path / "store", clock=clock)
    store.append(message_id="d5", author="u", text="jan5")
    clock.now = datetime(2026, 1, 6, 10, 0, tzinfo=UTC)
    store.append(message_id="d6", author="u", text="jan6")
    clock.now = datetime(2026, 1, 8, 12, 0, tzinfo=UTC)
    assert store.next_day(date(2026, 1, 4)) == date(2026, 1, 5)
    assert store.next_day(date(2026, 1, 5)) == date(2026, 1, 6)
    assert store.next_day(date(2026, 1, 6)) == date(2026, 1, 8)
    assert store.next_day(date(2026, 1, 8)) is None


def test_webchat_append_keeps_legacy_signature() -> None:
    assert list(inspect.signature(WebChatStore.append).parameters) == [
        "self",
        "message_id",
        "author",
        "text",
        "thread_ts",
        "kind",
        "status",
        "task_uuid",
        "bookmarked",
        "reaction",
        "files",
        "extra",
    ]

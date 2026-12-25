"""AskStore answer, refusals, time checks, expiry, retention and broken files."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mltgnt.ask import Ask, AskOption, AskStore, AskStoreError

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)


def _ask(mid: str = "m1", **kw: object) -> Ask:
    base: dict = dict(
        message_id=mid,
        space="s",
        thread=None,
        text="q",
        options=(AskOption("yes", "Yes"), AskOption("no", "No")),
        stamps=("s1", "s2"),
        audience=(),
        created_at=NOW - HOUR,
        expires_at=NOW + HOUR,
    )
    base.update(kw)
    return Ask(**base)


def _store(tmp_path: Path, *asks: Ask) -> AskStore:
    store = AskStore(tmp_path)
    for a in asks:
        store.add(a)
    return store


def _find(store: AskStore, mid: str, now: datetime = NOW) -> Ask:
    return next(a for a in store.load(now) if a.message_id == mid)


def test_answer_success_persists(tmp_path: Path) -> None:
    store = _store(tmp_path, _ask(audience=("alice",)))
    got = store.answer("m1", "s2", "alice", NOW)
    assert got is not None
    assert (got.status, got.answer_key, got.answered_by, got.closed_at) == (
        "answered", "no", "alice", NOW,
    )
    assert AskStore(tmp_path).load(NOW) == (got,)


@pytest.mark.parametrize(
    "case",
    ["missing", "answered", "expired", "bad_stamp", "not_in_audience"],
)
def test_answer_refusals_leave_ask_unchanged(tmp_path: Path, case: str) -> None:
    store = _store(tmp_path, _ask(audience=("alice",)))
    mid, stamp, author, now = "m1", "s1", "alice", NOW
    if case == "missing":
        mid = "nope"
    elif case == "answered":
        assert store.answer("m1", "s1", "alice", NOW) is not None
        stamp = "s2"
    elif case == "expired":
        now = NOW + HOUR
    elif case == "bad_stamp":
        stamp = "zz"
    else:
        author = "mallory"
    before = _find(store, "m1", now)
    assert store.answer(mid, stamp, author, now) is None
    assert _find(store, "m1", now) == before
    if case != "answered":
        assert before.status == "open" and before.answer_key is None
    else:
        assert (before.answer_key, before.answered_by) == ("yes", "alice")


def test_add_rejects_duplicate_and_naive_times(tmp_path: Path) -> None:
    store = _store(tmp_path, _ask())
    with pytest.raises(ValueError, match="already exists"):
        store.add(_ask())
    naive = datetime(2026, 1, 1)
    with pytest.raises(ValueError, match="created_at"):
        store.add(_ask("m2", created_at=naive))
    with pytest.raises(ValueError, match="expires_at"):
        store.add(_ask("m3", expires_at=naive))
    assert [a.message_id for a in store.load(NOW)] == ["m1"]


def test_naive_now_is_rejected(tmp_path: Path) -> None:
    store = _store(tmp_path, _ask())
    naive = datetime(2026, 1, 1)
    with pytest.raises(ValueError, match="now"):
        store.load(naive)
    with pytest.raises(ValueError, match="now"):
        store.answer("m1", "s1", "a", naive)
    with pytest.raises(ValueError, match="now"):
        store.expire(naive)


def test_expire_marks_only_due_open_asks(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        _ask("due", expires_at=NOW),
        _ask("later"),
        _ask("done", expires_at=NOW + HOUR),
    )
    answered = store.answer("done", "s1", "a", NOW - HOUR // 2)
    assert answered is not None
    got = store.expire(NOW)
    assert [a.message_id for a in got] == ["due"]
    assert got[0].status == "expired" and got[0].closed_at == NOW
    assert _find(store, "due") == got[0]
    assert _find(store, "later").status == "open"
    assert _find(store, "done") == answered
    assert store.expire(NOW) == ()


def test_load_drops_old_closed_asks_and_rewrites_file(tmp_path: Path) -> None:
    store = _store(tmp_path, _ask("old_ans"), _ask("old_exp", expires_at=NOW), _ask("open"))
    assert store.answer("old_ans", "s1", "a", NOW) is not None
    store.expire(NOW)
    later = NOW + timedelta(days=8)
    assert [a.message_id for a in store.load(later)] == ["open"]
    ids = [e["message_id"] for e in json.loads((tmp_path / "asks.json").read_text())["asks"]]
    assert ids == ["open"]


def test_load_keeps_recently_closed(tmp_path: Path) -> None:
    store = _store(tmp_path, _ask("a"), _ask("b", expires_at=NOW))
    store.expire(NOW)
    assert {a.message_id for a in store.load(NOW + timedelta(days=6))} == {"a", "b"}
    assert {a.message_id for a in store.load(NOW + timedelta(days=8))} == {"a"}


def _valid_entry(tmp_path: Path) -> dict:
    d = tmp_path / "src"
    AskStore(d).add(_ask(thread="t"))
    return json.loads((d / "asks.json").read_text())["asks"][0]


_ENTRY_CASES = [
    ("created_at", None), ("created_at", "garbage"), ("created_at", "2026-01-01T00:00:00"),
    ("expires_at", None), ("expires_at", "garbage"), ("expires_at", "2026-01-01T00:00:00"),
    ("closed_at", "garbage"), ("closed_at", "2026-01-01T00:00:00"),
    ("options", "x"), ("options", ["x"]), ("options", [{"key": 1, "label": "l"}]),
    ("options", [{"key": "k"}]),
    ("stamps", "x"), ("audience", "x"),
    ("message_id", 5), ("space", 5), ("text", 5), ("status", 5),
    ("thread", 5), ("answer_key", 5), ("answered_by", 5),
    ("status", "weird"),
]


@pytest.mark.parametrize(("field", "value"), _ENTRY_CASES)
def test_load_rejects_bad_entry_field(tmp_path: Path, field: str, value: object) -> None:
    entry = _valid_entry(tmp_path)
    if value is None:
        del entry[field]
    else:
        entry[field] = value
    d = tmp_path / "bad"
    d.mkdir()
    path = d / "asks.json"
    path.write_text(json.dumps({"asks": [entry]}), encoding="utf-8")
    with pytest.raises(AskStoreError, match="asks.json"):
        AskStore(d).load(NOW)


@pytest.mark.parametrize(
    "content",
    [b"{not json", b"\xff\xfe\x00bad", b"[]", b'{"asks": {}}', b'{"asks": [1]}', b'{}'],
)
def test_load_rejects_broken_file(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "asks.json").write_bytes(content)
    with pytest.raises(AskStoreError, match="asks.json") as info:
        AskStore(tmp_path).load(NOW)
    assert info.value.code == "ASK_STORE_INVALID"

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from mltgnt.media._core.pending import PendingStore
from mltgnt.media.hub import subscriber as hub_sub
from mltgnt.media.hub.subscriber import HubSubscriber


def _hub(tmp_path: Path) -> HubSubscriber:
    sub = object.__new__(HubSubscriber)
    sub._config = SimpleNamespace(resolved_cursor_dir=tmp_path / "cursors")
    return sub


def test_pending_store_round_trip(tmp_path: Path) -> None:
    store = PendingStore(tmp_path / "pending", prefix="p-")
    data = {"name": "\u65e5\u672c\u8a9e", "n": 1}
    store.save("abc", data)
    assert store.load("abc") == data
    assert list((tmp_path / "pending").glob(".*.tmp")) == []


def test_hub_save_state_writes_json(tmp_path: Path) -> None:
    sub = _hub(tmp_path)
    sub._save_state("room", "c1", ["a", "b"])
    saved = json.loads(sub._cursor_path("room").read_text(encoding="utf-8"))
    assert saved == {"cursor": "c1", "recent_ids": ["a", "b"]}


def test_hub_save_state_logs_warning_on_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(hub_sub, "atomic_write_text", boom)
    with caplog.at_level(logging.WARNING):
        _hub(tmp_path)._save_state("room", "c1", [])
    assert "failed to save cursor" in caplog.text


_BROKEN = {"bad-json": b"{oops", "not-object": b"[1]", "bad-utf8": b"\xff\xfe"}


def test_pending_items_warns_per_broken_file(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    store = PendingStore(tmp_path, prefix="p-")
    store.save("good", {"a": 1})
    for uid, raw in _BROKEN.items():
        (tmp_path / f"p-{uid}.json").write_bytes(raw)
    with caplog.at_level(logging.WARNING, logger="mltgnt.media._core.pending"):
        result = store.items()
    assert result == [("good", {"a": 1})]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == len(_BROKEN)
    for uid in _BROKEN:
        assert sum(str(tmp_path / f"p-{uid}.json") in r.getMessage() for r in warnings) == 1


@pytest.mark.parametrize("uid", list(_BROKEN))
def test_pending_consume_broken_record(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, uid: str
) -> None:
    store = PendingStore(tmp_path, prefix="p-")
    path = tmp_path / f"p-{uid}.json"
    path.write_bytes(_BROKEN[uid])
    with caplog.at_level(logging.WARNING, logger="mltgnt.media._core.pending"):
        assert store.consume(uid) is None
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert str(path) in warnings[0].getMessage()
    assert "removed" in warnings[0].getMessage()
    assert ".consumed" not in warnings[0].getMessage()
    assert not path.exists()
    assert not path.with_suffix(".consumed").exists()


def test_pending_missing_record_is_silent(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    store = PendingStore(tmp_path, prefix="p-")
    with caplog.at_level(logging.DEBUG, logger="mltgnt.media._core.pending"):
        assert store.load("nope") is None
        assert store.consume("nope") is None
    assert caplog.records == []

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from mltgnt.media._core.pending import PendingStore
from mltgnt.media.hub import subscriber as hub_sub
from mltgnt.media.hub.subscriber import HubSubscriber
from mltgnt.media.matrix import subscriber as matrix_sub
from mltgnt.media.matrix.subscriber import MatrixSubscriber


def _hub(tmp_path: Path) -> HubSubscriber:
    sub = object.__new__(HubSubscriber)
    sub._config = SimpleNamespace(resolved_cursor_dir=tmp_path / "cursors")
    return sub


def _matrix(tmp_path: Path) -> MatrixSubscriber:
    sub = object.__new__(MatrixSubscriber)
    sub._config = SimpleNamespace(state_dir=str(tmp_path / "state"))
    return sub


def test_pending_store_round_trip(tmp_path: Path) -> None:
    store = PendingStore(tmp_path / "pending", prefix="p-")
    data = {"name": "日本語", "n": 1}
    store.save("abc", data)
    assert store.load("abc") == data
    assert list((tmp_path / "pending").glob(".*.tmp")) == []


def test_hub_save_state_writes_json(tmp_path: Path) -> None:
    sub = _hub(tmp_path)
    sub._save_state("room", "c1", ["a", "b"])
    saved = json.loads(sub._cursor_path("room").read_text(encoding="utf-8"))
    assert saved == {"cursor": "c1", "recent_ids": ["a", "b"]}


def test_matrix_save_state_writes_json(tmp_path: Path) -> None:
    sub = _matrix(tmp_path)
    sub._save_state("nb", ["x"])
    saved = json.loads(sub._state_path().read_text(encoding="utf-8"))
    assert saved == {"next_batch": "nb", "encrypted_notified": ["x"]}


def test_hub_save_state_logs_warning_on_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(hub_sub, "atomic_write_text", boom)
    with caplog.at_level(logging.WARNING):
        _hub(tmp_path)._save_state("room", "c1", [])
    assert "failed to save cursor" in caplog.text


def test_matrix_save_state_logs_warning_on_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(matrix_sub, "atomic_write_text", boom)
    with caplog.at_level(logging.WARNING):
        _matrix(tmp_path)._save_state("nb", [])
    assert "failed to save sync state" in caplog.text

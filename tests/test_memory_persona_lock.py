"""persona_memory_lock: flock-based lock, crash release, error propagation."""
from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from ghdag.core.exceptions import FileLockTimeoutError

import mltgnt.config as config_mod
from mltgnt.config import MemoryConfig
from mltgnt.memory.api import append_memory_entry, memory_file_path, persona_memory_lock

STEM = "alice"
NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def _holder(chat_dir: str, ready, release) -> None:
    cfg = MemoryConfig(chat_dir=Path(chat_dir), commit_debounce_sec=None)
    with persona_memory_lock(cfg, STEM, timeout_sec=5) as ok:
        if not ok:
            return
        ready.set()
        release.wait(60)


def _make_config(tmp_path: Path, timeout: float) -> MemoryConfig:
    (tmp_path / "memory" / STEM).mkdir(parents=True, exist_ok=True)
    return MemoryConfig(
        chat_dir=tmp_path,
        chat_memory_dir=tmp_path / "memory",
        commit_debounce_sec=None,
        lock_timeout_sec=timeout,
    )


@pytest.fixture
def child(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    proc = ctx.Process(target=_holder, args=(str(tmp_path), ready, release))
    proc.start()
    assert ready.wait(30), "child did not take the lock"
    yield proc
    # A killed child may die holding the Event's internal lock; set() would block.
    if proc.is_alive():
        release.set()
    proc.join(10)
    if proc.is_alive():
        proc.kill()
        proc.join()


def _append(cfg) -> bool:
    return append_memory_entry(cfg, STEM, "user", "hello", at=NOW, source_tag="slack")


def test_append_false_while_child_holds_lock(tmp_path, child):
    cfg = _make_config(tmp_path, 0.3)
    start = time.monotonic()
    assert _append(cfg) is False
    assert time.monotonic() - start >= 0.25
    path = memory_file_path(cfg, STEM)
    assert not path.exists() or path.read_text(encoding="utf-8").strip() == ""


def test_lock_released_when_holder_killed(tmp_path, child):
    cfg = _make_config(tmp_path, 10)
    os.kill(child.pid, signal.SIGKILL)
    child.join(10)
    start = time.monotonic()
    assert _append(cfg) is True
    assert time.monotonic() - start < 2
    assert (tmp_path / f".lock-memory-{STEM}").exists()


@pytest.mark.parametrize(
    "exc",
    [ValueError("boom"), FileLockTimeoutError("x"), OSError("disk")],
    ids=["custom", "file-lock-timeout", "oserror"],
)
def test_body_exception_propagates_and_releases(tmp_path, exc):
    cfg = _make_config(tmp_path, 1)
    with pytest.raises(type(exc)) as info:
        with persona_memory_lock(cfg, STEM) as ok:
            assert ok is True
            raise exc
    assert info.value is exc
    start = time.monotonic()
    with persona_memory_lock(cfg, STEM, timeout_sec=1) as ok:
        assert ok is True
    assert time.monotonic() - start < 0.5


def test_negative_timeout_free_and_held(tmp_path, child):
    cfg = _make_config(tmp_path, 1)
    with persona_memory_lock(cfg, STEM, timeout_sec=-1) as ok:
        assert ok is False


def test_negative_timeout_when_free(tmp_path):
    cfg = _make_config(tmp_path, 1)
    with persona_memory_lock(cfg, STEM, timeout_sec=-1) as ok:
        assert ok is True


def test_stale_threshold_warns_once(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(config_mod, "_LOCK_STALE_WARNED", False)
    with caplog.at_level(logging.WARNING, logger="mltgnt.config"):
        MemoryConfig(chat_dir=tmp_path, lock_stale_threshold_sec=300)
        MemoryConfig(chat_dir=tmp_path, lock_stale_threshold_sec=300)
    msgs = [r for r in caplog.records if "lock_stale_threshold_sec" in r.getMessage()]
    assert len(msgs) == 1


def test_default_config_logs_nothing(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(config_mod, "_LOCK_STALE_WARNED", False)
    with caplog.at_level(logging.WARNING, logger="mltgnt.config"):
        MemoryConfig(chat_dir=tmp_path)
    assert not caplog.records

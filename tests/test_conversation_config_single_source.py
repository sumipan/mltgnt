"""Conversation storage paths come only from the active ConversationConfig."""

from __future__ import annotations

import pytest

import mltgnt.conversation as conv
from mltgnt.agent import dispatch_preflight
from mltgnt.config import ConversationConfig
from mltgnt.conversation import (
    session_compact,
    session_store,
    thread_index,
    thread_persona_store,
    thread_queue,
)
from mltgnt.exceptions import NotConfiguredError


def _reset(monkeypatch):
    for mod in (conv, thread_queue, session_store, thread_index, thread_persona_store, session_compact):
        monkeypatch.setattr(mod, "_active_config", None)
    monkeypatch.setattr(thread_persona_store, "_store_path_override", None)


def _config(base):
    return ConversationConfig(
        queue_dir=base / "queue",
        sessions_dir=base / "sessions",
        ledger_dir=base / "ledger",
        thread_index_dir=base / "thread_index",
        thread_persona_path=base / "thread_persona.jsonl",
    )


def test_removed_names_are_absent():
    assert not hasattr(thread_queue, "THREAD_QUEUE_DIR")
    assert "THREAD_QUEUE_DIR" not in thread_queue.__all__
    for name in ("configure_paths", "_sessions_dir_override", "_ledger_dir_override"):
        assert not hasattr(session_store, name)
    assert "configure_paths" not in session_store.__all__
    for name in ("utc_now", "build_thread_tail", "SKILL_ESTIMATE_THREAD_TAIL_CHARS"):
        assert not hasattr(dispatch_preflight, name)


def test_second_configure_replaces_first(tmp_path, monkeypatch):
    _reset(monkeypatch)
    a, b = _config(tmp_path / "a"), _config(tmp_path / "b")
    conv.configure(a)
    assert thread_queue._thread_queue_dir() == a.queue_dir
    assert session_store.sessions_dir() == a.sessions_dir
    conv.configure(b)
    assert thread_queue._thread_queue_dir() == b.queue_dir
    assert session_store.sessions_dir() == b.sessions_dir
    assert session_store._ledger_dir() == b.ledger_dir


def test_unconfigured_hint_names_only_configure(monkeypatch):
    monkeypatch.setattr(session_store, "_active_config", None)
    with pytest.raises(NotConfiguredError) as excinfo:
        session_store.sessions_dir()
    assert "mltgnt.conversation.configure(" in excinfo.value.hint
    assert "configure_paths" not in excinfo.value.hint

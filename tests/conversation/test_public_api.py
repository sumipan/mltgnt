"""Public names and injection points of mltgnt.conversation modules (#4024, #5045)."""
from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path

import pytest

from mltgnt.config import ConversationConfig
from mltgnt.conversation import (
    configure as conversation_configure,
    session_compact,
    session_store,
    thread_index,
    thread_persona_store,
    thread_queue,
)


def _patch_module_datetime(monkeypatch: pytest.MonkeyPatch, module: object, now: datetime) -> None:
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: timezone | None = None) -> datetime:
            return now if tz is not None else now.replace(tzinfo=None)

    monkeypatch.setattr(module, "datetime", FixedDatetime)


@pytest.fixture
def config(tmp_path: Path) -> ConversationConfig:
    return ConversationConfig(
        queue_dir=tmp_path / "queue",
        sessions_dir=tmp_path / "sessions",
        ledger_dir=tmp_path / "ledger",
        thread_index_dir=tmp_path / "thread-index",
        thread_persona_path=tmp_path / "thread-persona-map.jsonl",
        thread_persona_ttl_days=30,
    )


# --- thread_queue ---------------------------------------------------------


def test_config_attribute_replacement_is_used_by_admit(
    config: ConversationConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(thread_queue, "THREAD_QUEUE_DIR", config.queue_dir)
    monkeypatch.setattr(thread_queue, "_locks", {})
    monkeypatch.setattr(
        thread_queue,
        "thread_queue_config",
        lambda: {"stale_after_sec": 3600, "max_queued": 0, "cleanup_ttl_days": 14},
    )
    assert thread_queue.admit("C1:1.0", "a", message_ts="1.1").status == "accepted"
    assert thread_queue.admit("C1:1.0", "b", message_ts="1.2").status == "rejected"


def test_read_state_and_is_stale(
    config: ConversationConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(thread_queue, "THREAD_QUEUE_DIR", config.queue_dir)
    assert thread_queue.read_state("C1:missing")["status"] == "idle"
    now = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
    _patch_module_datetime(monkeypatch, thread_queue, now)
    old = (now - timedelta(seconds=10)).isoformat()
    assert thread_queue.is_stale({"status": "running", "started_at": old}, 5) is True
    assert thread_queue.is_stale({"status": "running", "started_at": old}, 60) is False
    assert thread_queue.is_stale({"status": "idle", "started_at": old}, 5) is False


# --- conversation.configure -----------------------------------------------


def test_conversation_configure_reaches_all_modules(
    config: ConversationConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mltgnt.conversation as conversation

    # Register current values so monkeypatch restores them at teardown.
    for module, name in [
        (conversation, "_active_config"),
        (thread_queue, "_active_config"),
        (thread_queue, "THREAD_QUEUE_DIR"),
        (session_store, "_active_config"),
        (session_store, "_sessions_dir_override"),
        (session_store, "_ledger_dir_override"),
        (thread_index, "_active_config"),
        (thread_persona_store, "_active_config"),
        (thread_persona_store, "_store_path_override"),
        (session_compact, "_active_config"),
    ]:
        monkeypatch.setattr(module, name, getattr(module, name))

    conversation_configure(config)

    assert thread_queue._active_config is config
    assert session_store._active_config is config
    assert thread_index._active_config is config
    assert thread_persona_store._active_config is config
    assert session_compact._active_config is config
    assert thread_queue.THREAD_QUEUE_DIR is config.queue_dir
    assert session_store._sessions_dir_override is config.sessions_dir
    assert session_store._ledger_dir_override is config.ledger_dir
    assert thread_persona_store._store_path_override is config.thread_persona_path


# --- thread_persona_store -------------------------------------------------


def test_is_expired_boundary(config: ConversationConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(thread_persona_store, "_active_config", config)
    assert thread_persona_store.ttl_days() == 30
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    exact = ts + timedelta(days=30)
    assert thread_persona_store.is_expired(ts.isoformat(), now=exact) is False
    assert (
        thread_persona_store.is_expired(ts.isoformat(), now=exact + timedelta(seconds=1))
        is True
    )
    assert thread_persona_store.is_expired("not-a-ts", now=exact) is True


def test_compact_writes_entries(config: ConversationConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(thread_persona_store, "_active_config", config)
    monkeypatch.setattr(thread_persona_store, "_store_path_override", None)
    now = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
    _patch_module_datetime(monkeypatch, thread_persona_store, now)
    ts = now.isoformat()
    thread_persona_store.compact({"C1": ("persona-a", ts)})
    assert thread_persona_store.load() == {"C1": "persona-a"}
    assert isinstance(thread_persona_store.LOCK, type(threading.Lock()))


# --- session_compact / session_store --------------------------------------


def test_session_compact_helpers(config: ConversationConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    turns = [
        {"role": "user", "content": "abc"},
        {"role": "assistant", "persona": "persona-a", "content": "def"},
    ]
    assert session_compact.estimate_tokens(turns) == 2.0
    formatted = session_compact.format_turns_for_prompt(turns, [{"content": "old"}])
    assert formatted.splitlines() == [
        "[compacted] old",
        "[user] abc",
        "[assistant:persona-a] def",
    ]
    assert session_compact.build_prompt(turns, []).endswith(
        session_compact.format_turns_for_prompt(turns, [])
    )
    monkeypatch.setattr(session_compact, "_active_config", config)
    assert session_compact.audit_path() == config.sessions_dir.parent / "audit.jsonl"


def test_sessions_dir(config: ConversationConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session_store, "_active_config", config)
    monkeypatch.setattr(session_store, "_sessions_dir_override", None)
    assert session_store.sessions_dir() == config.sessions_dir


# --- thread_index ---------------------------------------------------------


def test_register_bot_post_writes_default_post_and_index(
    config: ConversationConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    monkeypatch.setattr(thread_index, "_active_config", config)
    thread_index.register_bot_post("C1:1.0", "1.2", "uid-2", content="body2")
    default_path = config.thread_index_dir.parent / "posts" / "uid-2.md"
    assert default_path.read_text(encoding="utf-8") == "body2"
    index_path = config.thread_index_dir / "C1-1.0.jsonl"
    lines = index_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["posted_ts"] == "1.2"
    assert entry["result_path"] == str(default_path)

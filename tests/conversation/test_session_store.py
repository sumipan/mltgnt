"""Conversation-id-based session_store tests (#3317).

Do not import ghdag; resume support is decided via injected callbacks.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mltgnt.config import ConversationConfig


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    sessions_dir = tmp_path / "sessions"
    ledger_dir = tmp_path / "ledger"
    sessions_dir.mkdir()
    ledger_dir.mkdir()
    config = ConversationConfig(
        queue_dir=tmp_path / "queue",
        sessions_dir=sessions_dir,
        ledger_dir=ledger_dir,
        thread_index_dir=tmp_path / "thread-index",
        thread_persona_path=tmp_path / "thread-persona-map.jsonl",
    )
    import mltgnt.conversation as conversation
    import mltgnt.conversation.session_store as ss

    conversation.configure(config)
    prev_check = ss._resume_check
    ss.configure_resume_check(None)
    yield {"sessions": sessions_dir, "ledger": ledger_dir}
    ss.configure_resume_check(prev_check)


def test_append_and_load_turns_by_conversation_id(isolated_store):
    from mltgnt.conversation import session_store as ss

    cid = "C123:1.0"
    ss.append_turn(cid, role="user", content="hello")
    ss.append_turn(cid, role="assistant", content="hi", persona_id="p1")
    turns = ss.load_turns(cid)
    assert len(turns) == 2
    assert turns[0]["role"] == "user"
    assert turns[1]["persona"] == "p1"


def test_latest_session_reads_ledger_file(isolated_store):
    from mltgnt.conversation import session_store as ss

    from mltgnt.interfaces import id_map

    cid = "C123:1.0"
    key = id_map.storage_key(cid)
    ledger_path = isolated_store["ledger"] / f"{key}.json"
    ledger_path.write_text(
        json.dumps(
            {
                "engine": "claude",
                "session_id": "sess-abc",
                "created_at": "2030-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    record = ss.latest_session(cid)
    assert record is not None
    assert record.engine == "claude"
    assert record.session_id == "sess-abc"
    ledger_path.unlink()
    assert ss.latest_session(cid) is None


def test_load_turns_skips_unreadable_lines_with_warning(isolated_store, caplog) -> None:
    import logging

    from mltgnt.conversation import session_store as ss

    caplog.set_level(logging.WARNING, logger="mltgnt.conversation.session_store")
    cid = "C-warn:1.0"
    path = ss.session_path(cid)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '{"kind": "turn", "role": "user", "content": "a", "ts": "t"}',
        "{broken",
        '{"kind": "turn", "role": "user", "content": "c", "ts": "t"}',
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    turns = ss.load_turns(cid)
    assert len(turns) == 2
    assert turns[0]["content"] == "a"
    assert turns[1]["content"] == "c"
    warnings = [
        rec
        for rec in caplog.records
        if rec.name == "mltgnt.conversation.session_store"
        and rec.levelname == "WARNING"
    ]
    assert len(warnings) == 1
    msg = warnings[0].getMessage()
    assert str(path) in msg
    assert "lines [2]" in msg
    assert "repair or remove" in msg


def test_turn_session_round_trip_per_combo(isolated_store) -> None:
    """Issue #10309 AC13."""
    from datetime import UTC, datetime

    from mltgnt.conversation import session_store as ss

    started = datetime(2026, 1, 2, 3, 4, tzinfo=UTC)
    cid = "C-turn:1.0"
    rec_a = ss.TurnSessionRecord(
        task_uuid="uuid-a",
        started_at=started,
        last_used_at=started,
        turns=1,
        fixed_hash="fa",
        memory_hash="ma",
    )
    rec_b = ss.TurnSessionRecord(
        task_uuid="uuid-b",
        started_at=started,
        last_used_at=started,
        turns=2,
        fixed_hash="fb",
        memory_hash="mb",
    )
    ss.save_turn_session(cid, "persona-a", "claude", "m1", rec_a)
    ss.save_turn_session(cid, "persona-a", "cursor", "auto", rec_b)
    assert ss.load_turn_session(cid, "persona-a", "claude", "m1") == rec_a
    assert ss.load_turn_session(cid, "persona-a", "cursor", "auto") == rec_b

    broken_path = ss._turn_session_path(cid, "persona-a", "claude", "m1")
    broken_path.write_text("{broken", encoding="utf-8")
    assert ss.load_turn_session(cid, "persona-a", "claude", "m1") is None

    ss.drop_turn_session(cid, "persona-a", "claude", "m1")
    assert ss.load_turn_session(cid, "persona-a", "claude", "m1") is None


def test_public_api_exports():
    import mltgnt.conversation as conversation

    for name in (
        "thread_queue",
        "thread_persona_store",
        "session_store",
        "thread_index",
        "session_compact",
        "configure",
    ):
        assert hasattr(conversation, name), name

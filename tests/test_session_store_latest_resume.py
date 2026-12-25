"""latest_session / load_turn_session / load_turns through the public entry points."""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime

import pytest

import mltgnt.conversation
from mltgnt.config import ConversationConfig
from mltgnt.conversation import (
    session_compact,
    session_store,
    thread_index,
    thread_persona_store,
    thread_queue,
)
from mltgnt.conversation.session_store import (
    TurnSessionRecord,
    append_turn,
    latest_session,
    load_turn_session,
    load_turns,
    save_turn_session,
    session_path,
)
from mltgnt.interfaces.id_map import storage_key

CONV = "slack:C1/T1"
T0 = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _conf(monkeypatch, tmp_path):
    monkeypatch.delenv("THREAD_PERSONA_TTL_DAYS", raising=False)
    for module in (
        mltgnt.conversation,
        thread_queue,
        session_store,
        thread_index,
        thread_persona_store,
        session_compact,
    ):
        monkeypatch.setattr(module, "_active_config", module._active_config)
    monkeypatch.setattr(
        thread_persona_store, "_store_path_override", thread_persona_store._store_path_override
    )
    monkeypatch.setattr(thread_persona_store, "_on_set", thread_persona_store._on_set)
    base = tmp_path / "conv"
    cfg = ConversationConfig(
        queue_dir=base / "queue",
        sessions_dir=base / "sessions",
        ledger_dir=base / "ledger",
        thread_index_dir=base / "index",
        thread_persona_path=base / "persona.jsonl",
    )
    mltgnt.conversation.configure(cfg)
    return cfg


@pytest.fixture
def ledger(_conf):
    return _conf.ledger_dir / f"{storage_key(CONV)}.json"


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


def _record():
    return TurnSessionRecord("uuid-1", T0, T0, 3, "fh", "mh")


def _turn_file(cfg):
    (path,) = cfg.ledger_dir.glob("*.turn-*.json")
    return path


def test_latest_session_missing_is_none():
    assert latest_session(CONV) is None


def test_latest_session_returns_record(ledger):
    _write(ledger, {"engine": "e", "session_id": "s", "created_at": "2026-01-02T03:04:05+00:00"})
    rec = latest_session(CONV)
    assert (rec.engine, rec.session_id, rec.created_at) == ("e", "s", T0)
    assert (rec.parent_session_id, rec.is_compacted, rec.summary_tokens) == (None, False, None)


def test_latest_session_naive_created_at_is_utc(ledger):
    _write(ledger, {"engine": "e", "session_id": "s", "created_at": "2026-01-02T03:04:05"})
    assert latest_session(CONV).created_at == T0


def test_latest_session_wrong_typed_fields_default(ledger):
    _write(
        ledger,
        {
            "engine": "e",
            "session_id": "s",
            "created_at": "2026-01-02T03:04:05",
            "parent_session_id": 5,
            "is_compacted": "yes",
            "summary_tokens": "many",
        },
    )
    rec = latest_session(CONV)
    assert (rec.parent_session_id, rec.is_compacted, rec.summary_tokens) == (None, False, None)


def test_latest_session_valid_optional_fields(ledger):
    _write(
        ledger,
        {
            "engine": "e",
            "session_id": "s",
            "created_at": "2026-01-02T03:04:05",
            "parent_session_id": "p",
            "is_compacted": True,
            "summary_tokens": 7,
        },
    )
    rec = latest_session(CONV)
    assert (rec.parent_session_id, rec.is_compacted, rec.summary_tokens) == ("p", True, 7)


@pytest.mark.parametrize("extra", [{}, {"created_at": "not-a-date"}, {"created_at": ""}])
def test_latest_session_created_at_falls_back_to_mtime(ledger, extra):
    _write(ledger, {"engine": "e", "session_id": "s", **extra})
    ts = 1_700_000_000
    os.utime(ledger, (ts, ts))
    assert latest_session(CONV).created_at == datetime.fromtimestamp(ts, UTC)


@pytest.mark.parametrize(
    "data",
    [
        "{not json",
        "[1, 2]",
        {"engine": "", "session_id": "s"},
        {"engine": "e", "session_id": ""},
        {"engine": "e"},
        {"session_id": "s"},
    ],
)
def test_latest_session_invalid_is_none(ledger, data):
    _write(ledger, data)
    assert latest_session(CONV) is None


@pytest.mark.parametrize(
    "other",
    [("p2", "eng", "m"), ("p", "eng2", "m"), ("p", "eng", "m2"), ("p", "eng", None)],
)
def test_load_turn_session_requires_matching_key(other):
    save_turn_session(CONV, "p", "eng", "m", _record())
    assert load_turn_session(CONV, "p", "eng", "m") == _record()
    assert load_turn_session(CONV, *other) is None


def test_load_turn_session_missing_is_none():
    assert load_turn_session(CONV, "p", "eng", "m") is None


def _saved_payload(cfg, **override):
    save_turn_session(CONV, "p", "eng", "m", _record())
    path = _turn_file(cfg)
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(override)
    _write(path, data)


@pytest.mark.parametrize(
    "override",
    [
        {"task_uuid": ""},
        {"turns": "3"},
        {"fixed_hash": 1},
        {"memory_hash": None},
        {"started_at": ""},
        {"started_at": "garbage"},
        {"last_used_at": "garbage"},
        {"started_at": None},
    ],
)
def test_load_turn_session_invalid_field_is_none(_conf, override):
    _saved_payload(_conf, **override)
    assert load_turn_session(CONV, "p", "eng", "m") is None


@pytest.mark.parametrize("raw", ["{broken", "[1]"])
def test_load_turn_session_bad_file_is_none(_conf, raw):
    save_turn_session(CONV, "p", "eng", "m", _record())
    _write(_turn_file(_conf), raw)
    assert load_turn_session(CONV, "p", "eng", "m") is None


def test_load_turn_session_naive_started_at_is_utc(_conf):
    _saved_payload(_conf, started_at="2026-01-02T03:04:05", last_used_at="2026-01-02T03:04:05")
    rec = load_turn_session(CONV, "p", "eng", "m")
    assert rec.started_at == T0
    assert rec.last_used_at == T0


def test_load_turns_skips_unreadable_lines():
    append_turn(CONV, "user", "one")
    with session_path(CONV).open("a", encoding="utf-8") as f:
        f.write("{broken\n\n   \n[1, 2]\n\"text\"\n")
    append_turn(CONV, "assistant", "two\u3042", persona_id="p")
    turns = load_turns(CONV)
    assert [t["content"] for t in turns] == ["one", "two\u3042"]
    assert turns[1]["persona"] == "p"

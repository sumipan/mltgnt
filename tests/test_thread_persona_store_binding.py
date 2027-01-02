"""thread_persona_store binding: set_persona, configure_on_set and load validation."""
from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime, timedelta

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
from mltgnt.conversation.thread_persona_store import configure_on_set, load, set_persona

CONV = "slack:C1/T1"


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
    monkeypatch.setattr(thread_persona_store, "_on_set", None)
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


def _lines(cfg):
    return [json.loads(x) for x in cfg.thread_persona_path.read_text(encoding="utf-8").splitlines()]


def _write(cfg, entries):
    cfg.thread_persona_path.write_text(
        "".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8"
    )


def test_load_missing_store_is_empty():
    assert load() == {}


def test_set_persona_appends_calls_callback_and_last_wins(_conf):
    calls = []
    configure_on_set(lambda key, persona: calls.append((key, persona)))
    set_persona(CONV, "a")
    set_persona(CONV, "b\u3042")
    assert calls == [(CONV, "a"), (CONV, "b\u3042")]
    lines = _lines(_conf)
    assert [(e["key"], e["persona"]) for e in lines] == [(CONV, "a"), (CONV, "b\u3042")]
    assert load() == {CONV: "b\u3042"}


def test_set_persona_survives_failing_callback(_conf):
    def boom(key, persona):
        raise RuntimeError("fail")

    configure_on_set(boom)
    set_persona(CONV, "a")
    assert load() == {CONV: "a"}


def test_load_filters_entries(_conf):
    now = datetime.now(UTC)
    ttl = _conf.thread_persona_ttl_days
    fresh = (now - timedelta(hours=1)).isoformat()
    naive = (now - timedelta(hours=1)).replace(tzinfo=None).isoformat()
    old = (now - timedelta(days=ttl + 1)).isoformat()
    _write(
        _conf,
        [
            {"key": "ok", "persona": "p1", "ts": fresh},
            {"key": "naive", "persona": "p2", "ts": naive},
            {"key": "old", "persona": "p3", "ts": old},
            {"key": "bad-ts", "persona": "p4", "ts": "yesterday"},
            {"key": 1, "persona": "p5", "ts": fresh},
            {"key": "np", "persona": 2, "ts": fresh},
            {"key": "nt", "persona": "p6", "ts": 3},
        ],
    )
    assert load() == {"ok": "p1", "naive": "p2"}
    # compaction rewrote the store with only the kept entries
    assert [e["key"] for e in _lines(_conf)] == ["ok", "naive"]


def test_set_persona_parent_is_a_file_does_not_raise(_conf, tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    mltgnt.conversation.configure(
        dataclasses.replace(_conf, thread_persona_path=blocker / "persona.jsonl")
    )
    set_persona(CONV, "a")
    assert blocker.read_text(encoding="utf-8") == "x"


def test_load_directory_store_is_empty(_conf, tmp_path):
    store = tmp_path / "dir-store"
    store.mkdir()
    mltgnt.conversation.configure(dataclasses.replace(_conf, thread_persona_path=store))
    assert load() == {}


def _copy_path(cfg):
    path = cfg.thread_persona_path
    return path.with_name(path.name + ".unreadable.jsonl")


def test_load_copies_dropped_lines_before_rewrite(_conf):
    now = datetime.now(UTC)
    fresh = (now - timedelta(hours=1)).isoformat()
    old = (now - timedelta(days=_conf.thread_persona_ttl_days + 1)).isoformat()
    bad_json = "{not json"
    bad_key = json.dumps({"key": 1, "persona": "p", "ts": fresh})
    _conf.thread_persona_path.write_text(
        "\n".join(
            [
                json.dumps({"key": "ok", "persona": "p1", "ts": fresh}),
                bad_json,
                bad_key,
                json.dumps({"key": "old", "persona": "p3", "ts": old}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert load() == {"ok": "p1"}
    assert _copy_path(_conf).read_text(encoding="utf-8") == f"{bad_json}\n{bad_key}\n"
    assert [e["key"] for e in _lines(_conf)] == ["ok"]


def test_load_keeps_store_when_copy_fails(_conf, caplog):
    fresh = datetime.now(UTC).isoformat()
    content = (
        json.dumps({"key": "ok", "persona": "p1", "ts": fresh}) + "\n{not json\n"
    )
    _conf.thread_persona_path.write_text(content, encoding="utf-8")
    _copy_path(_conf).mkdir()
    with caplog.at_level("WARNING"):
        assert load() == {"ok": "p1"}
    assert _conf.thread_persona_path.read_text(encoding="utf-8") == content
    assert str(_copy_path(_conf)) in caplog.text


@pytest.mark.parametrize("sep", ["\u2028", "\u2029", "\u0085"])
def test_load_keeps_persona_with_line_separator(_conf, sep):
    fresh = datetime.now(UTC).isoformat()
    persona = f"a{sep}b"
    _conf.thread_persona_path.write_text(
        json.dumps({"key": "k", "persona": persona, "ts": fresh}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    assert load() == {"k": persona}
    assert not _copy_path(_conf).exists()
    assert persona in _conf.thread_persona_path.read_text(encoding="utf-8")

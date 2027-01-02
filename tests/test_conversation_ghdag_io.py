from __future__ import annotations

import json
from datetime import UTC, datetime

from mltgnt.conversation import thread_persona_store, thread_queue


def test_queue_atomic_write_json_format(tmp_path):
    path = tmp_path / "sub" / "state.json"
    payload = {"a": 1, "b": "\u65e5\u672c\u8a9e", "c": [1, 2]}
    thread_queue._atomic_write_json(path, payload)
    assert path.read_text(encoding="utf-8") == json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert [p.name for p in path.parent.iterdir()] == ["state.json"]


def _setup_store(monkeypatch, path):
    monkeypatch.setattr(thread_persona_store, "_store_path_override", path)
    monkeypatch.setattr(thread_persona_store, "ttl_days", lambda: 30)


def test_persona_store_round_trip(tmp_path, monkeypatch):
    path = tmp_path / "personas.jsonl"
    _setup_store(monkeypatch, path)
    ts = datetime.now(UTC).isoformat()
    thread_persona_store.compact({"k1": ("alice", ts), "k2": ("bob", ts)})
    assert thread_persona_store.load() == {"k1": "alice", "k2": "bob"}
    assert [p.name for p in tmp_path.iterdir()] == ["personas.jsonl"]


def test_persona_store_load_skips_bad_lines(tmp_path, monkeypatch):
    path = tmp_path / "personas.jsonl"
    _setup_store(monkeypatch, path)
    ts = datetime.now(UTC).isoformat()
    good = json.dumps({"key": "k1", "persona": "alice", "ts": ts})
    path.write_text(f"{good}\n{{broken\n[1, 2]\n", encoding="utf-8")
    assert thread_persona_store.load() == {"k1": "alice"}
    copy = tmp_path / "personas.jsonl.unreadable.jsonl"
    assert copy.read_text(encoding="utf-8") == "{broken\n[1, 2]\n"

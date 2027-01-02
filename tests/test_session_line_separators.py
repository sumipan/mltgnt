"""Session files keep turns that contain characters str.splitlines() splits on."""
from __future__ import annotations

import json
import logging

import pytest

import mltgnt.conversation as conv
from mltgnt.config import ConversationConfig
from mltgnt.conversation import (
    session_compact,
    session_store,
    thread_index,
    thread_persona_store,
    thread_queue,
)
from mltgnt.conversation.session_compact import compact
from mltgnt.conversation.session_store import append_turn, load_turns, session_path

CID = "space:thread-1"
SEPARATORS = ["\u2028", "\u2029", "\u0085"]


@pytest.fixture(autouse=True)
def _storage(tmp_path, monkeypatch):
    for mod in (conv, thread_queue, session_store, thread_index, thread_persona_store, session_compact):
        monkeypatch.setattr(mod, "_active_config", None)
    monkeypatch.setattr(thread_persona_store, "_store_path_override", None)
    monkeypatch.setattr(session_compact, "_llm_factory", None)
    conv.configure(
        ConversationConfig(
            queue_dir=tmp_path / "queue",
            sessions_dir=tmp_path / "sessions",
            ledger_dir=tmp_path / "ledger",
            thread_index_dir=tmp_path / "thread_index",
            thread_persona_path=tmp_path / "thread_persona.jsonl",
            audit_path=tmp_path / "audit" / "audit.jsonl",
        )
    )


@pytest.mark.parametrize("sep", SEPARATORS)
def test_turn_round_trip(sep):
    content = f"before{sep}after"
    append_turn(CID, "user", content)
    turns = load_turns(CID)
    assert [t["content"] for t in turns] == [content]


@pytest.mark.parametrize("sep", SEPARATORS)
def test_compact_handles_turn_with_separator(sep):
    contents = [f"message {i}{sep}tail" for i in range(12)]
    for content in contents:
        append_turn(CID, "user", content)
    result = compact(CID, llm_call=lambda prompt: "summary")
    assert result.after_turns < result.before_turns
    entries = load_turns(CID)
    assert entries[0]["kind"] == "compacted"
    assert [e["content"] for e in entries if e["kind"] == "turn"] == contents[-5:]


def test_broken_line_still_warns_with_line_number(caplog):
    append_turn(CID, "user", "one\u2028two")
    with session_path(CID).open("a", encoding="utf-8") as f:
        f.write("{broken\n")
    append_turn(CID, "user", "three")
    with caplog.at_level(logging.WARNING, logger=session_store._log.name):
        turns = load_turns(CID)
    assert [t["content"] for t in turns] == ["one\u2028two", "three"]
    assert "skipped 1 unreadable line(s)" in caplog.text
    assert "[2]" in caplog.text
    assert json.loads(session_path(CID).read_text(encoding="utf-8").split("\n")[0])

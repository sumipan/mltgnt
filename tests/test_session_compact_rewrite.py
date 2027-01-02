"""Compaction rewrites the stored conversation log without losing data."""

from __future__ import annotations

import json
from types import SimpleNamespace
import logging
import threading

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
from mltgnt.conversation.session_compact import (
    CompactionResult,
    compact,
    configure_llm_factory,
    needs_compaction,
)
from mltgnt.interfaces import id_map
from mltgnt.conversation.session_store import append_turn, load_turns, session_path

CID = "space:thread-1"
SUMMARY = "summary of the early talk"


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
    return tmp_path


def _write_turns(count: int, start: int = 0) -> list[str]:
    """Append turns with mixed roles; return their contents in order."""
    contents = []
    for i in range(start, start + count):
        content = f"message {i}"
        kind = i % 3
        if kind == 0:
            append_turn(CID, "user", content)
        elif kind == 1:
            append_turn(CID, "assistant", content, persona_id="persona-a")
        else:
            append_turn(CID, "bot", content, persona_id="persona-b")
        contents.append(content)
    return contents


def _append_raw(line: str) -> None:
    with session_path(CID).open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _file_bytes() -> bytes:
    return session_path(CID).read_bytes()


def _entries() -> list[dict]:
    return [json.loads(line) for line in _file_bytes().decode("utf-8").splitlines()]


def _audit_file(base):
    return base / "audit" / "audit.jsonl"


def _llm(text: str = SUMMARY):
    prompts: list[str] = []

    def call(prompt: str) -> str:
        prompts.append(prompt)
        return text

    call.prompts = prompts  # type: ignore[attr-defined]
    return call


def test_needs_compaction_false_for_empty_conversation():
    assert needs_compaction(CID, threshold_tokens=0) is False


def test_needs_compaction_compares_size_to_threshold():
    _write_turns(3)
    assert needs_compaction(CID, threshold_tokens=10**9) is False
    assert needs_compaction(CID, threshold_tokens=0) is True


def test_compact_leaves_short_conversation_unchanged():
    _write_turns(5)
    before = _file_bytes()
    result = compact(CID, llm_call=_llm())
    assert _file_bytes() == before
    assert result.before_turns == result.after_turns == 5


def test_compact_replaces_old_turns_with_summary_and_keeps_newest():
    contents = _write_turns(12)
    _append_raw(json.dumps({"kind": "note", "content": "keep me"}))
    result = compact(CID, llm_call=_llm())

    entries = _entries()
    assert entries[0]["kind"] == "compacted"
    assert entries[0]["content"] == SUMMARY
    assert len([e for e in entries if e["kind"] == "compacted"]) == 1
    assert [e["content"] for e in entries if e["kind"] == "turn"] == contents[-5:]
    assert {"kind": "note", "content": "keep me"} in entries
    assert result.after_turns < result.before_turns


def test_second_compaction_folds_in_previous_summary():
    _write_turns(12)
    compact(CID, llm_call=_llm("first summary"))
    first = _entries()[0]["covered_turns"]
    kept_before = [e for e in _entries() if e["kind"] == "turn"]
    _write_turns(10, start=12)

    llm = _llm("second summary")
    compact(CID, llm_call=llm)

    assert "first summary" in llm.prompts[0]
    entries = _entries()
    compacted = [e for e in entries if e["kind"] == "compacted"]
    assert len(compacted) == 1
    assert compacted[0]["content"] == "second summary"
    turns_after = [e for e in entries if e["kind"] == "turn"]
    total_turns = len(kept_before) + 10
    assert compacted[0]["covered_turns"] == first + (total_turns - len(turns_after))


def test_dry_run_changes_neither_log_nor_audit(_storage):
    _write_turns(12)
    before = _file_bytes()
    result = compact(CID, dry_run=True, llm_call=_llm())
    assert _file_bytes() == before
    assert not _audit_file(_storage).exists()
    assert result.after_turns < result.before_turns


def test_llm_failure_propagates_and_leaves_log_unchanged():
    _write_turns(12)
    before = _file_bytes()

    def boom(prompt: str) -> str:
        raise ValueError("engine down")

    with pytest.raises(ValueError, match="engine down"):
        compact(CID, llm_call=boom)
    assert _file_bytes() == before


@pytest.mark.parametrize("text", ["", "   \n"])
def test_blank_summary_does_not_lose_old_turns(text):
    contents = _write_turns(12)
    compact(CID, llm_call=_llm(text))
    raw = _file_bytes().decode("utf-8")
    assert all(c in raw for c in contents[:-5])


def test_turn_appended_during_llm_call_stays_last():
    _write_turns(12)

    def call(prompt: str) -> str:
        append_turn(CID, "user", "late arrival")
        return SUMMARY

    compact(CID, llm_call=call)
    entries = _entries()
    assert entries[-1]["content"] == "late arrival"
    assert entries[0]["kind"] == "compacted"


def test_unreadable_line_before_call_prevents_rewrite():
    _write_turns(12)
    _append_raw("{bad")
    before = _file_bytes()
    compact(CID, llm_call=_llm())
    assert _file_bytes() == before


def test_unreadable_line_appended_during_call_prevents_rewrite():
    _write_turns(12)
    before = _file_bytes()

    def call(prompt: str) -> str:
        _append_raw("{bad")
        return SUMMARY

    compact(CID, llm_call=call)
    assert _file_bytes() == before + b"{bad\n"


def test_successful_compaction_appends_one_audit_record(_storage):
    _write_turns(12)
    result = compact(CID, llm_call=_llm())
    lines = _audit_file(_storage).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["conversation_id"] == CID
    assert record["original_turns"] == result.before_turns
    assert record["remaining_turns"] == result.after_turns


def test_default_audit_path_is_the_records_file_next_to_sessions(_storage):
    conv.configure(
        ConversationConfig(
            queue_dir=_storage / "queue",
            sessions_dir=_storage / "sessions",
            ledger_dir=_storage / "ledger",
            thread_index_dir=_storage / "thread_index",
            thread_persona_path=_storage / "thread_persona.jsonl",
            audit_path=None,
        )
    )
    _write_turns(12)
    compact(CID, llm_call=_llm())
    records = _storage / "mltgnt-records.jsonl"
    lines = records.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["conversation_id"] == CID
    assert not (_storage / "audit.jsonl").exists()


def test_compact_uses_configured_llm_factory():
    _write_turns(12)
    llm = _llm("from factory")
    configure_llm_factory(lambda: llm)
    compact(CID)
    assert _entries()[0]["content"] == "from factory"
    assert len(llm.prompts) == 1


def test_compact_without_factory_raises_runtime_error():
    _write_turns(12)
    before = _file_bytes()
    with pytest.raises(RuntimeError):
        compact(CID)
    assert _file_bytes() == before
    assert len(load_turns(CID)) == 12


@pytest.mark.parametrize("text", ["", "   \n"])
def test_blank_summary_from_factory_leaves_log_unchanged_and_audits_skip(_storage, text):
    _write_turns(12)
    before = _file_bytes()
    configure_llm_factory(lambda: _llm(text))
    result = compact(CID)
    assert _file_bytes() == before
    assert result == CompactionResult(
        before_turns=12,
        after_turns=12,
        before_chars=result.before_chars,
        after_chars=result.after_chars,
        summary_chars=0,
        personas=[],
    )
    lines = _audit_file(_storage).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["source"] == "session_compact"
    assert record["event_type"] == "session_compaction_skipped"
    assert record["conversation_id"] == CID
    assert record["reason"] == "empty_summary"


def test_blank_summary_dry_run_writes_nothing(_storage):
    _write_turns(12)
    before = _file_bytes()
    result = compact(CID, dry_run=True, llm_call=_llm(""))
    assert _file_bytes() == before
    assert not _audit_file(_storage).exists()
    assert result.after_turns == result.before_turns
    assert result.summary_chars == 0


def _fake_call_llm(monkeypatch, *, ok=True, body=SUMMARY, stderr=""):
    import mltgnt.bridges.llm_adapter as adapter

    calls: list[tuple[tuple, dict]] = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(ok=ok, body=body, stderr=stderr)

    monkeypatch.setattr(adapter, "call_llm", fake)
    return calls


def test_compact_route_calls_bridge_and_stores_body(monkeypatch):
    from mltgnt.conversation.session_store import KIND_COMPACTED

    calls = _fake_call_llm(monkeypatch)
    _write_turns(12)
    route = [("eng", "m1"), ("eng2", None)]
    compact(CID, route=route)
    assert len(calls) == 1
    assert calls[0][1]["route"] == route
    assert calls[0][1]["timeout"] == 600
    first = _entries()[0]
    assert first["kind"] == KIND_COMPACTED
    assert first["content"] == SUMMARY


def test_compact_route_takes_precedence_over_factory(monkeypatch):
    _fake_call_llm(monkeypatch)
    used = []
    configure_llm_factory(lambda: used.append(1) or _llm())
    _write_turns(12)
    compact(CID, route=[("eng", None)])
    assert used == []


def test_compact_route_failure_raises_dependency_error(monkeypatch, _storage):
    from mltgnt.exceptions import DependencyError

    _fake_call_llm(monkeypatch, ok=False, stderr="boom")
    _write_turns(12)
    before = _file_bytes()
    audit = _audit_file(_storage)
    audit_before = audit.read_bytes() if audit.exists() else None
    with pytest.raises(DependencyError) as ei:
        compact(CID, route=[("eng", None)])
    assert ei.value.code == "DEPENDENCY_FAILED"
    assert ei.value.hint
    assert _file_bytes() == before
    assert (audit.read_bytes() if audit.exists() else None) == audit_before


def test_compact_route_with_llm_call_is_config_error(monkeypatch):
    from mltgnt.exceptions import ConfigError

    calls = _fake_call_llm(monkeypatch)
    _write_turns(12)
    before = _file_bytes()
    llm = _llm()
    with pytest.raises(ConfigError):
        compact(CID, route=[("eng", None)], llm_call=llm)
    assert _file_bytes() == before
    assert calls == []
    assert llm.prompts == []


def test_compact_empty_route_is_config_error(monkeypatch):
    from mltgnt.exceptions import ConfigError

    _fake_call_llm(monkeypatch)
    _write_turns(12)
    with pytest.raises(ConfigError):
        compact(CID, route=[])


def test_compact_route_blank_body_is_skipped(monkeypatch, _storage):
    _fake_call_llm(monkeypatch, body="  ")
    _write_turns(12)
    before = _file_bytes()
    compact(CID, route=[("eng", None)])
    assert _file_bytes() == before
    records = [
        json.loads(line)
        for line in _audit_file(_storage).read_text(encoding="utf-8").splitlines()
    ]
    assert any(r["event_type"] == "session_compaction_skipped" for r in records)


def test_turn_appended_during_locked_rewrite_is_kept(monkeypatch):
    _write_turns(12)
    reached = threading.Event()
    threads: list[threading.Thread] = []
    real_lock = session_store.file_lock
    real_append = session_store.append_jsonl
    real_write = session_compact.atomic_write_text

    def lock(path, *args, **kwargs):
        reached.set()
        return real_lock(path, *args, **kwargs)

    def append(path, entry, *args, **kwargs):
        result = real_append(path, entry, *args, **kwargs)
        reached.set()
        return result

    def write(*args, **kwargs):
        thread = threading.Thread(target=append_turn, args=(CID, "user", "racing turn"))
        threads.append(thread)
        monkeypatch.setattr(session_store, "file_lock", lock, raising=False)
        monkeypatch.setattr(session_store, "append_jsonl", append)
        thread.start()
        assert reached.wait(timeout=10)
        return real_write(*args, **kwargs)

    monkeypatch.setattr(session_compact, "atomic_write_text", write)
    compact(CID, llm_call=_llm())
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert _entries()[-1]["content"] == "racing turn"


def test_overlapping_compaction_gives_up_and_keeps_turns(_storage, caplog):
    _write_turns(12)
    recorded: list[bytes] = []

    def inner_call(prompt: str) -> str:
        return "inner summary"

    def outer_call(prompt: str) -> str:
        compact(CID, llm_call=inner_call)
        append_turn(CID, "user", "after inner")
        recorded.append(_file_bytes())
        return SUMMARY

    with caplog.at_level(logging.INFO, logger="mltgnt.conversation.session_compact"):
        result = compact(CID, llm_call=outer_call)

    assert _file_bytes() == recorded[0]
    entries = _entries()
    assert entries[0]["content"] == "inner summary"
    assert entries[-1]["content"] == "after inner"
    assert len([e for e in entries if e["kind"] == "turn"]) == 6
    assert result.after_turns == result.before_turns
    assert result.summary_chars == 0
    records = [
        json.loads(line)
        for line in _audit_file(_storage).read_text(encoding="utf-8").splitlines()
    ]
    assert [r["event_type"] for r in records] == [
        "session_compaction",
        "session_compaction_skipped",
    ]
    assert records[1]["reason"] == "log_changed"
    infos = [
        r
        for r in caplog.records
        if r.name == "mltgnt.conversation.session_compact" and r.levelno == logging.INFO
    ]
    assert len(infos) == 1
    assert CID in infos[0].getMessage()


def test_append_turn_uses_sidecar_lock_file(_storage):
    append_turn(CID, "user", "hello")
    lock = _storage / "sessions" / f".{id_map.storage_key(CID)}.lock"
    assert lock.exists()

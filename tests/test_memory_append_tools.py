"""Behaviour tests for episodic memory append/read helpers and the memory tools."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory.api import (
    append_memory_entry,
    memory_file_path,
    persona_memory_lock,
    read_memory_entries,
    read_memory_preferences,
    read_memory_tail_text,
)
from mltgnt.memory.semantic import SemanticStore
from mltgnt.memory.tools import (
    MemoryToolExecutor,
    MigrationGuardedMemoryToolExecutor,
    build_memory_gate,
)

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
STEM = "alice"


@pytest.fixture
def config(tmp_path: Path) -> MemoryConfig:
    (tmp_path / "memory" / STEM).mkdir(parents=True)
    return MemoryConfig(
        chat_dir=tmp_path,
        chat_memory_dir=tmp_path / "memory",
        commit_debounce_sec=None,
        lock_timeout_sec=0.1,
    )


@pytest.fixture
def store(tmp_path: Path) -> SemanticStore:
    return SemanticStore(tmp_path / "memory" / STEM / "semantic.jsonl", persona_stem=STEM)


def _append(config, content, *, tag="slack", key=None, **kw) -> bool:
    return append_memory_entry(
        config, STEM, "user", content, at=NOW, source_tag=tag, dedupe_key=key, **kw
    )


def _lines(config) -> list[str]:
    path = memory_file_path(config, STEM)
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def _executor(store, config, *, gate=None, cls=MemoryToolExecutor, **kw) -> MemoryToolExecutor:
    return cls(
        store,
        episodes_path=memory_file_path(config, STEM),
        gate=gate or build_memory_gate(max_per_turn=5, max_chars=100),
        source="test",
        now=lambda: NOW,
        **kw,
    )


def _call(ex, name, args) -> dict:
    return json.loads(ex(name, args))


def _remember(ex, content="likes green tea", kind="fact", subject="user") -> dict:
    return _call(ex, "remember", {"content": content, "kind": kind, "subject": subject})


# 1. append and dedupe


def test_append_writes_entry_and_dedupes_by_key(config):
    assert _append(config, "hello", key="k1") is True
    entries = read_memory_entries(config, STEM)
    assert [(e.content, e.role, e.key) for e in entries] == [("hello", "user", "k1")]
    assert len(_lines(config)) == 1

    assert _append(config, "hello again", key="k1") is True
    assert len(_lines(config)) == 1

    assert _append(config, "another", key="k2") is True
    assert len(_lines(config)) == 2


# 2. lock held elsewhere


def test_append_returns_false_while_lock_is_held(config):
    with persona_memory_lock(config, STEM) as ok:
        assert ok
        assert _append(config, "blocked") is False
        assert _lines(config) == []
    assert _append(config, "free") is True
    assert len(_lines(config)) == 1


def test_append_under_lock_writes_while_lock_is_held(config):
    with persona_memory_lock(config, STEM) as ok:
        assert ok
        assert _append(config, "mine", under_lock=True) is True
    assert [e.content for e in read_memory_entries(config, STEM)] == ["mine"]


# 3. read helpers


def test_tail_text_returns_only_last_entries(config):
    for word in ("alpha", "bravo", "charlie", "delta"):
        assert _append(config, f"{word} content")
    text = read_memory_tail_text(config, STEM, max_bytes=100_000, max_entries=2)
    assert "charlie content" in text and "delta content" in text
    assert "alpha content" not in text and "bravo content" not in text


def test_tail_text_empty_cases(config):
    assert read_memory_tail_text(config, STEM, max_bytes=100, max_entries=2) == ""
    assert _append(config, "something")
    assert read_memory_tail_text(config, STEM, max_bytes=0, max_entries=2) == ""


def test_tail_text_truncates_to_max_bytes(config):
    assert _append(config, "x" * 400)
    text = read_memory_tail_text(config, STEM, max_bytes=50, max_entries=2)
    assert 0 < len(text.encode("utf-8")) <= 50 + 4


def test_preferences_only_include_preference_entries(config):
    assert read_memory_preferences(config, STEM) == ""
    assert _append(config, "chat about weather", tag="slack")
    assert read_memory_preferences(config, STEM) == ""
    assert _append(config, "prefers short answers", tag="preferences")
    prefs = read_memory_preferences(config, STEM)
    assert "prefers short answers" in prefs
    assert "chat about weather" not in prefs


def test_preferences_are_truncated_to_max_bytes(config):
    assert _append(config, "p" * 300, tag="preferences")
    prefs = read_memory_preferences(config, STEM, max_bytes=40)
    assert 0 < len(prefs.encode("utf-8")) <= 40


# 4. tool round trip


def test_remember_then_recall_then_forget(store, config):
    ex = _executor(store, config)
    reply = _remember(ex)
    assert reply["ok"] is True
    entry_id = reply["id"]
    assert [e.id for e in store.active()] == [entry_id]

    assert entry_id in ex("recall", {"query": "tea"})
    assert entry_id not in ex("recall", {"query": "zzzunmatched"})

    assert _call(ex, "forget", {"id": entry_id}) == {"ok": True, "id": entry_id}
    assert store.active() == []
    assert entry_id not in ex("recall", {"query": "tea"})


def test_recall_filters_by_kind_and_subject(store, config):
    ex = _executor(store, config)
    fact_id = _remember(ex, "tea fact", "fact", "user")["id"]
    pref_id = _remember(ex, "tea preference", "preference", "self")["id"]

    both = ex("recall", {"query": "tea"})
    assert fact_id in both and pref_id in both

    by_kind = ex("recall", {"query": "tea", "kind": "preference"})
    assert pref_id in by_kind and fact_id not in by_kind

    by_subject = ex("recall", {"query": "tea", "subject": "user"})
    assert fact_id in by_subject and pref_id not in by_subject


def test_recall_includes_episodes_only_without_filters(store, config):
    assert _append(config, "episode about kayaking")
    ex = _executor(store, config)
    assert "kayaking" in ex("recall", {"query": "kayaking"})
    assert ex("recall", {"query": "kayaking", "kind": "fact"}) == "No matching memories."


def test_recall_invalid_limit_falls_back_and_limit_caps_hits(store, config):
    ex = _executor(store, config, gate=build_memory_gate(max_per_turn=10, max_chars=100))
    ids = [_remember(ex, f"tea number {i}")["id"] for i in range(3)]
    out = ex("recall", {"query": "tea", "limit": "many"})
    assert all(i in out for i in ids)
    assert len(ex("recall", {"query": "tea", "limit": 1}).splitlines()) == 1


def test_forget_by_text_ambiguous_and_not_found(store, config):
    ex = _executor(store, config)
    first = _remember(ex, "likes green tea")["id"]
    second = _remember(ex, "likes black tea")["id"]

    reply = _call(ex, "forget", {"text": "tea"})
    assert reply["ok"] is False and reply["reason"] == "ambiguous"
    assert set(reply["candidates"]) == {first, second}
    assert len(store.active()) == 2

    assert _call(ex, "forget", {"text": "green"}) == {"ok": True, "id": first}
    assert [e.id for e in store.active()] == [second]

    assert _call(ex, "forget", {"text": "nothing like this"})["reason"] == "not_found"
    assert _call(ex, "forget", {"id": "m_unknown"})["reason"] == "not_found"


# 5. error replies, not exceptions


def test_unknown_tool_is_an_error_reply(store, config):
    assert _call(_executor(store, config), "bogus", {}) == {"ok": False, "reason": "unknown_tool"}


@pytest.mark.parametrize("bad_args", [None, ["x"], "text"])
def test_non_dict_args_do_not_raise(store, config, bad_args):
    ex = _executor(store, config)
    assert _call(ex, "remember", bad_args)["ok"] is False
    assert _call(ex, "forget", bad_args)["reason"] == "invalid_args"
    assert isinstance(ex("recall", bad_args), str)
    assert store.active() == []


def test_remember_invalid_kind_and_subject_are_rejected(store, config):
    ex = _executor(store, config)
    bad_kind = _remember(ex, kind="nonsense")
    assert bad_kind["ok"] is False and bad_kind["reason"]
    bad_subject = _remember(ex, subject="")
    assert bad_subject["ok"] is False and bad_subject["reason"]
    assert store.active() == []


def test_forget_without_id_or_text_is_invalid_args(store, config):
    assert _call(_executor(store, config), "forget", {}) == {"ok": False, "reason": "invalid_args"}


def test_raising_subject_resolver_gives_error_reply(store, config):
    def boom(_subject: str) -> str:
        raise RuntimeError("resolver down")

    ex = _executor(store, config, subject_resolver=boom)
    reply = _remember(ex)
    assert reply["ok"] is False and reply["reason"] == "error"
    assert "resolver down" in reply["detail"]
    assert store.active() == []


def test_subject_resolver_result_is_stored(store, config):
    ex = _executor(store, config, subject_resolver=lambda s: "user" if s == "me" else s)
    assert _remember(ex, subject="me")["ok"] is True
    assert [e.subject for e in store.active()] == ["user"]


# 6. gate refusals write nothing


def test_too_long_content_is_refused(store, config):
    gate = build_memory_gate(max_per_turn=5, max_chars=20)
    ex = _executor(store, config, gate=gate)
    reply = _remember(ex, "x" * (gate.max_chars + 1))
    assert reply == {"ok": False, "reason": "too_long"}
    assert store.active() == []


def test_per_turn_limit_until_reset(store, config):
    gate = build_memory_gate(max_per_turn=2, max_chars=100)
    ex = _executor(store, config, gate=gate)
    for i in range(gate.max_per_turn):
        assert _remember(ex, f"distinct memory {i}")["ok"] is True
    before = [e.id for e in store.active()]
    assert _remember(ex, "one too many") == {"ok": False, "reason": "per_turn_limit"}
    assert [e.id for e in store.active()] == before
    ex.reset_turn()
    assert _remember(ex, "after reset")["ok"] is True


def test_secret_content_is_refused(store, config):
    gate = build_memory_gate(max_per_turn=5, max_chars=100, secret_patterns=[r"sk-[a-z0-9]+"])
    ex = _executor(store, config, gate=gate)
    assert _remember(ex, "my key is sk-abc123") == {"ok": False, "reason": "secret"}
    assert store.active() == []


def test_subject_outside_allowed_prefixes_is_refused(store, config):
    gate = build_memory_gate(max_per_turn=5, max_chars=100, allowed_subject_prefixes=("user",))
    ex = _executor(store, config, gate=gate)
    assert _remember(ex, subject="self") == {"ok": False, "reason": "subject_not_allowed"}
    assert store.active() == []
    assert _remember(ex, subject="user")["ok"] is True


def test_duplicate_memory_is_refused(store, config):
    ex = _executor(store, config)
    assert _remember(ex)["ok"] is True
    assert _remember(ex) == {"ok": False, "reason": "duplicate"}
    assert len(store.active()) == 1


def test_migration_guard_refuses_remember_for_unmigrated_layout(tmp_path, store, config):
    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text("{}\n", encoding="utf-8")
    ex = _executor(
        store,
        config,
        cls=MigrationGuardedMemoryToolExecutor,
        legacy_flat_path=legacy,
        persona_dir=tmp_path / "missing-persona-dir",
    )
    assert _remember(ex) == {"ok": False, "reason": "not_migrated"}
    assert store.active() == []
    assert _call(ex, "forget", {"id": "m_x"})["reason"] == "not_found"


def test_migration_guard_allows_remember_once_persona_dir_exists(tmp_path, store, config):
    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text("{}\n", encoding="utf-8")
    ex = _executor(
        store,
        config,
        cls=MigrationGuardedMemoryToolExecutor,
        legacy_flat_path=legacy,
        persona_dir=tmp_path / "memory" / STEM,
    )
    assert _remember(ex)["ok"] is True

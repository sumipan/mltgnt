"""Tests for mltgnt.memory.episodes (Issue #6238, #9386)."""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory import MemoryRef, append_turn_episodes, entry_to_json, parse_jsonl, persona_memory_lock
from mltgnt.memory.context import recent_episodes_text
from mltgnt.memory.turn_records import direct_dedupe_base


def _config(tmp_path: Path) -> MemoryConfig:
    return MemoryConfig(chat_dir=tmp_path, chat_memory_dir=tmp_path / "memory", commit_debounce_sec=3600)




def test_append_turn_episodes_at_is_readable_by_recent_episodes_text(tmp_path: Path) -> None:
    """Issue #9382 AC-3."""
    config = _config(tmp_path)
    (tmp_path / "memory" / "p").mkdir(parents=True)
    at = datetime(2026, 12, 10, 14, 30, tzinfo=UTC)
    append_turn_episodes(
        config,
        "p",
        user_text="typed turn user",
        assistant_text="typed turn assistant",
        space_id="C",
        thread_key="T",
        message_id="M-at",
        at=at,
    )
    path = tmp_path / "memory" / "p" / "episodes.jsonl"
    since = at - timedelta(hours=1)
    out = recent_episodes_text(path, since=since, max_entries=10)
    assert "typed turn user" in out
    assert "typed turn assistant" in out


def test_append_turn_episodes_writes_peer_on_both_lines(tmp_path: Path) -> None:
    """Issue #7323: peer is stored on user and assistant lines."""
    config = _config(tmp_path)
    (tmp_path / "memory" / "p").mkdir(parents=True)
    append_turn_episodes(
        config,
        "p",
        user_text="hi",
        assistant_text="hello",
        space_id="C",
        thread_key="T",
        message_id="M-peer",
        timestamp="2026-11-19T10:00:00+09:00",
        peer="alice",
    )
    path = tmp_path / "memory" / "p" / "episodes.jsonl"
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        assert json.loads(line)["peer"] == "alice"
    entries = parse_jsonl(path)
    assert all(e.peer == "alice" for e in entries)


def test_entries_without_peer_round_trip_unchanged(tmp_path: Path) -> None:
    """Issue #7323: lines without peer omit the field and round-trip."""
    config = _config(tmp_path)
    (tmp_path / "memory" / "p").mkdir(parents=True)
    append_turn_episodes(
        config,
        "p",
        user_text="u",
        assistant_text="a",
        space_id="C",
        thread_key="T",
        message_id="M-nopeer",
        timestamp="2026-11-19T10:00:00+09:00",
    )
    path = tmp_path / "memory" / "p" / "episodes.jsonl"
    original = path.read_text(encoding="utf-8").strip().splitlines()
    assert all("peer" not in json.loads(line) for line in original)
    entries = parse_jsonl(path)
    assert all(e.peer is None for e in entries)
    round_tripped = [entry_to_json(e) for e in entries]
    assert round_tripped == original


def test_append_turn_episodes_strips_source_marker_from_assistant_content(tmp_path: Path) -> None:
    """Issue #8825 AC-5: assistant content is stripped; user line and metadata stay as given."""
    config = _config(tmp_path)
    (tmp_path / "memory" / "p").mkdir(parents=True)
    trace = [{"tool": "search", "args": {"q": "x"}, "result": "ok"}]
    append_turn_episodes(
        config,
        "p",
        user_text="run",
        assistant_text="[[source]]\nbody",
        space_id="C",
        thread_key="T",
        message_id="M-marker",
        timestamp="2026-09-27T10:00:00+09:00",
        source_tag="slack",
        tool_trace=trace,
        peer="alice",
    )
    entries = parse_jsonl(tmp_path / "memory" / "p" / "episodes.jsonl")
    user = next(e for e in entries if e.role == "user")
    assistant = next(e for e in entries if e.role == "assistant")
    assert user.content == "run"
    assert user.peer == "alice"
    assert user.source == "slack"
    assert assistant.content == "body"
    assert assistant.source == "slack"
    assert assistant.peer == "alice"
    assert assistant.tool_trace == "[tool: search(q='x')]\n[result: ok]"


def test_append_turn_episodes_stores_tool_trace_separately(tmp_path: Path) -> None:
    """Issue #8824 AC-4: tool trace is stored on tool_trace, not prefixed in content."""
    config = _config(tmp_path)
    (tmp_path / "memory" / "p").mkdir(parents=True)
    append_turn_episodes(
        config,
        "p",
        user_text="run",
        assistant_text="done",
        space_id="C",
        thread_key="T",
        message_id="M2",
        timestamp="2026-09-27T10:00:00+09:00",
        tool_trace=[{"tool": "search", "args": {"q": "x"}, "result": "ok"}],
    )
    assistant = [e for e in parse_jsonl(tmp_path / "memory" / "p" / "episodes.jsonl") if e.role == "assistant"][0]
    assert assistant.content == "done"
    assert assistant.tool_trace == "[tool: search(q='x')]\n[result: ok]"


def test_append_turn_episodes_returns_false_on_lock_timeout(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Issue #10207 AC5."""
    config = MemoryConfig(chat_dir=tmp_path, chat_memory_dir=tmp_path / "memory", lock_timeout_sec=0.01)
    (tmp_path / "memory" / "p").mkdir(parents=True)
    with persona_memory_lock(config, "p"):
        with caplog.at_level(logging.ERROR, logger="mltgnt.memory.episodes"):
            ok = append_turn_episodes(
                config,
                "p",
                user_text="a",
                assistant_text="b",
                space_id="C",
                thread_key="T",
                message_id="M3",
                timestamp="2026-09-27T10:00:00+09:00",
                lock_timeout_sec=0.05,
            )
        assert not ok
    assert not (tmp_path / "memory" / "p" / "episodes.jsonl").exists()
    assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 1


def test_append_turn_episodes_retry_completes_partial_pair(tmp_path: Path) -> None:
    config = _config(tmp_path)
    (tmp_path / "memory" / "p").mkdir(parents=True)
    calls = {"n": 0}

    from mltgnt.memory.api import append_memory_entry as real_append

    def flaky(config, persona_stem, role, *args, **kwargs):
        calls["n"] += 1
        if role == "assistant" and calls["n"] == 2:
            return False
        return real_append(config, persona_stem, role, *args, **kwargs)

    with patch("mltgnt.memory.episodes.append_memory_entry", side_effect=flaky):
        assert not append_turn_episodes(
            config,
            "p",
            user_text="u",
            assistant_text="a",
            space_id="C",
            thread_key="T",
            message_id="M4",
            timestamp="2026-09-27T10:00:00+09:00",
        )
    assert append_turn_episodes(
        config,
        "p",
        user_text="u",
        assistant_text="a",
        space_id="C",
        thread_key="T",
        message_id="M4",
        timestamp="2026-09-27T10:00:00+09:00",
    )
    entries = parse_jsonl(tmp_path / "memory" / "p" / "episodes.jsonl")
    base = direct_dedupe_base("C", "T", "M4")
    assert len(entries) == 2
    assert {e.key for e in entries} == {f"{base}:user", f"{base}:assistant"}


def test_append_turn_episodes_writes_ref_on_both_lines(tmp_path: Path) -> None:
    """Issue #9386: both lines carry ref with space, thread and message ids."""
    config = _config(tmp_path)
    (tmp_path / "memory" / "p").mkdir(parents=True)
    append_turn_episodes(
        config,
        "p",
        user_text="u",
        assistant_text="a",
        space_id="C:1",
        thread_key="T:1",
        message_id="M:ref",
        at=datetime(2026, 12, 10, 14, 30, tzinfo=UTC),
    )
    path = tmp_path / "memory" / "p" / "episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["role"] for r in rows] == ["user", "assistant"]
    for row in rows:
        assert row["ref"] == {"space": "C:1", "thread": "T:1", "message": "M:ref"}
    expected = MemoryRef(space="C:1", thread="T:1", message="M:ref")
    assert all(e.ref == expected for e in parse_jsonl(path))

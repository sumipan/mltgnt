"""
tests/test_memory.py — mltgnt.memory Unit Test

Design: Issue #118 §7 AC-1, Issue #823 (JSONL Contact Us)
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory import (
    append_memory_entry,
    memory_file_path,
    persona_memory_lock,
    read_memory_tail_text,
)
from mltgnt.memory._format import (
    MemoryEntry,
    MemoryRef,
    assemble_entries_text,
    parse_jsonl,
    parse_timestamp,
    serialize_entry,
    write_store_version_marker,
    MemoryFormatError,
)
from mltgnt.memory.api import read_memory_preferences
from mltgnt.memory.archive import archive_episodes
from mltgnt.memory.context import recent_episodes_text, thread_tail_text
from mltgnt.memory.reflect_job import collect_new_episodes
from mltgnt.memory.search import read_memory_by_relevance

_TZ = ZoneInfo("Asia/Tokyo")


def make_config(tmp_path: Path) -> MemoryConfig:
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    write_store_version_marker(mem_dir)
    return MemoryConfig(
        chat_dir=tmp_path,
        chat_memory_dir=mem_dir,
    )


def _write_jsonl(path: Path, entries: list[MemoryEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(serialize_entry(e) + "\n")


def _entry(ts: str, role: str, content: str, source: str, **kwargs: object) -> MemoryEntry:
    return MemoryEntry(
        ts=parse_timestamp(ts),
        role=role,
        content=content,
        source=source,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# JSONL Round Trip
# ---------------------------------------------------------------------------

def test_parse_jsonl_rejects_invalid_lines(tmp_path: Path) -> None:
    """Invalid JSONL raises MemoryFormatError (version 2)."""
    path = tmp_path / "test.jsonl"
    path.write_text(
        '{"ts":"2030-01-01T00:00:00+09:00","role":"user","content":"ok","source":"file"}\n'
        'INVALID JSON LINE\n'
        '{"ts":"2030-01-02T00:00:00+09:00","role":"user","content":"also ok","source":"file"}\n',
        encoding="utf-8",
    )
    with pytest.raises(MemoryFormatError):
        parse_jsonl(path)


# ---------------------------------------------------------------------------
# append_memory_entry — JSONL Type
# ---------------------------------------------------------------------------

def test_append_memory_entry_format(tmp_path: Path) -> None:
    """Added entry is valid JSON 1Write as a line."""
    config = make_config(tmp_path)
    append_memory_entry(
        config, "test_persona", "user", "hello", "2026-04-17T10:00:00+09:00",
        source_tag="file",
    )
    mp = memory_file_path(config, "test_persona")
    text = mp.read_text(encoding="utf-8")
    data = json.loads(text.strip())
    assert data["ts"] == "2026-04-17T10:00:00+09:00"
    assert data["role"] == "user"
    assert data["content"] == "hello"


# ---------------------------------------------------------------------------
# Size Guard: Addition to corrupted files
# ---------------------------------------------------------------------------

def test_append_rejects_corrupted_file(tmp_path: Path) -> None:
    """Existing JSONL If the file is less than the threshold, specify the following False """
    config = make_config(tmp_path)
    mp = memory_file_path(config, "broken")
    mp.write_text("\n", encoding="utf-8")
    result = append_memory_entry(
        config, "broken", "user", "new data", "2026-04-18T10:00:00+09:00",
        source_tag="slack",
    )
    assert result is False
    assert mp.read_text(encoding="utf-8") == "\n"


def test_append_allows_new_file(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    result = append_memory_entry(
        config, "fresh", "user", "first entry", "2026-04-18T10:00:00+09:00",
        source_tag="file",
    )
    assert result is True
    mp = memory_file_path(config, "fresh")
    assert mp.exists()
    entries = parse_jsonl(mp)
    assert entries[0].content == "first entry"


def test_append_allows_healthy_file(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    mp = memory_file_path(config, "healthy")
    healthy_lines = [
        json.dumps(
            {
                "ts": "2026-04-17T10:00:00+09:00",
                "role": "user",
                "content": f"line {i}",
                "source": "file",
            },
            ensure_ascii=False,
        )
        for i in range(20)
    ]
    mp.write_text("\n".join(healthy_lines) + "\n", encoding="utf-8")
    result = append_memory_entry(
        config, "healthy", "user", "appended", "2026-04-18T10:00:00+09:00",
        source_tag="slack",
    )
    assert result is True
    entries = parse_jsonl(mp)
    assert any(e.content == "appended" for e in entries)


# ---------------------------------------------------------------------------
# read_memory_tail_text — JSONL
# ---------------------------------------------------------------------------

def test_read_memory_tail_text_returns_entries(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    for i in range(10):
        append_memory_entry(
            config, "test_persona", "user", f"entry {i}",
            f"2026-04-17T1{i:01d}:00:00+09:00",
            source_tag="file",
        )
    result = read_memory_tail_text(config, "test_persona", max_bytes=4096, max_entries=5)
    assert result
    assert "entry 5" in result or "entry 6" in result or "entry 7" in result


def test_read_memory_tail_text_nonexistent(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    result = read_memory_tail_text(config, "nonexistent", max_bytes=1024, max_entries=5)
    assert result == ""


def test_read_memory_tail_text_max_bytes_zero(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    append_memory_entry(
        config, "test_persona", "user", "hello", "2026-04-17T10:00:00+09:00",
        source_tag="file",
    )
    result = read_memory_tail_text(config, "test_persona", max_bytes=0, max_entries=5)
    assert result == ""


# ---------------------------------------------------------------------------
# read_memory_preferences
# ---------------------------------------------------------------------------

def test_read_memory_preferences_extracts_section(tmp_path: Path) -> None:
    """source="preferences" entries under the preferences heading."""
    config = make_config(tmp_path)
    mp = memory_file_path(config, "test_persona")
    _write_jsonl(mp, [
        _entry("1970-01-01T00:00:00+00:00", "system", "This is the text of your choice.", "preferences"),
        _entry("2026-04-17T10:00:00+09:00", "user", "Entry.", "file"),
    ])
    result = read_memory_preferences(config, "test_persona")
    assert config.preferences_section_name in result
    assert "This is the text of your choice." in result


def test_read_memory_preferences_nonexistent(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    result = read_memory_preferences(config, "nonexistent")
    assert result == ""


def test_read_memory_preferences_no_section(tmp_path: Path) -> None:
    """preferences Files without entries can be returned with an empty string."""
    config = make_config(tmp_path)
    mp = memory_file_path(config, "test_persona")
    _write_jsonl(mp, [
        _entry("2026-04-17T10:00:00+09:00", "user", "", "file"),
    ])
    result = read_memory_preferences(config, "test_persona")
    assert result == ""


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def test_dedupe_key_prevents_second_write(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    r1 = append_memory_entry(
        config, "test_persona", "user", "hi", "2026-04-17T10:00:00+09:00",
        source_tag="file", dedupe_key="key1",
    )
    r2 = append_memory_entry(
        config, "test_persona", "user", "hi", "2026-04-17T10:00:00+09:00",
        source_tag="file", dedupe_key="key1",
    )
    assert r1 is True
    assert r2 is True
    entries = parse_jsonl(memory_file_path(config, "test_persona"))
    assert len(entries) == 1


def test_no_dedupe_key_allows_duplicate(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    for _ in range(2):
        append_memory_entry(
            config, "test_persona", "user", "hi", "2026-04-17T10:00:00+09:00",
            source_tag="file", dedupe_key=None,
        )
    entries = parse_jsonl(memory_file_path(config, "test_persona"))
    assert len(entries) == 2


# ---------------------------------------------------------------------------
# Lock
# ---------------------------------------------------------------------------

def test_persona_memory_lock_blocks_second_acquire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path)
    ready = threading.Event()
    release = threading.Event()

    def hold():
        with persona_memory_lock(config, "lock_test", timeout_sec=5.0) as ok:
            assert ok
            ready.set()
            release.wait()

    t = threading.Thread(target=hold, daemon=True)
    t.start()
    assert ready.wait()

    import mltgnt.memory.api as memory_api

    clock = [0.0]
    monkeypatch.setattr(memory_api.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(memory_api.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    with persona_memory_lock(config, "lock_test", timeout_sec=0.05) as ok2:
        assert not ok2
    release.set()
    t.join()


def test_persona_memory_lock_removes_stale_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """empty older than threshold lock The file is automatically deleted and locked successfully."""
    config = make_config(tmp_path)
    config.chat_dir.mkdir(parents=True, exist_ok=True)
    lock_path = config.chat_dir / ".lock-memory-stale_test"
    lock_path.touch()
    import os
    import mltgnt.memory.api as memory_api

    now = 1_000_600.0
    monkeypatch.setattr(memory_api.time, "time", lambda: now)
    old_mtime = now - 600
    os.utime(lock_path, (old_mtime, old_mtime))
    with persona_memory_lock(config, "stale_test", timeout_sec=1.0) as ok:
        assert ok


def test_persona_memory_lock_keeps_fresh_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Less than threshold lock File is not deleted and timeout."""
    config = make_config(tmp_path)
    config.chat_dir.mkdir(parents=True, exist_ok=True)
    lock_path = config.chat_dir / ".lock-memory-fresh_test"
    lock_path.touch()
    import os
    import mltgnt.memory.api as memory_api

    now = 1_000_600.0
    os.utime(lock_path, (now, now))
    clock = [0.0]
    monkeypatch.setattr(memory_api.time, "time", lambda: now)
    monkeypatch.setattr(memory_api.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(memory_api.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    with persona_memory_lock(config, "fresh_test", timeout_sec=0.1) as ok:
        assert not ok


# ---------------------------------------------------------------------------
# memory_file_path
# ---------------------------------------------------------------------------

def test_memory_file_path(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    path = memory_file_path(config, "test_persona")
    assert path == config.chat_memory_dir / "test_persona.jsonl"


def test_memory_config_default_chat_memory_dir(tmp_path: Path) -> None:
    config = MemoryConfig(chat_dir=tmp_path)
    path = memory_file_path(config, "persona")
    assert path == tmp_path / "memory" / "persona.jsonl"


def test_memory_config_explicit_chat_memory_dir(tmp_path: Path) -> None:
    other = tmp_path / "other"
    config = MemoryConfig(chat_dir=tmp_path, chat_memory_dir=other)
    path = memory_file_path(config, "persona")
    assert path == other / "persona.jsonl"


def test_memory_config_new_fields() -> None:
    config = MemoryConfig(chat_dir=Path("/tmp/chat"))
    assert config.raw_days == 7
    assert config.mid_weeks == 3
    assert config.compact_threshold_bytes == 40_960
    assert config.compact_target_bytes == 25_600
    assert config.preferences_section_name
    assert not config.preferences_section_name.isascii()
    assert config.protected_layers == ("caveat",)


def test_memory_config_new_fields_custom() -> None:
    config = MemoryConfig(
        chat_dir=Path("/tmp/chat"),
        raw_days=14,
        mid_weeks=4,
        compact_threshold_bytes=81_920,
        compact_target_bytes=51_200,
        preferences_section_name="User Preferences",
        protected_layers=(),
    )
    assert config.raw_days == 14
    assert config.mid_weeks == 4
    assert config.compact_threshold_bytes == 81_920
    assert config.compact_target_bytes == 51_200
    assert config.preferences_section_name == "User Preferences"
    assert config.protected_layers == ()


def test_ensure_jsonl_no_md_fallback(tmp_path: Path) -> None:
    """.jsonl HOME.md Without automatic migration .jsonl Return the path as it is (empty string)."""
    config = make_config(tmp_path)
    md_path = memory_file_path(config, "persona").with_suffix(".md")
    md_path.write_text("## User preferences\n\npreference content\n", encoding="utf-8")

    result = read_memory_tail_text(config, "persona", max_bytes=4096, max_entries=20)
    assert result == ""
    assert not memory_file_path(config, "persona").exists()


# ---------------------------------------------------------------------------
# assemble_entries_text
# ---------------------------------------------------------------------------

def test_assemble_entries_text_preferences_heading() -> None:
    """preferences entries use the preferences heading in output."""
    entries = [
        _entry("1970-01-01T00:00:00+00:00", "system", "Like content", "preferences"),
    ]
    result = assemble_entries_text(entries)
    assert f"## {MemoryConfig(chat_dir=Path('/tmp/chat')).preferences_section_name}" in result
    assert "Like content" in result


def test_assemble_entries_text_regular_entry() -> None:
    """Normal entries use ts — role [source] in the heading."""
    entries = [
        _entry("2030-05-09T17:00:00+09:00", "user", "Content", "file"),
    ]
    result = assemble_entries_text(entries)
    assert "## 2030-05-09 17:00 — user [file]" in result
    assert "Content" in result


def test_assemble_entries_text_separator() -> None:
    """Multiple entries --- separated by."""
    entries = [
        _entry("2030-01-01T00:00:00+09:00", "user", "A", "file"),
        _entry("2030-01-02T00:00:00+09:00", "user", "B", "file"),
    ]
    result = assemble_entries_text(entries)
    assert "---" in result


# ---------------------------------------------------------------------------
# Issue #9386 AC1 — v2 records readable on every read path
# ---------------------------------------------------------------------------

def test_v2_record_readable_from_all_read_paths(tmp_path: Path) -> None:
    """Issue #9386 AC1: one v2 line is visible via every episodic reader."""
    config = make_config(tmp_path)
    persona_root = config.chat_memory_dir / "ac1"
    persona_root.mkdir(parents=True)
    ref = MemoryRef(space="S1", thread="T1", message="M1")
    marker_ts = "2026-12-10T10:00:00+09:00"
    episode = _entry(
        marker_ts,
        "user",
        "ac1-unified-body",
        "chat",
        key="ac1-key",
        ref=ref,
    )
    episodes_path = persona_root / "episodes.jsonl"
    _write_jsonl(episodes_path, [episode])

    tail_text = read_memory_tail_text(config, "ac1", max_bytes=4096, max_entries=5)
    assert "ac1-unified-body" in tail_text

    thread_text = thread_tail_text(
        episodes_path, space_id="S1", thread_key="T1", max_entries=5,
    )
    assert "ac1-unified-body" in thread_text

    recent_text = recent_episodes_text(
        episodes_path,
        since=parse_timestamp("2026-12-10T09:00:00+09:00"),
        max_entries=5,
    )
    assert "ac1-unified-body" in recent_text

    search_text = read_memory_by_relevance(
        config, "ac1", "unified", max_bytes=4096, max_entries=5,
    )
    assert "ac1-unified-body" in search_text

    collected = collect_new_episodes(
        persona_root,
        "2026-12-10T09:00:00+09:00",
    )
    assert [e.content for e in collected] == ["ac1-unified-body"]

    moved = archive_episodes(
        persona_root,
        now=datetime(2027, 1, 1, 0, 0, tzinfo=_TZ),
        keep_days=90,
    )
    assert moved == 0
    kept = episodes_path.read_text(encoding="utf-8")
    assert "ac1-unified-body" in kept
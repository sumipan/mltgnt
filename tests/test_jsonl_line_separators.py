"""Record files keep lines that hold U+2028, U+2029 or U+0085 whole."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt._jsonl_lines import numbered_jsonl_lines
from mltgnt.config import MemoryConfig
from mltgnt.memory._format import MemoryFormatError, parse_jsonl, write_store_marker
from mltgnt.memory.api import append_memory_entry, read_memory_entries
from mltgnt.memory.archive import archive_episodes
from mltgnt.memory.migrate import migrate_store
from mltgnt.memory.semantic import SemanticStore

SEPARATORS = ["\u2028", "\u2029", "\x85"]
STEM = "alice"
NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def test_helper_splits_on_newline_only():
    text = "a\u2028b\nc\r\n\nd\n"
    assert numbered_jsonl_lines(text) == [(1, "a\u2028b"), (2, "c"), (3, ""), (4, "d")]


def test_helper_empty_and_no_trailing_newline():
    assert numbered_jsonl_lines("") == []
    assert numbered_jsonl_lines("a\nb") == [(1, "a"), (2, "b")]


@pytest.mark.parametrize("sep", SEPARATORS + ["\r", "\x0c"])
def test_helper_keeps_other_separators_inside_line(sep):
    assert numbered_jsonl_lines(f"a{sep}b\nc\n") == [(1, f"a{sep}b"), (2, "c")]


@pytest.fixture
def config(tmp_path: Path) -> MemoryConfig:
    (tmp_path / "memory" / STEM).mkdir(parents=True)
    return MemoryConfig(
        chat_dir=tmp_path,
        chat_memory_dir=tmp_path / "memory",
        commit_debounce_sec=None,
        lock_timeout_sec=0.1,
    )


@pytest.mark.parametrize("sep", SEPARATORS)
def test_episode_round_trip_keeps_other_entries(config, sep):
    content = f"before{sep}after"
    append_memory_entry(config, STEM, "user", "first", "2026-01-02T03:04:05+00:00", source_tag="t")
    append_memory_entry(config, STEM, "user", content, "2026-01-02T03:04:06+00:00", source_tag="t")
    append_memory_entry(config, STEM, "user", "last", "2026-01-02T03:04:07+00:00", source_tag="t")
    assert [e.content for e in read_memory_entries(config, STEM)] == ["first", content, "last"]


@pytest.mark.parametrize("sep", SEPARATORS)
def test_dedupe_key_found_after_record_with_separator(config, sep):
    kwargs = dict(source_tag="t", dedupe_key="k1")
    append_memory_entry(config, STEM, "user", f"x{sep}y", "2026-01-02T03:04:05+00:00", **kwargs)
    append_memory_entry(config, STEM, "user", f"x{sep}y", "2026-01-02T03:04:06+00:00", **kwargs)
    assert len(read_memory_entries(config, STEM)) == 1


@pytest.mark.parametrize("sep", SEPARATORS)
def test_semantic_store_keeps_record_whole(tmp_path, sep):
    store = SemanticStore(tmp_path / STEM / "semantic.jsonl", persona_stem=STEM)
    first = store.append("fact", f"a{sep}b", "user", "slack", ts=NOW)
    second = store.append("fact", "plain", "user", "slack", ts=NOW + timedelta(seconds=1))
    assert [e.content for e in store.entries()] == [f"a{sep}b", "plain"]
    assert store.supersede(first.id) is True
    by_id = {e.id: e for e in store.entries()}
    assert by_id[first.id].content == f"a{sep}b"
    assert by_id[second.id].content == "plain"
    assert len(by_id) == 2


@pytest.mark.parametrize("sep", SEPARATORS)
def test_archive_keeps_record_whole(tmp_path, sep):
    persona_dir = tmp_path / STEM
    persona_dir.mkdir()
    write_store_marker(tmp_path)
    old = datetime(2025, 1, 2, tzinfo=timezone.utc)
    cfg = MemoryConfig(
        chat_dir=tmp_path, chat_memory_dir=tmp_path, commit_debounce_sec=None, lock_timeout_sec=0.1
    )
    append_memory_entry(cfg, STEM, "user", f"old{sep}rec", old.isoformat(), source_tag="t")
    append_memory_entry(cfg, STEM, "user", f"new{sep}rec", NOW.isoformat(), source_tag="t")
    assert archive_episodes(persona_dir, now=NOW, keep_days=90) == 1
    assert [e.content for e in parse_jsonl(persona_dir / "episodes.jsonl")] == [f"new{sep}rec"]
    [archived] = list((persona_dir / "episodes").glob("*.jsonl"))
    assert [e.content for e in parse_jsonl(archived)] == [f"old{sep}rec"]


@pytest.mark.parametrize("sep", SEPARATORS)
def test_migrate_keeps_record_whole(tmp_path, sep):
    store = tmp_path / "store"
    (store / STEM).mkdir(parents=True)
    row = {
        "timestamp": "2025-03-04 09:30",
        "role": "user",
        "content": f"a{sep}b",
        "source_tag": "[slack]",
        "dedupe_key": "k",
        "layer": "episodic",
    }
    f = store / STEM / "episodes.jsonl"
    f.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    report = migrate_store(store, ZoneInfo("Asia/Tokyo"), dry_run=False, skip_unreadable=False)
    assert report.unreadable_count == 0
    assert [e.content for e in parse_jsonl(f)] == [f"a{sep}b"]


def test_broken_line_still_reports_file_line_number(tmp_path):
    path = tmp_path / "episodes.jsonl"
    good = '{"v": 2}'
    path.write_text(f"\n\u2028{good}\nnot json\n", encoding="utf-8")
    with pytest.raises(MemoryFormatError) as info:
        parse_jsonl(path)
    assert info.value.code == "MEMORY_RECORD_INVALID"
    assert f"{path}:2" in str(info.value)

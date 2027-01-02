"""Behaviour tests for episode collection, batching and reflect state."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory import MemoryEntry, parse_jsonl
from mltgnt.memory.api import append_memory_entry
from mltgnt.memory.reflect_job import (
    advance_state,
    collect_new_episodes,
    load_reflect_state,
    select_batch,
)

T0 = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
JST = timezone(timedelta(hours=9))


def _ep(minutes, content="c", key=None, tz=timezone.utc):
    ts = (T0 + timedelta(minutes=minutes)).astimezone(tz)
    return MemoryEntry(ts=ts, role="user", content=content, source="test", key=key)


@pytest.fixture
def persona_dir(tmp_path):
    d = tmp_path / "memory" / "p"
    d.mkdir(parents=True)
    return d


@pytest.fixture
def write(tmp_path, persona_dir):
    config = MemoryConfig(chat_dir=tmp_path, chat_memory_dir=tmp_path / "memory", commit_debounce_sec=None)

    def _write(*items):
        for minutes, key in items:
            assert append_memory_entry(
                config, "p", "user", f"ep {key}", at=T0 + timedelta(minutes=minutes),
                source_tag="test", dedupe_key=key,
            )
        return parse_jsonl(persona_dir / "episodes.jsonl")

    return _write


def _keys(entries):
    return [e.key for e in entries]


def test_collect_returns_all_when_no_last_ts(persona_dir, write):
    write((0, "a"), (1, "b"))
    assert _keys(collect_new_episodes(persona_dir, None)) == ["a", "b"]


def test_collect_returns_later_and_unseen_at_boundary(persona_dir, write):
    write((0, "a"), (1, "b"), (1, "c"), (2, "d"))
    last = (T0 + timedelta(minutes=1)).isoformat()
    got = collect_new_episodes(persona_dir, last, seen_keys=["b"])
    assert _keys(got) == ["c", "d"]
    assert _keys(collect_new_episodes(persona_dir, last)) == ["b", "c", "d"]


def test_collect_compares_instants_across_offsets(persona_dir, write):
    write((0, "a"), (1, "b"))
    last = (T0 + timedelta(minutes=0)).astimezone(JST).isoformat()
    assert _keys(collect_new_episodes(persona_dir, last, seen_keys=["a"])) == ["b"]


def test_select_batch_takes_oldest_up_to_max_chars():
    eps = [_ep(i, "abcd", key=f"k{i}") for i in range(4)]
    taken, remaining = select_batch(eps, 9)
    assert taken == eps[:2]
    assert remaining == 2


@pytest.mark.parametrize("episodes,max_chars", [([], 10), ([_ep(0)], 0), ([_ep(0)], -1)])
def test_select_batch_empty_or_nonpositive_budget(episodes, max_chars):
    assert select_batch(episodes, max_chars) == ([], len(episodes))


def test_select_batch_keeps_same_timestamp_group_whole():
    eps = [_ep(0, "ab", key="a"), _ep(1, "ab", key="b"), _ep(1, "ab", key="c")]
    taken, remaining = select_batch(eps, 5)
    assert taken == eps[:1]
    assert remaining == 2


def test_select_batch_takes_oversized_first_group_whole():
    eps = [_ep(0, "abcdef", key="a"), _ep(0, "abcdef", key="b"), _ep(1, "x", key="c")]
    taken, remaining = select_batch(eps, 3)
    assert taken == eps[:2]
    assert remaining == 1


def test_advance_state_sets_latest_instant_keys_and_resets_failures():
    taken = [_ep(0, key="a"), _ep(2, key="b"), _ep(2, key="c")]
    state = advance_state({"last_ts": None, "failures": 3}, taken)
    assert state["failures"] == 0
    assert state["last_keys"] == ["b", "c"]
    assert parse_jsonl_ts(state["last_ts"]) == taken[1].ts


def parse_jsonl_ts(text):
    return datetime.fromisoformat(text)


def test_advance_state_merges_keys_for_same_instant_without_duplicates():
    first = advance_state({}, [_ep(1, key="a"), _ep(1, key="b")])
    taken = [_ep(1, key="b", tz=JST), _ep(1, key="c", tz=JST)]
    state = advance_state({**first, "failures": 2}, taken)
    assert state["last_keys"] == ["a", "b", "c"]


def test_advance_state_replaces_keys_when_instant_moves():
    first = advance_state({}, [_ep(1, key="a")])
    assert advance_state(first, [_ep(2, key="b")])["last_keys"] == ["b"]


def test_advance_state_rejects_empty_batch():
    with pytest.raises(ValueError):
        advance_state({}, [])


def test_load_state_returns_empty_for_missing_invalid_or_non_object(tmp_path):
    assert load_reflect_state(tmp_path / "missing.json") == {}
    for name, text in (("bad.json", "{oops"), ("list.json", "[1]")):
        (tmp_path / name).write_text(text, encoding="utf-8")
        assert load_reflect_state(tmp_path / name) == {}


def _reflect_records(caplog):
    return [r for r in caplog.records if r.name == "mltgnt.memory.reflect_job"]


def test_load_state_warns_on_invalid_json(tmp_path, caplog):
    path = tmp_path / "bad.json"
    path.write_text("{oops", encoding="utf-8")
    with caplog.at_level("WARNING", logger="mltgnt.memory.reflect_job"):
        assert load_reflect_state(path) == {}
    records = _reflect_records(caplog)
    assert len(records) == 1
    assert records[0].levelname == "WARNING"
    assert str(path) in records[0].getMessage()


def test_load_state_warns_on_non_object(tmp_path, caplog):
    path = tmp_path / "list.json"
    path.write_text("[1]", encoding="utf-8")
    with caplog.at_level("WARNING", logger="mltgnt.memory.reflect_job"):
        assert load_reflect_state(path) == {}
    records = _reflect_records(caplog)
    assert len(records) == 1
    assert records[0].levelname == "WARNING"
    assert str(path) in records[0].getMessage()
    assert "list" in records[0].getMessage()


def test_load_state_silent_on_missing_file(tmp_path, caplog):
    with caplog.at_level("DEBUG", logger="mltgnt.memory.reflect_job"):
        assert load_reflect_state(tmp_path / "missing.json") == {}
    assert _reflect_records(caplog) == []


def test_load_state_returns_stored_object(tmp_path):
    path = tmp_path / "s.json"
    path.write_text('{"p": {"failures": 1}}', encoding="utf-8")
    assert load_reflect_state(path) == {"p": {"failures": 1}}

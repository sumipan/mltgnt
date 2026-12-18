"""Tests for mltgnt.memory.context (Issue #6238, #7324, #9386)."""
from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from mltgnt.config.language import EN
from mltgnt.memory import MemoryEntry, MemoryRef
from mltgnt.memory._format import entry_to_json, write_store_marker
from mltgnt.memory.context import (
    TRUNCATED_MARK,
    build_memory_context,
    fit_newest,
    recent_episodes_text,
    thread_tail_text,
)
from mltgnt.memory.semantic import SemanticStore
from mltgnt.memory.turn_records import direct_dedupe_base

JST = timezone(timedelta(hours=9))
BASE = datetime(2026, 9, 27, 10, 0, tzinfo=JST)


def _episode(
    space: str | None,
    thread: str,
    message: str,
    content: str,
    ts: datetime = BASE,
    *,
    peer: str | None = None,
) -> MemoryEntry:
    ref = MemoryRef(space=space, thread=thread, message=message) if space is not None else None
    key = f"{direct_dedupe_base(space or '', thread, message)}:user"
    return MemoryEntry(
        ts=ts,
        role="user",
        content=content,
        source="slack",
        key=key,
        ref=ref,
        peer=peer,
    )


def _write_episodes(path: Path, entries: list[MemoryEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(entry_to_json(e) + "\n" for e in entries), encoding="utf-8")


def _persona(tmp_path: Path, name: str = "p") -> Path:
    persona = tmp_path / name
    persona.mkdir()
    write_store_marker(tmp_path)
    return persona


def test_thread_tail_filters_by_full_thread_token(tmp_path: Path) -> None:
    path = tmp_path / "episodes.jsonl"
    _write_episodes(
        path,
        [_episode("S", "T", "1", "thread ST"), _episode("S", "T2", "2", "thread ST2")],
    )
    out = thread_tail_text(path, space_id="S", thread_key="T", max_entries=5)
    assert "thread ST" in out
    assert "thread ST2" not in out


def test_thread_tail_applies_limit_and_empty_boundaries(tmp_path: Path) -> None:
    path = tmp_path / "episodes.jsonl"
    _write_episodes(path, [_episode("S", "T", str(i), f"msg{i}") for i in range(5)])
    limited = thread_tail_text(path, space_id="S", thread_key="T", max_entries=2)
    assert "msg3" in limited and "msg4" in limited
    assert "msg0" not in limited
    missing = tmp_path / "missing.jsonl"
    assert thread_tail_text(missing, space_id="S", thread_key="T", max_entries=5) == ""
    assert thread_tail_text(path, space_id="S", thread_key="", max_entries=5) == ""
    assert thread_tail_text(path, space_id="S", thread_key="T", max_entries=0) == ""


def test_thread_tail_excludes_same_thread_id_in_other_space(tmp_path: Path) -> None:
    """Issue #9386: a thread is identified by both space and thread ids."""
    path = tmp_path / "episodes.jsonl"
    _write_episodes(
        path,
        [_episode("S1", "T", "1", "in s1"), _episode("S2", "T", "2", "in s2")],
    )
    out = thread_tail_text(path, space_id="S1", thread_key="T", max_entries=5)
    assert "in s1" in out
    assert "in s2" not in out


def test_thread_exclusion_keeps_same_thread_id_in_other_space(tmp_path: Path) -> None:
    """Issue #9386: excluding the current thread does not drop another space's thread."""
    persona = _persona(tmp_path)
    _write_episodes(
        persona / "episodes.jsonl",
        [
            _episode("S1", "T", "1", "current thread", BASE),
            _episode("S2", "T", "2", "other space same id", BASE),
        ],
    )
    text = build_memory_context(
        persona,
        persona_stem="p",
        space_id="S1",
        thread_key="T",
        thread_tail_entries=0,
        recent_hours=24,
        recent_entries=10,
        now=BASE + timedelta(hours=1),
    )
    assert "other space same id" in text
    assert "current thread" not in text


def test_ids_with_colons_match_thread_exactly(tmp_path: Path) -> None:
    """Issue #9386: ids containing ':' do not confuse the thread match or grouping."""
    path = tmp_path / "episodes.jsonl"
    _write_episodes(
        path,
        [
            _episode("a:b", "c", "m:1", "thread abc"),
            _episode("a", "b:c", "m:2", "thread a-bc"),
            _episode("a:b", "c", "m:3", "thread abc again", BASE + timedelta(minutes=1)),
        ],
    )
    out = thread_tail_text(path, space_id="a:b", thread_key="c", max_entries=5)
    assert "thread abc" in out and "thread abc again" in out
    assert "thread a-bc" not in out
    excluded = recent_episodes_text(
        path,
        since=BASE - timedelta(hours=1),
        max_entries=10,
        exclude_thread_key="b:c",
        exclude_space_id="a",
    )
    assert "thread a-bc" not in excluded
    assert "thread abc" in excluded
    capped = recent_episodes_text(
        path, since=BASE - timedelta(hours=1), max_entries=10, per_thread_entries=1
    )
    assert "thread abc again" in capped
    assert "thread a-bc" in capped
    assert "thread abc" not in capped.splitlines()


def test_recent_episodes_compares_instants_across_offsets(tmp_path: Path) -> None:
    """Issue #9370 AC-4 / #9386: aware and naive since compare as instants."""
    path = tmp_path / "episodes.jsonl"
    instant_utc = datetime(2026, 12, 10, 6, 0, tzinfo=UTC)
    _write_episodes(
        path,
        [
            _episode("S", "T", "1", "jst entry", instant_utc.astimezone(JST)),
            _episode("S", "T", "2", "utc entry", instant_utc),
        ],
    )
    since_naive = instant_utc.astimezone().replace(tzinfo=None) - timedelta(hours=1)
    out = recent_episodes_text(path, since=since_naive, max_entries=5)
    assert "jst entry" in out and "utc entry" in out
    out_late = recent_episodes_text(path, since=instant_utc + timedelta(minutes=1), max_entries=5)
    assert out_late == ""


def test_build_memory_context_composes_enabled_sections(tmp_path: Path) -> None:
    persona = _persona(tmp_path)
    store = SemanticStore(persona / "semantic.jsonl", persona_stem="p")
    store.append("fact", "core fact", "user", "test", ts=BASE)
    _write_episodes(
        persona / "episodes.jsonl",
        [
            _episode("C", "T", "1", "same thread", BASE + timedelta(hours=1)),
            _episode("C", "U", "2", "other thread", BASE + timedelta(hours=1, minutes=30)),
        ],
    )
    text = build_memory_context(
        persona,
        persona_stem="p",
        space_id="C",
        thread_key="T",
        recent_hours=24,
        recent_entries=5,
        now=BASE + timedelta(hours=2),
    )
    assert "core fact" in text
    assert "same thread" in text
    assert "other thread" in text
    assert "\n\n" in text


def test_build_memory_context_uses_heading_precedence(tmp_path: Path) -> None:
    persona = _persona(tmp_path)
    store = SemanticStore(persona / "semantic.jsonl", persona_stem="p")
    store.append("fact", "fact body", "user", "test", ts=BASE)
    pack = dataclasses.replace(
        EN,
        memory_core_heading="PACK CORE",
        memory_thread_tail_heading="PACK THREAD",
        memory_recent_heading="PACK RECENT",
    )
    text_pack = build_memory_context(
        persona, persona_stem="p", space_id=None, thread_key=None, pack=pack
    )
    assert "PACK CORE" in text_pack

    text_explicit = build_memory_context(
        persona,
        persona_stem="p",
        space_id=None,
        thread_key=None,
        pack=pack,
        core_heading="EXPLICIT CORE",
    )
    assert "EXPLICIT CORE" in text_explicit
    assert "PACK CORE" not in text_explicit

    text_default = build_memory_context(
        persona, persona_stem="p", space_id=None, thread_key=None, pack=None
    )
    assert "## Memory (core)" in text_default


def test_recent_episodes_filters_by_peer(tmp_path: Path) -> None:
    """Issue #7324: peer filter keeps only matching episodic lines."""
    path = tmp_path / "episodes.jsonl"
    _write_episodes(
        path,
        [
            _episode("S", "thread-a", "1", "alice one", peer="alice"),
            _episode("S", "thread-a", "2", "alice two", peer="alice"),
            _episode("S", "thread-b", "3", "bob one", peer="bob"),
            _episode("S", "thread-b", "4", "bob two", peer="bob"),
            _episode("S", "thread-c", "5", "no peer line"),
        ],
    )
    out = recent_episodes_text(
        path, since=BASE - timedelta(hours=1), max_entries=20, peer="alice"
    )
    assert "alice one" in out and "alice two" in out
    assert "bob one" not in out and "bob two" not in out
    assert "no peer line" not in out


def test_recent_episodes_caps_each_thread_before_the_total(tmp_path: Path) -> None:
    """Issue #7324: per-thread cap runs before the global tail limit."""
    path = tmp_path / "episodes.jsonl"
    entries = [
        _episode("S", "thread-x", str(i), f"x-old-{i}", BASE - timedelta(minutes=60 - i))
        for i in range(6)
    ] + [
        _episode("S", "thread-y", str(i), f"y-new-{i}", BASE + timedelta(minutes=60 + i))
        for i in range(6)
    ]
    _write_episodes(path, entries)
    since = BASE - timedelta(hours=2)
    uncapped = recent_episodes_text(path, since=since, max_entries=6)
    assert "y-new-5" in uncapped and "x-old-0" not in uncapped
    capped = recent_episodes_text(path, since=since, max_entries=6, per_thread_entries=2)
    for i in range(4):
        assert f"x-old-{i}" not in capped and f"y-new-{i}" not in capped
    assert "x-old-4" in capped and "x-old-5" in capped
    assert "y-new-4" in capped and "y-new-5" in capped
    assert capped.index("x-old-4") < capped.index("y-new-4")


def test_recent_episodes_cap_leaves_lines_without_ref_uncapped(tmp_path: Path) -> None:
    """Issue #9386: lines without ref belong to no thread."""
    path = tmp_path / "episodes.jsonl"
    _write_episodes(
        path,
        [_episode(None, "", str(i), f"observed-{i}", BASE + timedelta(minutes=i)) for i in range(3)],
    )
    out = recent_episodes_text(
        path, since=BASE - timedelta(hours=1), max_entries=10, per_thread_entries=1
    )
    for i in range(3):
        assert f"observed-{i}" in out


def test_recent_episodes_without_filters_keeps_every_line(tmp_path: Path) -> None:
    """Issue #7324: omitting peer and per-thread caps keeps every recent line."""
    path = tmp_path / "episodes.jsonl"
    _write_episodes(
        path,
        [
            _episode("S", "thread-a", "1", "with peer", peer="alice"),
            _episode("S", "thread-b", "2", "without peer"),
        ],
    )
    out = recent_episodes_text(path, since=BASE - timedelta(hours=1), max_entries=10)
    assert "with peer" in out and "without peer" in out


def test_build_memory_context_passes_recent_peer_and_per_thread(tmp_path: Path) -> None:
    """Issue #7324: build_memory_context forwards peer and per-thread limits."""
    persona = _persona(tmp_path)
    entries = [
        _episode("C", "thread-other", f"a{i}", f"alice-other-{i}", BASE + timedelta(minutes=i), peer="alice")
        for i in range(3)
    ]
    entries.append(_episode("C", "thread-other", "b0", "bob-other", BASE + timedelta(minutes=30), peer="bob"))
    entries.append(
        _episode("C", "thread-current", "c0", "current-thread", BASE + timedelta(hours=1), peer="alice")
    )
    _write_episodes(persona / "episodes.jsonl", entries)
    text = build_memory_context(
        persona,
        persona_stem="p",
        space_id="C",
        thread_key="thread-current",
        thread_tail_entries=0,
        recent_hours=48,
        recent_entries=12,
        recent_peer="alice",
        recent_per_thread_entries=2,
        now=BASE + timedelta(hours=2),
    )
    assert "alice-other-1" in text and "alice-other-2" in text
    assert "alice-other-0" not in text
    assert "bob-other" not in text
    assert "current-thread" not in text


def test_recent_episodes_text_fits_within_total_chars(tmp_path: Path) -> None:
    """Issue #10307 AC4."""
    path = tmp_path / "episodes.jsonl"

    def body(i: int) -> str:
        tag = f"R{i:02d}"
        return tag + ("b" * (500 - len(tag)))

    entries = [
        _episode(
            "S",
            f"thread-{i}",
            str(i),
            body(i),
            BASE + timedelta(minutes=i),
        )
        for i in range(10)
    ]
    _write_episodes(path, entries)
    out = recent_episodes_text(
        path, since=BASE - timedelta(hours=1), max_entries=12
    )
    assert [body(i) in out for i in range(10)] == [False] * 6 + [True] * 4


def test_fit_newest_stops_at_first_overflow() -> None:
    """Issue #10307 AC6."""
    a, b, c = "a" * 1000, "b" * 3000, "c" * 1000
    out = fit_newest([a, b, c], total_max_chars=2500)
    assert out == [b[:1200] + TRUNCATED_MARK, c]


def test_build_memory_context_empty_inputs_return_empty(tmp_path: Path) -> None:
    persona = _persona(tmp_path, "empty")
    for thread_key in (None, "T"):
        assert (
            build_memory_context(persona, persona_stem="empty", space_id="C", thread_key=thread_key)
            == ""
        )

"""Tests for mltgnt.memory.reflect_job (Issue #6239, #9386)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from ghdag.vcs import LocalGitSink

from mltgnt.memory._commit import flush_memory_commits
from mltgnt.memory._format import (
    MemoryEntry,
    MemoryFormatError,
    entry_to_json,
    parse_timestamp,
    write_store_marker,
)
from mltgnt.memory.reflect_job import (
    advance_state,
    collect_new_episodes,
    load_reflect_state,
    save_reflect_state,
    select_batch,
)

T1 = "2026-01-10T09:00:00+09:00"
T2 = "2026-01-12T10:00:00+09:00"
T3 = "2026-01-14T11:00:00+09:00"


def _episode(ts: str, content: str = "msg") -> MemoryEntry:
    return MemoryEntry(ts=parse_timestamp(ts), role="user", content=content, source="chat")


def _row(entry: MemoryEntry) -> dict:
    return json.loads(entry_to_json(entry))


def _write_episodes(persona_dir: Path, entries: list[MemoryEntry]) -> None:
    persona_dir.mkdir(parents=True, exist_ok=True)
    write_store_marker(persona_dir.parent)
    text = "".join(entry_to_json(e) + "\n" for e in entries)
    (persona_dir / "episodes.jsonl").write_text(text, encoding="utf-8")


_MEMORY_ALLOW = ("chat/memory/",)


def _git(work: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(work), *args], check=True, capture_output=True, text=True
    ).stdout


def _count(work: Path) -> int:
    return int(_git(work, "rev-list", "--count", "HEAD").strip())


def _subjects(work: Path, n: int) -> list[str]:
    return _git(work, "log", f"-{n}", "--format=%s").splitlines()


def _setup_git_sink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    sink = LocalGitSink.create(tmp_path, owner="mltgnt", allow_prefixes=list(_MEMORY_ALLOW))
    prefixes = ", ".join(f'"{p}"' for p in _MEMORY_ALLOW)
    ghdag_dir = tmp_path / ".ghdag"
    ghdag_dir.mkdir(parents=True)
    cfg = ghdag_dir / "vcs.yml"
    cfg.write_text(
        f'audit_path: "{tmp_path / "audit.jsonl"}"\n'
        "sinks:\n"
        "  memory:\n"
        f'    repo_root: "{sink.repo_root}"\n'
        "    branch: main\n"
        "    owner: mltgnt\n"
        f"    allow_prefixes: [{prefixes}]\n"
        "    push: immediate\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    return sink.repo_root


def _git_memory_layout(work: Path) -> tuple[Path, Path]:
    memory_dir = work / "chat" / "memory"
    memory_dir.mkdir(parents=True)
    write_store_marker(memory_dir)
    _git(work, "add", "chat/memory/.memory-format.json")
    _git(work, "commit", "-q", "-m", "seed memory format marker")
    state_file = memory_dir / ".reflect-state.json"
    return memory_dir, state_file


def _episode_dedupe_key(entry: MemoryEntry) -> str:
    data = _row(entry)
    dedupe = data.get("key")
    if dedupe:
        return str(dedupe)
    parts = (
        str(data.get("ts") or ""),
        str(data.get("role") or ""),
        str(data.get("content") or ""),
    )
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()


def test_reflect_state_round_trip(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    assert load_reflect_state(missing) == {}
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert load_reflect_state(broken) == {}

    state_file = tmp_path / "state.json"
    save_reflect_state(state_file, {"persona-a": {"last_ts": T2, "failures": 0}})

    loaded = json.loads(state_file.read_text(encoding="utf-8"))
    assert loaded == {"persona-a": {"last_ts": T2, "failures": 0}}
    assert not (tmp_path / "state.json.tmp").exists()
    assert load_reflect_state(state_file) == loaded


def test_collect_compares_last_ts_and_episodes_as_instants(tmp_path: Path) -> None:
    """Issue #9386: last_ts at +00:00 and episodes at +09:00 compare as instants."""
    persona_dir = tmp_path / "p"
    _write_episodes(
        persona_dir,
        [
            _episode("2026-12-10T09:00:00+09:00", "before"),
            _episode("2026-12-10T09:25:00+09:00", "same instant"),
            _episode("2026-12-10T09:26:00+09:00", "after"),
        ],
    )
    collected = collect_new_episodes(
        persona_dir,
        "2026-12-10T00:25:00+00:00",
        seen_keys=[_episode_dedupe_key(_episode("2026-12-10T09:25:00+09:00", "same instant"))],
    )
    assert [e.content for e in collected] == ["after"]


def test_advance_state_uses_latest_instant_across_offsets() -> None:
    """Issue #9381 / #9386: last_ts advances to the latest instant, not the largest string."""
    latest = _episode("2026-12-09T11:00:00+00:00", "c")
    taken = [
        _episode("2026-12-09T18:00:00+09:00", "a"),
        _episode("2026-12-09T19:30:00+09:00", "b"),
        latest,
    ]
    state = advance_state({"last_ts": None, "last_keys": [], "failures": 0}, taken)
    assert parse_timestamp(state["last_ts"]) == latest.ts
    assert state["last_keys"] == [_episode_dedupe_key(latest)]


def test_collect_stops_on_episode_that_is_not_version_2(tmp_path: Path) -> None:
    """Issue #9386: unreadable timestamps are not collected silently."""
    persona_dir = tmp_path / "p"
    _write_episodes(persona_dir, [_episode("2026-12-10T09:00:00+09:00", "ok")])
    with (persona_dir / "episodes.jsonl").open("a", encoding="utf-8") as f:
        bad = _row(_episode("2026-12-10T09:00:00+09:00", "bad"))
        bad["ts"] = "not-a-time"
        f.write(json.dumps(bad) + "\n")
    with pytest.raises(MemoryFormatError):
        collect_new_episodes(persona_dir, "2026-12-10T08:00:00+09:00")


def test_advance_state_same_instant_is_neither_lost_nor_repeated(tmp_path: Path) -> None:
    """Issue #9381: episodes at the same instant dedupe via last_keys after advance_state."""
    persona_dir = tmp_path / "persona-a"
    first = _episode("2026-12-09T17:36:00+09:00", "first")
    second = _episode("2026-12-09T17:36:00+09:00", "second")
    _write_episodes(persona_dir, [first, second])

    state = advance_state({"last_ts": None, "last_keys": [], "failures": 0}, [first])
    collected = collect_new_episodes(
        persona_dir, state["last_ts"], seen_keys=state["last_keys"],
    )
    assert [e.content for e in collected] == ["second"]

    state = advance_state(state, collected)
    assert collect_new_episodes(
        persona_dir, state["last_ts"], seen_keys=state["last_keys"],
    ) == []


def test_select_batch_respects_max_chars() -> None:
    """Issue #9562: batch content stays within max_chars."""
    episodes = [
        _episode(f"2026-01-01T10:{i:02d}:00+09:00", "a" * 100)
        for i in range(3)
    ]
    taken, remaining = select_batch(episodes, max_chars=100)
    assert sum(len(e.content) for e in taken) <= 100
    assert remaining == len(episodes) - len(taken)


def test_select_batch_keeps_same_ts_group() -> None:
    """Issue #9562: same-ts groups are not split unless they are the first group."""
    ts = "2026-01-01T10:00:00+09:00"
    prefix = [_episode("2026-01-01T09:00:00+09:00", "x" * 60)]
    same_ts = [_episode(ts, "y" * 30) for _ in range(3)]
    taken, remaining = select_batch(prefix + same_ts, max_chars=100)
    assert len(taken) == 1
    assert taken[0].content == "x" * 60
    assert remaining == 3

    only_same = same_ts
    taken2, remaining2 = select_batch(only_same, max_chars=50)
    assert len(taken2) == 3
    assert remaining2 == 0


def test_advance_state_then_collect_returns_nothing(tmp_path: Path) -> None:
    """Issue #9562: after advance_state, collect_new_episodes at last_ts yields nothing."""
    persona_dir = tmp_path / "p"
    at_ts = _episode("2026-12-09T17:36:00+09:00", "first")
    sibling = _episode("2026-12-09T17:36:00+09:00", "second")
    _write_episodes(persona_dir, [at_ts, sibling])
    state = advance_state({"last_ts": None, "last_keys": [], "failures": 0}, [at_ts, sibling])
    collected = collect_new_episodes(
        persona_dir, state["last_ts"], seen_keys=state["last_keys"],
    )
    assert collected == []


def test_collect_new_episodes_filters_by_last_ts(tmp_path: Path) -> None:
    persona_dir = tmp_path / "p"
    _write_episodes(persona_dir, [_episode(T1), _episode(T3)])
    assert collect_new_episodes(persona_dir, None) == [_episode(T1), _episode(T3)]
    assert collect_new_episodes(persona_dir, T2) == [_episode(T3)]
    assert collect_new_episodes(tmp_path / "missing", T2) == []


def test_save_reflect_state_commits_state_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #8864: reflect-state is committed after debounced flush."""
    work = _setup_git_sink(tmp_path, monkeypatch)
    _memory_dir, state_file = _git_memory_layout(work)
    before = _count(work)
    save_reflect_state(state_file, {"persona-a": {"last_ts": T2, "failures": 0}})
    assert _count(work) == before
    assert flush_memory_commits() == 1
    assert _count(work) == before + 1
    assert _subjects(work, 1) == ["mltgnt(memory): reflect-state reflect"]
    assert _git(work, "status", "--porcelain").strip() == ""

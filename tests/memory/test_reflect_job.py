"""Tests for mltgnt.memory.reflect_job (Issue #6239, #9386)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from ghdag.vcs import LocalGitSink

from mltgnt.memory._commit import flush_memory_commits
from mltgnt.memory._format import (
    MemoryEntry,
    MemoryFormatError,
    entry_to_json,
    format_timestamp,
    parse_timestamp,
    write_store_marker,
)
from mltgnt.memory.reflect_job import (
    LLM_VERSION,
    advance_state,
    apply_from_payloads,
    build_collect_payload,
    collect_new_episodes,
    load_reflect_state,
    save_reflect_state,
    select_batch,
    validate_llm_payload,
)
from mltgnt.memory.semantic import SemanticStore

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
T1 = "2026-01-10T09:00:00+09:00"
T2 = "2026-01-12T10:00:00+09:00"
T3 = "2026-01-14T11:00:00+09:00"


@pytest.fixture
def tokyo_tz(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Issue #8865: fix host local TZ for astimezone() in reflect apply."""
    previous = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    yield
    if previous is None:
        monkeypatch.delenv("TZ", raising=False)
    else:
        monkeypatch.setenv("TZ", previous)
    time.tzset()


def _episode(ts: str, content: str = "msg") -> MemoryEntry:
    return MemoryEntry(ts=parse_timestamp(ts), role="user", content=content, source="chat")


def _row(entry: MemoryEntry) -> dict:
    return json.loads(entry_to_json(entry))


def _write_episodes(persona_dir: Path, entries: list[MemoryEntry]) -> None:
    persona_dir.mkdir(parents=True, exist_ok=True)
    write_store_marker(persona_dir.parent)
    text = "".join(entry_to_json(e) + "\n" for e in entries)
    (persona_dir / "episodes.jsonl").write_text(text, encoding="utf-8")


def _memory_layout(tmp_path: Path) -> tuple[Path, Path]:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    write_store_marker(memory_dir)
    state_file = memory_dir / ".reflect-state.json"
    return memory_dir, state_file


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
    cfg = tmp_path / "vcs.yml"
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
    monkeypatch.setenv("GHDAG_VCS_CONFIG", str(cfg))
    monkeypatch.setenv("ENABLE_GIT", "1")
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


def test_collect_returns_only_episodes_after_last_ts(tmp_path: Path) -> None:
    memory_dir, state_file = _memory_layout(tmp_path)
    persona_a = memory_dir / "persona-a"
    at_t2 = _episode(T2)
    _write_episodes(persona_a, [_episode(T1), at_t2, _episode(T3)])
    save_reflect_state(
        state_file,
        {
            "persona-a": {
                "last_ts": T2,
                "last_keys": [_episode_dedupe_key(at_t2)],
                "failures": 0,
            }
        },
    )

    payload = build_collect_payload(memory_dir, state_file=state_file, now=NOW)

    assert payload["version"] == 1
    assert len(payload["items"]) == 1
    row = payload["items"][0]
    assert row["persona"] == "persona-a"
    assert [e["ts"] for e in row["episodes"]] == [T3]
    assert isinstance(row["active"], list)


def test_collect_skips_persona_without_new_episodes(tmp_path: Path) -> None:
    memory_dir, state_file = _memory_layout(tmp_path)
    _write_episodes(memory_dir / "persona-a", [_episode(T1)])
    save_reflect_state(state_file, {"persona-a": {"last_ts": T3, "failures": 0}})
    (memory_dir / "persona-b").mkdir()

    payload = build_collect_payload(memory_dir, state_file=state_file, now=NOW)

    assert payload["items"] == []


def test_collect_persona_filter(tmp_path: Path) -> None:
    memory_dir, state_file = _memory_layout(tmp_path)
    _write_episodes(memory_dir / "persona-a", [_episode(T3)])
    _write_episodes(memory_dir / "persona-b", [_episode(T3, "b")])

    payload = build_collect_payload(
        memory_dir,
        state_file=state_file,
        now=NOW,
        persona_filter=["persona-b"],
    )

    personas = [i["persona"] for i in payload["items"]]
    assert personas == ["persona-b"]




def _valid_collect(persona: str = "persona-a") -> dict:
    return {
        "version": 1,
        "items": [
            {
                "persona": persona,
                "episodes": [_row(_episode(T3))],
                "active": [],
            }
        ],
    }


def _valid_llm(persona: str = "persona-a") -> dict:
    return {
        "version": 1,
        "items": [
            {
                "persona": persona,
                "reflection": "noted",
                "add": [{"kind": "fact", "content": "x", "subject": "user"}],
                "supersede": [],
            }
        ],
    }


def test_validate_llm_payload_rejects_collect_version_mismatch() -> None:
    collect = {"version": 0, "items": [{"persona": "persona-a", "episodes": [], "active": []}]}
    llm = {"version": 1, "items": [{"persona": "persona-a"}]}
    with pytest.raises(ValueError, match="collect version mismatch"):
        validate_llm_payload(collect, llm)


@pytest.mark.parametrize(
    "llm,match",
    [
        ({"version": 2, "items": []}, "llm version mismatch"),
        ({"version": 1, "items": "x"}, "llm.items must be a list"),
        ({"version": 1, "items": ["x"]}, "llm item must be object"),
        ({"version": 1, "items": [{"persona": ""}]}, "persona required"),
        ({"version": 1, "items": [{"persona": "persona-a"}, {"persona": "persona-a"}]}, "duplicate"),
        (
            {"version": 1, "items": [{"persona": "persona-b"}]},
            "persona set mismatch",
        ),
        (
            {
                "version": 1,
                "items": [
                    {"persona": "persona-a"},
                    {"persona": "persona-b"},
                ],
            },
            "persona set mismatch",
        ),
    ],
)
def test_validate_llm_payload_rejects_invalid(llm: dict, match: str) -> None:
    collect = _valid_collect()
    with pytest.raises(ValueError, match=match):
        validate_llm_payload(collect, llm)


def test_validate_llm_payload_accepts_valid() -> None:
    collect = _valid_collect()
    llm = _valid_llm()
    by_persona = validate_llm_payload(collect, llm)
    assert by_persona == {"persona-a": llm["items"][0]}


def test_apply_writes_semantic_ts_as_the_aware_now(tmp_path: Path) -> None:
    """Issue #8865 / #9386: semantic ts is the same instant as now, in stored form."""
    memory_dir, state_file = _memory_layout(tmp_path)
    persona_dir = memory_dir / "persona-a"
    persona_dir.mkdir()
    now = datetime(2026, 12, 5, 17, 4, 54, tzinfo=UTC)

    ok, err = apply_from_payloads(
        _valid_collect(), _valid_llm(), memory_dir=memory_dir, state_file=state_file, now=now
    )

    assert ok is True and err is None
    store = SemanticStore(persona_dir / "semantic.jsonl", persona_stem="persona-a")
    added = [e for e in store.active() if e.kind in ("fact", "reflection")]
    assert len(added) == 2
    for entry in added:
        assert entry.ts == now
        assert entry.id.startswith(f"m_{format_timestamp(entry.ts)[:10]}_")


def test_apply_takes_naive_now_in_process_timezone(tmp_path: Path, tokyo_tz: None) -> None:
    """Issue #8865 / #9386: a naive now gets the process timezone."""
    memory_dir, state_file = _memory_layout(tmp_path)
    persona_dir = memory_dir / "persona-a"
    persona_dir.mkdir()
    now = datetime(2026, 12, 6, 2, 4, 54)

    ok, err = apply_from_payloads(
        _valid_collect(), _valid_llm(), memory_dir=memory_dir, state_file=state_file, now=now
    )

    assert ok is True and err is None
    store = SemanticStore(persona_dir / "semantic.jsonl", persona_stem="persona-a")
    for entry in store.active():
        assert entry.ts == datetime(2026, 12, 6, 2, 4, 54, tzinfo=JST)


def test_apply_keeps_existing_semantic_rows(tmp_path: Path) -> None:
    """Issue #8865: reflection apply does not rewrite pre-existing lines."""
    memory_dir, state_file = _memory_layout(tmp_path)
    persona_dir = memory_dir / "persona-a"
    persona_dir.mkdir()
    existing_id = "m_2026-12-05_0001"
    seed_line = json.dumps(
        {
            "id": existing_id,
            "ts": "2026-12-05T17:04:54+00:00",
            "kind": "fact",
            "content": "keep verbatim",
            "subject": "user",
            "source": "seed",
            "status": "active",
        },
        ensure_ascii=False,
    )
    semantic_path = persona_dir / "semantic.jsonl"
    semantic_path.write_text(seed_line + "\n", encoding="utf-8")

    ok, err = apply_from_payloads(
        _valid_collect(),
        _valid_llm(),
        memory_dir=memory_dir,
        state_file=state_file,
        now=datetime(2026, 12, 5, 17, 4, 54, tzinfo=UTC),
    )

    assert ok is True and err is None
    assert semantic_path.read_text(encoding="utf-8").splitlines()[0] == seed_line
    kept = SemanticStore(semantic_path, persona_stem="persona-a").get(existing_id)
    assert kept is not None and kept.content == "keep verbatim"


def test_apply_writes_semantic_and_advances_last_ts(tmp_path: Path) -> None:
    memory_dir, state_file = _memory_layout(tmp_path)
    persona_dir = memory_dir / "persona-a"
    persona_dir.mkdir()
    store = SemanticStore(persona_dir / "semantic.jsonl", persona_stem="persona-a")
    active = store.append("fact", "keep me", "user", "seed", ts=parse_timestamp(T1))
    collect = {
        "version": 1,
        "items": [
            {
                "persona": "persona-a",
                "episodes": [_row(_episode(T3))],
                "active": [],
            }
        ],
    }
    llm = {
        "version": 1,
        "items": [
            {
                "persona": "persona-a",
                "reflection": "learned",
                "add": [{"kind": "fact", "content": "new fact", "subject": "user"}],
                "supersede": [active.id],
            }
        ],
    }

    ok, err = apply_from_payloads(
        collect,
        llm,
        memory_dir=memory_dir,
        state_file=state_file,
        now=NOW,
    )

    assert ok is True
    assert err is None
    state = load_reflect_state(state_file)
    assert state["persona-a"]["last_ts"] == T3
    assert state["persona-a"]["failures"] == 0
    entries = store.active()
    kinds = {e.kind for e in entries}
    assert "reflection" in kinds
    assert any(e.content == "new fact" for e in entries)
    old = store.get(active.id)
    assert old is not None
    assert old.status == "superseded"


def test_apply_failure_notifies_once_at_threshold(tmp_path: Path) -> None:
    memory_dir, state_file = _memory_layout(tmp_path)
    persona_dir = memory_dir / "persona-a"
    _write_episodes(persona_dir, [_episode(T3)])
    collect = _valid_collect()
    bad_llm = {
        "version": 1,
        "items": [
            {
                "persona": "persona-a",
                "reflection": 1,
                "add": [],
                "supersede": [],
            }
        ],
    }
    notifier = MagicMock()

    for _ in range(4):
        ok, err = apply_from_payloads(
            collect,
            bad_llm,
            memory_dir=memory_dir,
            state_file=state_file,
            now=NOW,
            failure_threshold=3,
            on_failure=notifier,
        )
        assert ok is False
        assert err is None

    state = load_reflect_state(state_file)
    assert state["persona-a"]["failures"] == 4
    assert state["persona-a"]["last_ts"] is None
    notifier.assert_called_once()
    args = notifier.call_args[0]
    assert args[0] == "persona-a"
    assert args[1] == 3
    assert isinstance(args[2], str)


def test_apply_dry_run_writes_nothing(tmp_path: Path) -> None:
    memory_dir, state_file = _memory_layout(tmp_path)
    persona_dir = memory_dir / "persona-a"
    _write_episodes(persona_dir, [_episode(T3)])
    collect = _valid_collect()
    llm = _valid_llm()

    ok, err = apply_from_payloads(
        collect,
        llm,
        memory_dir=memory_dir,
        state_file=state_file,
        now=NOW,
        dry_run=True,
    )

    assert ok is True
    assert err is None
    assert not (persona_dir / "semantic.jsonl").exists()
    assert not state_file.exists()


def test_apply_persona_set_mismatch_returns_error(tmp_path: Path) -> None:
    memory_dir, state_file = _memory_layout(tmp_path)
    persona_dir = memory_dir / "persona-a"
    _write_episodes(persona_dir, [_episode(T3)])
    collect = _valid_collect()
    llm = {"version": 1, "items": [{"persona": "other", "reflection": "", "add": [], "supersede": []}]}

    ok, err = apply_from_payloads(
        collect,
        llm,
        memory_dir=memory_dir,
        state_file=state_file,
        now=NOW,
    )

    assert ok is False
    assert err is not None
    assert "persona set mismatch" in err
    assert not (persona_dir / "semantic.jsonl").exists()
    assert not state_file.exists()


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


def test_apply_sets_last_ts_to_latest_instant_across_offsets(tmp_path: Path) -> None:
    """Issue #9381 / #9386: last_ts advances to the latest instant, not the largest string."""
    memory_dir, state_file = _memory_layout(tmp_path)
    (memory_dir / "persona-a").mkdir()
    latest = _episode("2026-12-09T11:00:00+00:00", "c")
    collect = {
        "version": 1,
        "items": [
            {
                "persona": "persona-a",
                "episodes": [
                    _row(_episode("2026-12-09T18:00:00+09:00", "a")),
                    _row(_episode("2026-12-09T19:30:00+09:00", "b")),
                    _row(latest),
                ],
                "active": [],
            }
        ],
    }

    ok, err = apply_from_payloads(
        collect, _valid_llm(), memory_dir=memory_dir, state_file=state_file, now=NOW
    )

    assert ok is True and err is None
    state = load_reflect_state(state_file)
    assert parse_timestamp(state["persona-a"]["last_ts"]) == latest.ts
    assert state["persona-a"]["last_keys"] == [_episode_dedupe_key(latest)]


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


def test_collect_same_instant_after_apply_is_neither_lost_nor_repeated(
    tmp_path: Path,
) -> None:
    """Issue #9381: episodes at the same instant dedupe via last_keys after apply."""
    memory_dir, state_file = _memory_layout(tmp_path)
    persona_dir = memory_dir / "persona-a"
    persona_dir.mkdir()
    first = _episode("2026-12-09T17:36:00+09:00", "first")
    second = _episode("2026-12-09T17:36:00+09:00", "second")
    _write_episodes(persona_dir, [first])
    collect1 = {
        "version": 1,
        "items": [
            {
                "persona": "persona-a",
                "episodes": [_row(first)],
                "active": [],
            }
        ],
    }
    ok, err = apply_from_payloads(
        collect1,
        _valid_llm(),
        memory_dir=memory_dir,
        state_file=state_file,
        now=NOW,
    )
    assert ok is True and err is None

    _write_episodes(persona_dir, [first, second])
    state = load_reflect_state(state_file)
    collected = collect_new_episodes(
        persona_dir,
        state["persona-a"]["last_ts"],
        seen_keys=state["persona-a"]["last_keys"],
    )
    assert [e.content for e in collected] == ["second"]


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


def test_apply_from_payloads_with_commit_disabled_schedules_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #9218: commit_debounce_sec=None writes state and semantic without commits."""
    work = _setup_git_sink(tmp_path, monkeypatch)
    memory_dir, state_file = _git_memory_layout(work)
    persona_dir = memory_dir / "persona-a"
    persona_dir.mkdir(parents=True, exist_ok=True)
    collect = _valid_collect()
    llm = _valid_llm()
    before = _count(work)
    ok, err = apply_from_payloads(
        collect,
        llm,
        memory_dir=memory_dir,
        state_file=state_file,
        now=NOW,
        dry_run=False,
        commit_debounce_sec=None,
    )
    assert ok is True and err is None
    assert state_file.is_file()
    assert (persona_dir / "semantic.jsonl").is_file()
    assert flush_memory_commits() == 0
    assert _count(work) == before


def test_apply_from_payloads_commits_semantic_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #8864: reflection updates semantic.jsonl into git after flush."""
    work = _setup_git_sink(tmp_path, monkeypatch)
    memory_dir, state_file = _git_memory_layout(work)
    persona_dir = memory_dir / "persona-a"
    persona_dir.mkdir(parents=True, exist_ok=True)
    collect = _valid_collect()
    llm = _valid_llm()
    before = _count(work)
    ok, err = apply_from_payloads(
        collect,
        llm,
        memory_dir=memory_dir,
        state_file=state_file,
        now=NOW,
        dry_run=False,
    )
    assert ok is True and err is None
    assert _count(work) == before
    assert flush_memory_commits() >= 2
    assert (persona_dir / "semantic.jsonl").exists()
    subjects = _subjects(work, _count(work) - before)
    assert "mltgnt(memory): persona-a remember" in subjects
    assert "mltgnt(memory): reflect-state reflect" in subjects
    assert _git(work, "status", "--porcelain").strip() == ""

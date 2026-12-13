"""Tests for memory_reflect scheduler action (Issue #9562)."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.memory._format import (
    MemoryEntry,
    entry_to_json,
    parse_timestamp,
    write_store_marker,
)
from mltgnt.memory import reflection as reflection_rules
from mltgnt.memory.reflect_job import load_reflect_state
from mltgnt.memory.semantic import SemanticStore
from mltgnt.scheduler.actions.reflect import run_reflect_action
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.outcome import Outcome

NOW = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


def _job(**action_args: object) -> ScheduleJob:
    return ScheduleJob.from_dict(
        {
            "id": "reflect-job",
            "mode": "scheduled",
            "action": "memory_reflect",
            "notify": "silent",
            "every_day_at": "10:00",
            "action_args": dict(action_args),
        }
    )


def _episode(ts: str, content: str) -> MemoryEntry:
    return MemoryEntry(ts=parse_timestamp(ts), role="user", content=content, source="chat")


def _write_persona(memory_dir: Path, stem: str, entries: list[MemoryEntry]) -> None:
    persona_dir = memory_dir / stem
    persona_dir.mkdir(parents=True, exist_ok=True)
    write_store_marker(memory_dir)
    text = "".join(entry_to_json(e) + "\n" for e in entries)
    (persona_dir / "episodes.jsonl").write_text(text, encoding="utf-8")


def _valid_reply() -> str:
    return json.dumps({"reflection": "ok", "add": [], "supersede": []})


def _adds_reply(n: int, *, prefix: str = "mem") -> str:
    adds = [
        {"kind": "fact", "content": f"{prefix}-{i}", "subject": "user"}
        for i in range(n)
    ]
    return json.dumps({"reflection": "", "add": adds, "supersede": []})


def _layout(tmp_path: Path) -> tuple[Path, Path]:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    write_store_marker(memory_dir)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "jobs").mkdir()
    return memory_dir, repo


def test_enqueues_one_job_per_persona(tmp_path: Path) -> None:
    memory_dir, repo = _layout(tmp_path)
    unique = {
        "alpha": "alpha-only-body",
        "beta": "beta-only-body",
        "gamma": "gamma-only-body",
    }
    for stem, body in unique.items():
        _write_persona(memory_dir, stem, [_episode("2026-01-01T10:00:00+09:00", body)])

    calls: list[tuple[str, str]] = []

    def fake_enqueue(prompt: str, *_a, persona_name: str | None = None, **_k) -> Outcome:
        calls.append((persona_name or "", prompt))
        return Outcome.ok(_valid_reply())

    result = run_reflect_action(
        _job(),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=fake_enqueue,
    )

    assert result.outcome == "ok"
    assert len(calls) == 3
    for stem, body in unique.items():
        matching = [p for name, p in calls if name == stem]
        assert len(matching) == 1
        assert body in matching[0]
        assert all(other not in matching[0] for other in unique if other != stem)


def test_state_less_persona_continues_next_run(tmp_path: Path) -> None:
    memory_dir, repo = _layout(tmp_path)
    bodies = [f"episode-{i}-" + "z" * 70 for i in range(5)]
    entries = [
        _episode(f"2026-01-01T10:{i:02d}:00+09:00", body)
        for i, body in enumerate(bodies)
    ]
    _write_persona(memory_dir, "solo", entries)
    prompts: list[str] = []

    def fake_enqueue(prompt: str, *_a, **_k) -> Outcome:
        prompts.append(prompt)
        return Outcome.ok(_valid_reply())

    for _ in range(2):
        run_reflect_action(
            _job(max_chars=100),
            memory_dir=memory_dir,
            persona_dir=tmp_path / "agents",
            repo_root=repo,
            commit_debounce_sec=None,
            now=NOW,
            enqueue=fake_enqueue,
        )

    assert len(prompts) == 2
    assert bodies[0] in prompts[0]
    assert all(b not in prompts[0] for b in bodies[1:])
    assert bodies[1] in prompts[1]
    assert all(b not in prompts[1] for b in bodies[:1] + bodies[2:])
    state = load_reflect_state(memory_dir / ".reflect-state.json")
    assert state["solo"]["failures"] == 0
    assert parse_timestamp(state["solo"]["last_ts"]) == entries[1].ts


def test_invalid_reply_retries_once_then_fails(tmp_path: Path) -> None:
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "p1", [_episode("2026-01-01T10:00:00+09:00", "hi")])
    attempts: list[bool] = []

    def fake_enqueue(_prompt: str, *_a, **_k) -> Outcome:
        attempts.append(True)
        if len(attempts) == 1:
            bad = json.dumps(
                {
                    "reflection": "",
                    "add": [{"kind": "nope", "content": "x", "subject": "user"}],
                    "supersede": [],
                }
            )
            return Outcome.ok(bad)
        return Outcome.ok(
            json.dumps(
                {
                    "reflection": "",
                    "add": [{"kind": "nope", "content": "y", "subject": "user"}],
                    "supersede": [],
                }
            )
        )

    result = run_reflect_action(
        _job(),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=fake_enqueue,
    )

    assert result.outcome == "ok"
    assert len(attempts) == 2
    state = load_reflect_state(memory_dir / ".reflect-state.json")
    assert state["p1"]["failures"] == 1
    assert state["p1"]["last_ts"] is None


def test_failed_job_counts_as_failure(tmp_path: Path) -> None:
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "p1", [_episode("2026-01-01T10:00:00+09:00", "hi")])

    def fake_enqueue(_prompt: str, *_a, **_k) -> Outcome:
        return Outcome.failed("TIMEOUT", "boom")

    result = run_reflect_action(
        _job(),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=fake_enqueue,
    )

    assert result.outcome == "ok"
    state = load_reflect_state(memory_dir / ".reflect-state.json")
    assert state["p1"]["failures"] == 1
    assert state["p1"]["last_ts"] is None


def test_one_failure_does_not_stop_others(tmp_path: Path) -> None:
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "bad", [_episode("2026-01-01T10:00:00+09:00", "bad")])
    _write_persona(memory_dir, "good", [_episode("2026-01-01T10:00:00+09:00", "good")])

    def fake_enqueue(_prompt: str, *_a, persona_name: str | None = None, **_k) -> Outcome:
        if persona_name == "bad":
            return Outcome.failed("TIMEOUT", "nope")
        return Outcome.ok(_valid_reply())

    result = run_reflect_action(
        _job(),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=fake_enqueue,
    )

    assert result.outcome == "ok"
    assert "applied 1" in result.body
    state = load_reflect_state(memory_dir / ".reflect-state.json")
    assert state["bad"]["failures"] == 1
    assert state["good"]["failures"] == 0
    assert state["good"]["last_ts"] is not None


def test_threshold_fails_job_with_reason(tmp_path: Path) -> None:
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "p1", [_episode("2026-01-01T10:00:00+09:00", "hi")])
    save = memory_dir / ".reflect-state.json"
    save.write_text(
        json.dumps({"p1": {"last_ts": None, "last_keys": [], "failures": 2}}),
        encoding="utf-8",
    )

    def fake_enqueue(_prompt: str, *_a, **_k) -> Outcome:
        return Outcome.failed("TIMEOUT", "again")

    result = run_reflect_action(
        _job(failure_threshold=3),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=fake_enqueue,
    )

    assert result.outcome == "failed"
    assert result.code == "REFLECT_FAILED"
    assert "p1: TIMEOUT" in result.detail


def test_success_resets_failures(tmp_path: Path) -> None:
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "p1", [_episode("2026-01-01T10:00:00+09:00", "hi")])
    save = memory_dir / ".reflect-state.json"
    save.write_text(
        json.dumps({"p1": {"last_ts": None, "last_keys": [], "failures": 2}}),
        encoding="utf-8",
    )

    result = run_reflect_action(
        _job(),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=lambda *_a, **_k: Outcome.ok(_valid_reply()),
    )

    assert result.outcome == "ok"
    state = load_reflect_state(save)
    assert state["p1"]["failures"] == 0


def test_personas_and_exclude_filter_targets(tmp_path: Path) -> None:
    memory_dir, repo = _layout(tmp_path)
    for stem in ("a", "b", "c"):
        _write_persona(memory_dir, stem, [_episode("2026-01-01T10:00:00+09:00", stem)])
    seen: list[str] = []

    def fake_enqueue(_prompt: str, *_a, persona_name: str | None = None, **_k) -> Outcome:
        seen.append(persona_name or "")
        return Outcome.ok(_valid_reply())

    run_reflect_action(
        _job(personas=["a", "b"], exclude=["b"]),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=fake_enqueue,
    )

    assert seen == ["a"]


def test_unknown_arg_fails_before_enqueue(tmp_path: Path) -> None:
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "p1", [_episode("2026-01-01T10:00:00+09:00", "x")])
    calls = 0

    def fake_enqueue(*_a, **_k) -> Outcome:
        nonlocal calls
        calls += 1
        return Outcome.ok(_valid_reply())

    result = run_reflect_action(
        _job(unknown_key=True),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=fake_enqueue,
    )

    assert result.outcome == "failed"
    assert "unknown_key" in result.detail
    assert calls == 0


def test_does_not_call_llm_in_process(tmp_path: Path) -> None:
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "p1", [_episode("2026-01-01T10:00:00+09:00", "x")])

    with patch(
        "mltgnt.bridges.llm_adapter.call_llm",
        side_effect=AssertionError("call_llm must not run"),
    ):
        result = run_reflect_action(
            _job(),
            memory_dir=memory_dir,
            persona_dir=tmp_path / "agents",
            repo_root=repo,
            commit_debounce_sec=None,
            now=NOW,
            enqueue=lambda *_a, **_k: Outcome.ok(_valid_reply()),
        )

    assert result.outcome == "ok"


def test_over_limit_asks_once_to_choose_again(tmp_path: Path) -> None:
    """Issue #9873 AC1: over-limit first reply triggers one retry that succeeds."""
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "picker", [_episode("2026-01-01T10:00:00+09:00", "ep")])
    prompts: list[str] = []
    call = 0

    def fake_enqueue(prompt: str, *_a, **_k) -> Outcome:
        nonlocal call
        call += 1
        prompts.append(prompt)
        if call == 1:
            return Outcome.ok(_adds_reply(12))
        return Outcome.ok(_adds_reply(5))

    result = run_reflect_action(
        _job(),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=fake_enqueue,
    )

    assert result.outcome == "ok"
    assert call == 2
    assert "truncated" not in result.body
    violation_part = prompts[1].split("Previous reply violated", 1)[1]
    assert "12" in violation_part
    assert "5" in violation_part
    store = SemanticStore(memory_dir / "picker" / "semantic.jsonl", persona_stem="picker")
    assert len(store.active()) == 5
    audit = json.loads((repo / "jobs" / "audit.jsonl").read_text(encoding="utf-8").strip())
    assert audit["outcome"] == "applied"
    assert audit["truncated"] == 0
    state = load_reflect_state(memory_dir / ".reflect-state.json")
    assert state["picker"]["failures"] == 0
    assert state["picker"]["last_ts"] is not None


def test_still_over_limit_after_retry_truncates(tmp_path: Path) -> None:
    """Issue #9873 AC3: second reply still over limit applies head slice and succeeds."""
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "heavy", [_episode("2026-01-01T10:00:00+09:00", "ep")])
    call = 0

    def fake_enqueue(_prompt: str, *_a, **_k) -> Outcome:
        nonlocal call
        call += 1
        if call == 1:
            return Outcome.ok(_adds_reply(12, prefix="drop"))
        return Outcome.ok(_adds_reply(7, prefix="keep"))

    result = run_reflect_action(
        _job(),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=fake_enqueue,
    )

    assert result.outcome == "ok"
    assert call == 2
    assert "truncated: heavy: 2" in result.body
    store = SemanticStore(memory_dir / "heavy" / "semantic.jsonl", persona_stem="heavy")
    assert [e.content for e in store.active()] == [f"keep-{i}" for i in range(5)]
    audit = json.loads((repo / "jobs" / "audit.jsonl").read_text(encoding="utf-8").strip())
    assert audit["outcome"] == "applied"
    assert audit["truncated"] == 2
    state = load_reflect_state(memory_dir / ".reflect-state.json")
    assert state["heavy"]["failures"] == 0
    assert state["heavy"]["last_ts"] is not None


def test_prompt_and_check_share_the_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #9873 AC4: prompt and limit checks read the same MAX_ADDS."""
    monkeypatch.setattr(reflection_rules, "MAX_ADDS", 7)
    memory_dir, repo = _layout(tmp_path)
    body = "episode-body-without-seven"
    assert "7" not in body
    _write_persona(memory_dir, "lim", [_episode("2026-01-01T10:00:00+09:00", body)])
    prompts: list[str] = []
    call = 0

    def fake_enqueue(prompt: str, *_a, **_k) -> Outcome:
        nonlocal call
        call += 1
        prompts.append(prompt)
        return Outcome.ok(_adds_reply(8, prefix="eight"))

    result = run_reflect_action(
        _job(),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=fake_enqueue,
    )

    assert result.outcome == "ok"
    assert call == 2
    assert "at most 7 items" in prompts[0]
    episode_block = prompts[0].split("Recent episodes (oldest first):\n", 1)[1]
    episode_block = episode_block.split("\n\nCurrently active", 1)[0]
    assert body in episode_block
    assert "7" not in episode_block
    store = SemanticStore(memory_dir / "lim" / "semantic.jsonl", persona_stem="lim")
    assert len(store.active()) == 7
    audit = json.loads((repo / "jobs" / "audit.jsonl").read_text(encoding="utf-8").strip())
    assert audit["truncated"] == 1


def test_writes_audit_line_per_persona(tmp_path: Path) -> None:
    memory_dir, repo = _layout(tmp_path)
    for stem in ("a", "b", "c"):
        _write_persona(memory_dir, stem, [_episode("2026-01-01T10:00:00+09:00", stem)])

    run_reflect_action(
        _job(),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=lambda *_a, **_k: Outcome.ok(_valid_reply()),
    )

    audit = repo / "jobs" / "audit.jsonl"
    lines = audit.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    kinds = {json.loads(line)["kind"] for line in lines}
    assert kinds == {"memory_reflect"}

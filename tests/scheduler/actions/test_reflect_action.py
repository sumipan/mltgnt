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
from mltgnt.memory.core_render import mandatory_bytes
from mltgnt.memory.reflect_job import load_reflect_state
from mltgnt.memory.reflection import ReflectionAdd, ReflectionResult, check_reflection
from mltgnt.memory.semantic import SemanticEntry, SemanticStore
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


def _caveat_content_for_line_bytes(target: int, *, prefix: str = "c") -> str:
    content = prefix
    while True:
        probe = SemanticEntry(
            id="probe",
            ts=NOW,
            kind="caveat",
            content=content,
            subject="user",
            source="s",
        )
        size = mandatory_bytes([probe])
        if size == target:
            return content
        if size > target:
            content = content[:-1]
            continue
        content += "x"


def _projected_mandatory_after_reply(
    active: list,
    *,
    add_caveats: list[str] | None = None,
    supersede: list[str] | None = None,
) -> int:
    kept = [e for e in active if e.id not in set(supersede or ())]
    probes = [
        SemanticEntry(
            id="",
            ts=NOW,
            kind="caveat",
            content=text,
            subject="user",
            source="probe",
        )
        for text in add_caveats or ()
    ]
    return mandatory_bytes([*kept, *probes])


def _caveat_content_for_total_bytes(
    active: list,
    target_total: int,
    *,
    prefix: str = "k",
) -> str:
    content = prefix
    while True:
        probe = SemanticEntry(
            id="",
            ts=NOW,
            kind="caveat",
            content=content,
            subject="user",
            source="probe",
        )
        total = mandatory_bytes([*active, probe])
        if total == target_total:
            return content
        if total > target_total:
            content = content[:-1]
            continue
        content += "x"


def _seed_caveats(
    store: SemanticStore,
    contents: list[str],
) -> list[str]:
    ids: list[str] = []
    for text in contents:
        ids.append(store.append("caveat", text, "user", "seed", ts=NOW).id)
    return ids


def _reflect_reply(
    *,
    add: list[dict[str, object]] | None = None,
    supersede: list[str] | None = None,
    procedure_notes: list[str] | None = None,
) -> str:
    body: dict[str, object] = {"reflection": "", "add": add or [], "supersede": supersede or []}
    if procedure_notes is not None:
        body["procedure_notes"] = procedure_notes
    return json.dumps(body)


def test_mandatory_budget_retry_fits_after_supersede(tmp_path: Path) -> None:
    """Issue #10147 AC1: budget violation triggers one retry that can supersede."""
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "picker", [_episode("2026-01-01T10:00:00+09:00", "ep")])
    store = SemanticStore(memory_dir / "picker" / "semantic.jsonl", persona_stem="picker")
    seed_content = _caveat_content_for_line_bytes(900)
    seed_ids = _seed_caveats(store, [seed_content])
    assert mandatory_bytes(store.active()) == 900
    added = _caveat_content_for_line_bytes(200, prefix="n")
    before_active = list(store.active())
    projected = _projected_mandatory_after_reply(before_active, add_caveats=[added])
    assert projected > reflection_rules.MANDATORY_BUDGET_BYTES
    prompts: list[str] = []
    call = 0

    def fake_enqueue(prompt: str, *_a, **_k) -> Outcome:
        nonlocal call
        call += 1
        prompts.append(prompt)
        if call == 1:
            return Outcome.ok(_reflect_reply(add=[{"kind": "caveat", "content": added, "subject": "user"}]))
        return Outcome.ok(
            _reflect_reply(
                add=[{"kind": "caveat", "content": added, "subject": "user"}],
                supersede=[seed_ids[0]],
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
    assert call == 2
    assert "1024" in prompts[0]
    assert "900" in prompts[0]
    retry = prompts[1]
    assert "1024" in retry
    violation = retry.split("Previous reply violated", 1)[1]
    assert str(projected) in violation
    store = SemanticStore(memory_dir / "picker" / "semantic.jsonl", persona_stem="picker")
    active_caveats = [e for e in store.active() if e.kind == "caveat"]
    assert len(active_caveats) == 1
    assert active_caveats[0].content == added
    assert mandatory_bytes(store.active()) <= reflection_rules.MANDATORY_BUDGET_BYTES
    audit = json.loads((repo / "jobs" / "audit.jsonl").read_text(encoding="utf-8").strip())
    assert audit["outcome"] == "applied"
    assert audit["over_budget"] is False
    assert audit["mandatory_bytes"] == mandatory_bytes(store.active())
    state = load_reflect_state(memory_dir / ".reflect-state.json")
    assert state["picker"]["failures"] == 0
    assert state["picker"]["last_ts"] is not None


def test_still_over_mandatory_budget_after_retry_applies(tmp_path: Path) -> None:
    """Issue #10147 AC2: retry still over budget applies and records over_budget."""
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "heavy", [_episode("2026-01-01T10:00:00+09:00", "ep")])
    store = SemanticStore(memory_dir / "heavy" / "semantic.jsonl", persona_stem="heavy")
    seed_content = _caveat_content_for_line_bytes(900)
    _seed_caveats(store, [seed_content])
    big = _caveat_content_for_line_bytes(200, prefix="b")
    call = 0

    def fake_enqueue(_prompt: str, *_a, **_k) -> Outcome:
        nonlocal call
        call += 1
        reply = _reflect_reply(add=[{"kind": "caveat", "content": big, "subject": "user"}])
        return Outcome.ok(reply)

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
    store = SemanticStore(memory_dir / "heavy" / "semantic.jsonl", persona_stem="heavy")
    mb = mandatory_bytes(store.active())
    assert mb > reflection_rules.MANDATORY_BUDGET_BYTES
    assert f"over budget: heavy: {mb} bytes" in result.body
    audit = json.loads((repo / "jobs" / "audit.jsonl").read_text(encoding="utf-8").strip())
    assert audit["outcome"] == "applied"
    assert audit["mandatory_bytes"] == mb
    assert audit["over_budget"] is True
    state = load_reflect_state(memory_dir / ".reflect-state.json")
    assert state["heavy"]["failures"] == 0
    assert state["heavy"]["last_ts"] is not None


def test_over_mandatory_budget_without_add_triggers_retry(tmp_path: Path) -> None:
    """Issue #10147 AC3: existing mandatory over budget prompts close even without adds."""
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "tight", [_episode("2026-01-01T10:00:00+09:00", "ep")])
    store = SemanticStore(memory_dir / "tight" / "semantic.jsonl", persona_stem="tight")
    over = _caveat_content_for_line_bytes(reflection_rules.MANDATORY_BUDGET_BYTES + 40)
    _seed_caveats(store, [over])
    mb = mandatory_bytes(store.active())
    prompts: list[str] = []
    call = 0

    def fake_enqueue(prompt: str, *_a, **_k) -> Outcome:
        nonlocal call
        call += 1
        prompts.append(prompt)
        return Outcome.ok(
            _reflect_reply(
                add=[{"kind": "fact", "content": "still relevant", "subject": "user"}]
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
    assert call == 2
    assert str(mb) in prompts[0]
    violation = prompts[1].split("Previous reply violated", 1)[1]
    assert "budget:" in violation
    assert str(mb) in violation


def test_prompt_and_check_share_mandatory_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #10147 AC4: prompt and check read the same mandatory budget constant."""
    monkeypatch.setattr(reflection_rules, "MANDATORY_BUDGET_BYTES", 512)
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "lim", [_episode("2026-01-01T10:00:00+09:00", "ep")])
    store = SemanticStore(memory_dir / "lim" / "semantic.jsonl", persona_stem="lim")
    seed = _caveat_content_for_line_bytes(400)
    _seed_caveats(store, [seed])
    active = list(store.active())
    over_add = _caveat_content_for_total_bytes(active, 513, prefix="o")
    ok_add = _caveat_content_for_total_bytes(active, 512, prefix="k")
    over_result = ReflectionResult(
        reflection="",
        add=(ReflectionAdd(kind="caveat", content=over_add, subject="user"),),
    )
    ok_result = ReflectionResult(
        reflection="",
        add=(ReflectionAdd(kind="caveat", content=ok_add, subject="user"),),
    )
    assert check_reflection(over_result, active=list(store.active())) != []
    assert check_reflection(ok_result, active=list(store.active())) == []
    prompts: list[str] = []
    call = 0

    def fake_enqueue(prompt: str, *_a, **_k) -> Outcome:
        nonlocal call
        call += 1
        prompts.append(prompt)
        content = over_add if call == 1 else ok_add
        return Outcome.ok(
            _reflect_reply(add=[{"kind": "caveat", "content": content, "subject": "user"}])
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
    assert call == 2
    assert "512" in prompts[0]

    ok_dir = tmp_path / "fits"
    ok_dir.mkdir()
    ok_memory_dir, ok_repo = _layout(ok_dir)
    _write_persona(ok_memory_dir, "lim", [_episode("2026-01-01T10:00:00+09:00", "ep")])
    ok_store = SemanticStore(ok_memory_dir / "lim" / "semantic.jsonl", persona_stem="lim")
    _seed_caveats(ok_store, [seed])
    ok_calls = 0

    def fake_enqueue_fits(_prompt: str, *_a, **_k) -> Outcome:
        nonlocal ok_calls
        ok_calls += 1
        return Outcome.ok(
            _reflect_reply(add=[{"kind": "caveat", "content": ok_add, "subject": "user"}])
        )

    ok_run = run_reflect_action(
        _job(),
        memory_dir=ok_memory_dir,
        persona_dir=ok_dir / "agents",
        repo_root=ok_repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=fake_enqueue_fits,
    )

    assert ok_run.outcome == "ok"
    assert ok_calls == 1
    ok_store = SemanticStore(ok_memory_dir / "lim" / "semantic.jsonl", persona_stem="lim")
    assert mandatory_bytes(ok_store.active()) == 512


def test_applied_procedure_notes_land_in_audit_and_summary(tmp_path: Path) -> None:
    """Issue #10153 AC1: procedure note counts, bodies, and audit stay in sync."""
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "runbook", [_episode("2026-01-01T10:00:00+09:00", "ep")])
    notes = ["do not rerun CI during m1", "line one\nline two"]
    result = run_reflect_action(
        _job(),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=repo,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=lambda *_a, **_k: Outcome.ok(
            _reflect_reply(
                add=[{"kind": "fact", "content": "ops fact", "subject": "user"}],
                procedure_notes=notes,
            )
        ),
    )

    assert result.outcome == "ok"
    assert "procedure notes: runbook: 2" in result.body
    assert "- runbook: do not rerun CI during m1" in result.body
    assert "- runbook: line one line two" in result.body
    count_pos = result.body.index("procedure notes: runbook: 2")
    first_detail = result.body.index("- runbook: do not rerun CI during m1")
    second_detail = result.body.index("- runbook: line one line two")
    assert count_pos < first_detail < second_detail
    audit = json.loads((repo / "jobs" / "audit.jsonl").read_text(encoding="utf-8").strip())
    assert audit["procedure_notes"] == notes


def test_summary_omits_procedure_note_details_when_none_applied(tmp_path: Path) -> None:
    """Issue #10153 AC2: success summary omits procedure note lines when none apply."""
    memory_dir, repo = _layout(tmp_path)
    _write_persona(memory_dir, "solo", [_episode("2026-01-01T10:00:00+09:00", "ep")])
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
    assert result.body == "applied 1, no new episodes 0"
    assert "procedure notes:" not in result.body
    assert "- solo:" not in result.body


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

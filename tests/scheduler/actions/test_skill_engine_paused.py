"""chain_every_run skill jobs skip enqueue when the engine is quota-paused (Issue #10482)."""
from __future__ import annotations

from datetime import datetime, UTC
from pathlib import Path

from mltgnt.scheduler.actions.skill import run_skill
from mltgnt.scheduler.models import ScheduleJob
from tests.scheduler.actions.skill_helpers import _make_persona, _make_skill_meta
from ghdag.quota import QuotaGate

_OBSERVED_AT_UTC = datetime(2025, 6, 15, 12, 0, 0, tzinfo=UTC)
_RESUME_AT_UTC = datetime(2099, 12, 31, 23, 59, 59, tzinfo=UTC)


def _pause_claude(repo_root: Path) -> None:
    jobs = repo_root / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    gate = QuotaGate(jobs / "quota-gate.json")
    gate.report(
        engine="claude",
        status="paused",
        observed_at=_OBSERVED_AT_UTC,
        resume_at=_RESUME_AT_UTC,
        reason="budget",
    )


def _exec_jsonl_task_lines(repo_root: Path) -> int:
    path = repo_root / "jobs" / "exec.jsonl"
    if not path.is_file():
        return 0
    return sum(
        1
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )


def _llm_skill_job(**overrides: object) -> ScheduleJob:
    base: dict = {
        "id": "skill_job",
        "mode": "scheduled",
        "action": "skill",
        "notify": "silent",
        "every_day_at": "10:00",
        "timeout_seconds": 1,
        "action_args": {
            "skill": "test-skill",
            "persona": "persona-a",
        },
    }
    base.update(overrides)
    return ScheduleJob.from_dict(base)


def _run_llm_skill(tmp_path: Path, job: ScheduleJob):
    (tmp_path / "jobs").mkdir(parents=True, exist_ok=True)
    persona_dir = _make_persona(tmp_path, engine="claude")
    meta = _make_skill_meta("test-skill", tmp_path)
    return run_skill(
        job,
        persona_dir=persona_dir,
        skill_registry={"test-skill": meta},
        default_tz="Asia/Tokyo",
        repo_root=tmp_path,
    )


def test_chain_every_run_skill_skips_when_engine_paused(tmp_path: Path) -> None:
    """Issue #10482 AC1."""
    _pause_claude(tmp_path)
    job = _llm_skill_job(
        mode="chained",
        depends_on=["upstream"],
        chain_every_run=True,
    )
    outcome = _run_llm_skill(tmp_path, job)
    assert outcome.outcome == "skipped"
    assert outcome.code == "ENGINE_PAUSED"
    assert _exec_jsonl_task_lines(tmp_path) == 0


def test_non_chain_skill_still_queues_when_engine_paused(tmp_path: Path) -> None:
    """Issue #10482 AC2."""
    _pause_claude(tmp_path)
    job = _llm_skill_job(mode="scheduled")
    _run_llm_skill(tmp_path, job)
    assert _exec_jsonl_task_lines(tmp_path) == 1


def test_chain_every_run_skill_queues_when_engine_available(tmp_path: Path) -> None:
    """Issue #10482 AC3."""
    job = _llm_skill_job(
        mode="chained",
        depends_on=["upstream"],
        chain_every_run=True,
    )
    outcome = _run_llm_skill(tmp_path, job)
    assert outcome.code != "ENGINE_PAUSED"
    assert _exec_jsonl_task_lines(tmp_path) == 1

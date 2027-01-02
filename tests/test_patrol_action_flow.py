"""Flow tests for run_patrol_action: usage errors, observation, retry, approvals."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from mltgnt.patrol.rules import PatrolApproval, PostTargetSnapshot
from mltgnt.patrol.state import (
    load_approvals,
    load_state,
    record_approval,
    set_approval_status,
)
from mltgnt.scheduler.actions.patrol import run_patrol_action
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.declarations import DeclaredLine, DeclarationResult
from mltgnt.skill.models import Declaration, SkillMeta
from mltgnt.skill.outcome import Outcome

NOW = datetime(2025, 6, 15, 13, 5, tzinfo=ZoneInfo("UTC"))
JOB_ID = "flow-job"


def _obs(*ids: str) -> str:
    return json.dumps(
        {
            "busy": False,
            "last_user_at": None,
            "candidates": [
                {"id": i, "signature": f"sig-{i}", "urgent": True, "title": i}
                for i in ids
            ],
            "context": {},
        }
    )


def _reply(targets: list[str], body: str = "hello") -> Outcome:
    return Outcome.ok(f"PATROL_TARGETS: {json.dumps(targets)}\n\n{body}")


def _registry(tmp_path: Path) -> dict[str, SkillMeta]:
    def meta(name: str, run: tuple[str, ...], decls: list[Declaration]) -> SkillMeta:
        d = tmp_path / "skills" / name
        d.mkdir(parents=True, exist_ok=True)
        return SkillMeta(
            name=name,
            description="",
            argument_hint="",
            model=None,
            path=d / "SKILL.md",
            run=run,
            declarations=decls,
        )

    return {
        "observe": meta("observe", ("true",), [Declaration(name="OBS", run=("true",))]),
        "speak": meta(
            "speak", (), [Declaration(name="RUN_IT", run=("true",), approval=True)]
        ),
    }


@dataclass
class Harness:
    tmp_path: Path
    registry: dict[str, SkillMeta]
    queues: dict[str, list[Outcome]] = field(
        default_factory=lambda: {"observe": [], "speak": []}
    )
    seen: list[ScheduleJob] = field(default_factory=list)
    order: list[str] = field(default_factory=list)
    posts: list[tuple[str, str | None]] = field(default_factory=list)
    approved: list[str] = field(default_factory=list)
    post_ok: bool = True
    memory: Any = None
    approved_result: DeclarationResult = DeclarationResult(status="done", text="ran")
    action_args: dict[str, Any] = field(default_factory=dict)
    persona: str = ""
    raise_on_post: bool = False
    on_approved: Any = None

    @property
    def state_dir(self) -> Path:
        return self.tmp_path / "state"

    @property
    def audit_path(self) -> Path:
        return self.tmp_path / "audit.jsonl"

    def speak_jobs(self) -> list[ScheduleJob]:
        return [j for j in self.seen if j.action_args["skill"] == "speak"]

    def audit(self) -> list[dict[str, Any]]:
        if not self.audit_path.exists():
            return []
        lines = self.audit_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(x) for x in lines]

    def job(self) -> ScheduleJob:
        args: dict[str, Any] = {
            "observe_skill": "observe",
            "speak_skill": "speak",
            "quiet": {"active_hours": [9, 18]},
            **self.action_args,
        }
        raw: dict[str, Any] = {
            "id": JOB_ID,
            "mode": "interval",
            "interval_minutes": 30,
            "action": "patrol",
            "timezone": "UTC",
            "action_args": args,
        }
        if self.persona:
            raw["persona"] = self.persona
        return ScheduleJob.from_dict(raw, default_timezone="UTC")

    def run(self, *, now: datetime | None = NOW, job: ScheduleJob | None = None) -> Outcome:
        def runner(j: ScheduleJob) -> Outcome:
            skill = j.action_args["skill"]
            self.seen.append(j)
            self.order.append(skill)
            return self.queues[skill].pop(0)

        def post(j: ScheduleJob, text: str, thread: str | None) -> str | None:
            self.order.append("post")
            if self.raise_on_post:
                raise RuntimeError("post down")
            self.posts.append((text, thread))
            return f"space:{len(self.posts)}" if self.post_ok else None

        def run_approved(j: ScheduleJob, line: DeclaredLine, idem: str) -> DeclarationResult:
            self.approved.append(line.declaration.name)
            if self.on_approved:
                self.on_approved()
            return self.approved_result

        return run_patrol_action(
            job or self.job(),
            skill_runner=runner,
            post=post,
            record_memory=self.memory,
            state_dir=self.state_dir,
            audit_path=self.audit_path,
            skill_registry=self.registry,
            default_tz="UTC",
            space_for_job=lambda _: "space",
            run_approved=run_approved,
            now=now,
        )

    def approve(self, *, skill: str = "speak", expires: datetime | None = None,
                status: str = "approved", post_id: str = "space:9") -> None:
        record_approval(
            self.state_dir,
            JOB_ID,
            PatrolApproval(
                approval_id="ab12",
                post_id=post_id,
                thread_id="thr-1",
                space="space",
                skill=skill,
                declaration="RUN_IT",
                payload=None,
                targets=(PostTargetSnapshot(id="t1", signature="s"),),
                created_at=NOW - timedelta(minutes=10),
                expires_at=expires or NOW + timedelta(hours=1),
                status="pending",
            ),
            NOW,
        )
        if status != "pending":
            set_approval_status(self.state_dir, JOB_ID, post_id, status, NOW)


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path, _registry(tmp_path))


# 1. normal flow

def test_normal_run_posts_in_order_and_audits_ok(h: Harness) -> None:
    h.queues["observe"] = [Outcome.ok(_obs("t1"))]
    h.queues["speak"] = [_reply(["t1"])]
    assert h.run().outcome == "ok"
    assert h.order == ["observe", "speak", "post"]
    posts = load_state(h.state_dir, JOB_ID, NOW).posts.posts
    assert [p.post_id for p in posts] == ["space:1"]
    last = h.audit()[-1]
    assert last["reason"] == "ok" and last["selected_target_ids"] == ["t1"]


def test_no_candidates_skips_speak_and_post(h: Harness) -> None:
    h.queues["observe"] = [Outcome.ok(_obs())]
    assert h.run().outcome == "ok"
    assert h.order == ["observe"] and h.posts == []
    assert h.audit()[-1]["allowed"] is False


# 2/3. retry

def test_invalid_reply_is_retried_once_then_posted(h: Harness) -> None:
    h.queues["observe"] = [Outcome.ok(_obs("t1"))]
    h.queues["speak"] = [Outcome.ok("no targets line here"), _reply(["t1"])]
    h.run()
    jobs = h.speak_jobs()
    assert len(jobs) == 2
    retry = jobs[1].upstream_output
    for key in ("PATROL_VIOLATION:", "PATROL_GUIDANCE:", "PATROL_EXAMPLE:"):
        assert key in retry
    assert len(h.posts) == 1
    entry = h.audit()[-1]
    assert entry["reason"] == "ok" and len(entry["violation"]) == 1


def test_cover_all_retry_lists_missing_targets(h: Harness) -> None:
    h.action_args = {"cover_all": True}
    h.queues["observe"] = [Outcome.ok(_obs("t1", "t2"))]
    h.queues["speak"] = [_reply(["t1"]), _reply(["t1", "t2"])]
    h.run()
    retry = h.speak_jobs()[1].upstream_output
    assert "PATROL_VIOLATION: targets_incomplete" in retry
    missing = [x for x in retry.splitlines() if x.startswith("PATROL_MISSING_TARGETS:")]
    assert json.loads(missing[0].split(": ", 1)[1]) == ["t2"]
    assert len(h.posts) == 1


def test_two_invalid_replies_post_nothing(h: Harness) -> None:
    h.queues["observe"] = [Outcome.ok(_obs("t1"))]
    h.queues["speak"] = [Outcome.ok("bad"), Outcome.ok("worse")]
    h.run()
    assert h.posts == [] and len(h.speak_jobs()) == 2
    entry = h.audit()[-1]
    assert entry["reason"] == "reply_invalid" and len(entry["violation"]) == 2


# 4. silent

def test_empty_targets_is_speaker_silent(h: Harness) -> None:
    h.queues["observe"] = [Outcome.ok(_obs("t1"))]
    h.queues["speak"] = [Outcome.ok("PATROL_TARGETS: []")]
    assert h.run().outcome == "ok"
    assert h.posts == []
    assert h.audit()[-1]["reason"] == "speaker_silent"


# 5. observation errors

@pytest.mark.parametrize(
    "observe",
    [
        Outcome.failed("FAILED", "exploded"),
        Outcome.ok("not json {"),
        Outcome.ok(json.dumps({"error": "sensor down"})),
    ],
    ids=["failed_outcome", "invalid_json", "error_field"],
)
def test_observation_errors_are_audited(h: Harness, observe: Outcome) -> None:
    h.queues["observe"] = [observe]
    assert h.run().outcome == "ok"
    assert h.posts == [] and h.order == ["observe"]
    entry = h.audit()[-1]
    assert entry["reason"] == "observation_error" and entry["detail"]


def test_outside_active_hours_skips_observe(h: Harness) -> None:
    night = datetime(2025, 6, 15, 3, 0, tzinfo=ZoneInfo("UTC"))
    assert h.run(now=night).outcome == "ok"
    assert h.order == []
    assert h.audit()[-1]["reason"] == "outside_active_hours"


# 6. approvals

def test_approved_proposal_runs_and_posts_result(h: Harness) -> None:
    h.approve()
    h.queues["observe"] = [Outcome.ok(_obs())]
    h.run()
    assert h.approved == ["RUN_IT"]
    assert h.posts[0][1] == "thr-1" and "ran" in h.posts[0][0]
    assert load_approvals(h.state_dir, JOB_ID, NOW)[0].status == "done"
    assert h.audit()[0]["action"] == "done"


@pytest.mark.parametrize("case", ["no_skill", "no_declaration", "run_failed"])
def test_failed_approvals_are_marked_failed(h: Harness, case: str) -> None:
    if case == "no_skill":
        h.approve(skill="gone")
    else:
        h.approve()
    if case == "no_declaration":
        h.registry["speak"] = replace(h.registry["speak"], declarations=[])
    if case == "run_failed":
        h.approved_result = DeclarationResult(status="failed")
    h.queues["observe"] = [Outcome.ok(_obs())]
    h.run()
    assert (h.approved == []) == (case != "run_failed")
    assert load_approvals(h.state_dir, JOB_ID, NOW)[0].status == "failed"
    assert h.posts and h.posts[0][1] == "thr-1"
    entry = h.audit()[0]
    assert entry["event_type"] == "patrol_approval" and entry["action"] == "failed"


def test_expired_approval_is_audited_and_not_run(h: Harness) -> None:
    h.approve(expires=NOW - timedelta(minutes=1), status="pending")
    h.queues["observe"] = [Outcome.ok(_obs())]
    h.run()
    assert h.approved == []
    assert h.audit()[0]["action"] == "expired"


# 7. usage errors

def _with_args(h: Harness, **extra: Any) -> ScheduleJob:
    job = h.job()
    return replace(job, action_args={**job.action_args, **extra})


def _usage(h: Harness, job: ScheduleJob | None = None, now: datetime | None = NOW) -> None:
    out = h.run(job=job, now=now)
    assert out.outcome == "failed" and out.code == "USAGE_ERROR"
    assert h.order == []


@pytest.mark.parametrize(
    "extra",
    [
        {"observe_skill": ""},
        {"speak_skill": ""},
        {"observe_skill": "nope"},
        {"speak_skill": "nope"},
        {"model": ""},
        {"cover_all": "yes"},
    ],
)
def test_bad_action_args_are_usage_errors(h: Harness, extra: dict[str, Any]) -> None:
    _usage(h, _with_args(h, **extra))


def test_observe_without_run_is_usage_error(h: Harness) -> None:
    h.registry["observe"] = replace(h.registry["observe"], run=())
    _usage(h)


def test_speak_with_run_is_usage_error(h: Harness) -> None:
    h.registry["speak"] = replace(h.registry["speak"], run=("true",))
    _usage(h)


def test_naive_now_is_usage_error(h: Harness) -> None:
    _usage(h, now=datetime(2025, 6, 15, 13, 5))


# 8. post failure and memory

def test_post_failure_returns_post_failed_and_records_nothing(h: Harness) -> None:
    h.post_ok = False
    h.queues["observe"] = [Outcome.ok(_obs("t1"))]
    h.queues["speak"] = [_reply(["t1"])]
    out = h.run()
    assert out.outcome == "failed" and out.code == "POST_FAILED"
    assert load_state(h.state_dir, JOB_ID, NOW).posts.posts == ()


def test_memory_error_does_not_fail_job(h: Harness) -> None:
    calls: list[tuple[Any, ...]] = []

    def boom(*args: Any, **kwargs: Any) -> bool:
        calls.append(args)
        raise RuntimeError("disk")

    h.memory = boom
    h.persona = "sage"
    h.queues["observe"] = [Outcome.ok(_obs("t1"))]
    h.queues["speak"] = [_reply(["t1"])]
    out = h.run()
    assert out.outcome == "ok" and calls and calls[0][0] == "sage"
    assert h.audit()[-1]["reason"] == "ok"
    assert h.speak_jobs()[0].action_args["persona"] == "sage"


# speak failure / approval run safety

def test_speak_failure_first_call_fails_job(h: Harness) -> None:
    h.queues["observe"] = [Outcome.ok(_obs("t1"))]
    h.queues["speak"] = [Outcome.failed("ENGINE_ERROR", "login expired")]
    out = h.run()
    assert out.outcome == "failed" and out.code == "ENGINE_ERROR"
    assert h.posts == [] and len(h.speak_jobs()) == 1
    entry = h.audit()[-1]
    assert entry["reason"] == "speak_error"
    assert entry["detail"] == "ENGINE_ERROR: login expired"


def test_speak_failure_on_retry_fails_job(h: Harness) -> None:
    h.queues["observe"] = [Outcome.ok(_obs("t1"))]
    h.queues["speak"] = [Outcome.ok("bad"), Outcome.failed("ENGINE_ERROR", "login expired")]
    out = h.run()
    assert out.outcome == "failed" and out.code == "ENGINE_ERROR"
    entry = h.audit()[-1]
    assert entry["reason"] == "speak_error" and len(entry["violation"]) == 1


@pytest.mark.parametrize("mode", ["raises", "none"])
def test_post_failure_after_action_does_not_run_again(h: Harness, mode: str) -> None:
    h.approve(status="approved")
    h.queues["observe"] = [Outcome.ok(_obs())] * 2
    if mode == "raises":
        h.raise_on_post = True
    else:
        h.post_ok = False
    h.run()
    assert h.approved == ["RUN_IT"]
    assert load_approvals(h.state_dir, JOB_ID, NOW)[0].status == "done"
    h.raise_on_post = False
    h.post_ok = True
    h.run()
    assert h.approved == ["RUN_IT"]


def test_running_approval_is_not_run_and_reported(h: Harness) -> None:
    h.approve(status="running")
    h.queues["observe"] = [Outcome.ok(_obs())]
    h.run()
    assert h.approved == []
    assert load_approvals(h.state_dir, JOB_ID, NOW)[0].status == "failed"
    assert any("may or may not have run" in t and th == "thr-1" for t, th in h.posts)


def test_approved_action_is_marked_running_while_it_runs(h: Harness) -> None:
    h.approve(status="approved")
    h.queues["observe"] = [Outcome.ok(_obs())]
    seen: list[str] = []
    h.on_approved = lambda: seen.append(
        load_approvals(h.state_dir, JOB_ID, NOW)[0].status
    )
    h.run()
    assert seen == ["running"]
    assert load_approvals(h.state_dir, JOB_ID, NOW)[0].status == "done"

"""Patrol proposal approval via stamps and text replies."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt.media._core.types import MediaReaction
from mltgnt.patrol.asks import patrol_ask_store, patrol_reaction_hook
from mltgnt.patrol.state import ack_reply_result, load_approvals
from mltgnt.scheduler.actions.patrol import run_patrol_action
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.declarations import DeclaredLine, DeclarationResult
from mltgnt.skill.models import Declaration, SkillMeta
from mltgnt.skill.outcome import Outcome

_APPROVAL_KEYS = frozenset(
    {
        "approval_id",
        "post_id",
        "thread_id",
        "space",
        "skill",
        "declaration",
        "payload",
        "targets",
        "created_at",
        "expires_at",
        "status",
    }
)

_OBSERVATION = json.dumps(
    {
        "busy": False,
        "last_user_at": None,
        "candidates": [
            {
                "id": "target-1",
                "signature": "sig-1",
                "urgent": True,
                "title": "Test",
            }
        ],
        "context": {},
    }
)


@dataclass
class FakeMediaClient:
    react_ok: bool = True
    posts: list[tuple[str, str | None]] = field(default_factory=list)
    reacts: list[tuple[str, str]] = field(default_factory=list)
    updates: list[tuple[str, str]] = field(default_factory=list)
    _counter: int = 0

    def post(self, text: str, space: str, thread: str | None) -> str:
        self._counter += 1
        self.posts.append((text, thread))
        return f"{space}:{self._counter}"

    def react(self, message_id: str, name: str) -> bool:
        self.reacts.append((message_id, name))
        return self.react_ok

    def update(self, message_id: str, text: str) -> None:
        self.updates.append((message_id, text))


def _skill_registry(tmp_path: Path) -> dict[str, SkillMeta]:
    observe_dir = tmp_path / "skills" / "observe"
    speak_dir = tmp_path / "skills" / "speak"
    observe_dir.mkdir(parents=True)
    speak_dir.mkdir(parents=True)
    decl = Declaration(name="RUN_IT", run=("true",), approval=True)
    return {
        "observe": SkillMeta(
            name="observe",
            description="",
            argument_hint="",
            model=None,
            path=observe_dir / "SKILL.md",
            run=("true",),
            declarations=[Declaration(name="OBS", run=("true",))],
        ),
        "speak": SkillMeta(
            name="speak",
            description="",
            argument_hint="",
            model=None,
            path=speak_dir / "SKILL.md",
            run=(),
            declarations=[decl],
        ),
    }


def _patrol_job() -> ScheduleJob:
    return ScheduleJob.from_dict(
        {
            "id": "patrol-job",
            "mode": "interval",
            "interval_minutes": 30,
            "action": "patrol",
            "timezone": "UTC",
            "action_args": {
                "observe_skill": "observe",
                "speak_skill": "speak",
            },
        },
        default_timezone="UTC",
    )


def _speak_outcome(skill_dir: Path) -> Outcome:
    decl = Declaration(name="RUN_IT", run=("true",), approval=True)
    line = DeclaredLine(
        skill="speak",
        skill_dir=skill_dir,
        declaration=decl,
        payload=None,
        raw="",
    )
    body = 'PATROL_TARGETS: ["target-1"]\n\nPatrol body text'
    return Outcome.ok(body, declarations=(line,))


def _run_patrol(
    tmp_path: Path,
    *,
    client: FakeMediaClient | None,
    now: datetime,
    registry: dict[str, SkillMeta],
    run_approved_calls: list[tuple[str, str]],
    with_ask_store: bool = True,
) -> FakeMediaClient:
    if client is None:
        client = FakeMediaClient()
    state_dir = tmp_path / "state"
    audit_path = tmp_path / "audit.jsonl"
    ask_store = patrol_ask_store(state_dir) if with_ask_store else None
    speak_dir = registry["speak"].path.parent

    def skill_runner(job: ScheduleJob) -> Outcome:
        skill = job.action_args.get("skill")
        if skill == "observe":
            return Outcome.ok(_OBSERVATION)
        if skill == "speak":
            return _speak_outcome(speak_dir)
        return Outcome.failed("FAILED", "unexpected skill")

    def post_fn(job: ScheduleJob, text: str, thread: str | None) -> str | None:
        space = job.action_args.get("space") or "general"
        return client.post(text, space, thread)

    def run_approved(
        job: ScheduleJob, line: DeclaredLine, idem: str
    ) -> DeclarationResult:
        run_approved_calls.append((line.declaration.name, idem))
        return DeclarationResult(status="done", text="completed")

    job = _patrol_job()
    run_patrol_action(
        job,
        skill_runner=skill_runner,
        post=post_fn,
        record_memory=None,
        state_dir=state_dir,
        audit_path=audit_path,
        skill_registry=registry,
        default_tz="UTC",
        space_for_job=lambda _: "general",
        run_approved=run_approved,
        now=now,
        ask_client=client if with_ask_store else None,
        ask_store=ask_store,
    )
    return client


@pytest.fixture
def patrol_now() -> datetime:
    return datetime(2025, 6, 15, 13, 5, tzinfo=ZoneInfo("UTC"))


@pytest.fixture
def registry(tmp_path: Path) -> dict[str, SkillMeta]:
    return _skill_registry(tmp_path)


def _latest_approval(tmp_path: Path, now: datetime) -> tuple[str, str, str]:
    approvals = load_approvals(tmp_path / "state", "patrol-job", now)
    assert approvals
    appr = approvals[-1]
    return appr.approval_id, appr.post_id, appr.thread_id


def test_stamp_approve_runs_on_next_patrol(
    tmp_path: Path, patrol_now: datetime, registry: dict[str, SkillMeta]
) -> None:
    client = FakeMediaClient()
    state_dir = tmp_path / "state"
    ask_store = patrol_ask_store(state_dir)
    calls: list[tuple[str, str]] = []

    _run_patrol(
        tmp_path,
        client=client,
        now=patrol_now,
        registry=registry,
        run_approved_calls=calls,
    )

    open_asks = [a for a in ask_store.load(patrol_now) if a.status == "open"]
    assert len(open_asks) == 1
    ask = open_asks[0]
    approval_id, post_id, thread_id = _latest_approval(tmp_path, patrol_now)
    assert ask.payload == {
        "kind": "patrol_approval",
        "job_id": "patrol-job",
        "approval_id": approval_id,
        "post_id": post_id,
    }
    assert ask.thread == thread_id
    assert ("white_check_mark" in {r[1] for r in client.reacts if r[0] == ask.message_id})
    assert ("x" in {r[1] for r in client.reacts if r[0] == ask.message_id})

    hook = patrol_reaction_hook(state_dir, client, clock=lambda: patrol_now)
    hook(
        MediaReaction(
            space_id="general",
            message_id=ask.message_id,
            name="white_check_mark",
            author="user-1",
        )
    )

    approvals = load_approvals(state_dir, "patrol-job", patrol_now)
    assert approvals[0].status == "approved"

    _run_patrol(
        tmp_path,
        client=client,
        now=patrol_now + timedelta(minutes=5),
        registry=registry,
        run_approved_calls=calls,
    )
    assert len(calls) == 1
    approvals = load_approvals(state_dir, "patrol-job", patrol_now + timedelta(minutes=5))
    assert approvals[0].status == "done"


def test_stamp_cancel_skips_run_approved(
    tmp_path: Path, patrol_now: datetime, registry: dict[str, SkillMeta]
) -> None:
    client = FakeMediaClient()
    state_dir = tmp_path / "state"
    ask_store = patrol_ask_store(state_dir)
    calls: list[tuple[str, str]] = []

    _run_patrol(
        tmp_path,
        client=client,
        now=patrol_now,
        registry=registry,
        run_approved_calls=calls,
    )
    ask = [a for a in ask_store.load(patrol_now) if a.status == "open"][0]
    hook = patrol_reaction_hook(state_dir, client, clock=lambda: patrol_now)
    hook(
        MediaReaction(
            space_id="general",
            message_id=ask.message_id,
            name="x",
            author="user-1",
        )
    )
    assert load_approvals(state_dir, "patrol-job", patrol_now)[0].status == "rejected"

    _run_patrol(
        tmp_path,
        client=client,
        now=patrol_now + timedelta(minutes=5),
        registry=registry,
        run_approved_calls=calls,
    )
    assert calls == []


def test_text_approval_runs_on_next_patrol(
    tmp_path: Path, patrol_now: datetime, registry: dict[str, SkillMeta]
) -> None:
    client = FakeMediaClient()
    state_dir = tmp_path / "state"
    calls: list[tuple[str, str]] = []

    _run_patrol(
        tmp_path,
        client=client,
        now=patrol_now,
        registry=registry,
        run_approved_calls=calls,
    )
    approval_id, _post_id, thread_id = _latest_approval(tmp_path, patrol_now)

    result = ack_reply_result(
        state_dir,
        "patrol-job",
        "general",
        thread_id,
        patrol_now,
        text=f"OK {approval_id}",
    )
    assert result.approval_id == approval_id
    assert load_approvals(state_dir, "patrol-job", patrol_now)[0].status == "approved"

    _run_patrol(
        tmp_path,
        client=client,
        now=patrol_now + timedelta(minutes=5),
        registry=registry,
        run_approved_calls=calls,
    )
    assert len(calls) == 1


def test_text_cancel_rejects(
    tmp_path: Path, patrol_now: datetime, registry: dict[str, SkillMeta]
) -> None:
    client = FakeMediaClient()
    state_dir = tmp_path / "state"
    calls: list[tuple[str, str]] = []

    _run_patrol(
        tmp_path,
        client=client,
        now=patrol_now,
        registry=registry,
        run_approved_calls=calls,
    )
    approval_id, _post_id, thread_id = _latest_approval(tmp_path, patrol_now)
    ack_reply_result(
        state_dir,
        "patrol-job",
        "general",
        thread_id,
        patrol_now,
        text=f"cancel {approval_id}",
    )
    assert load_approvals(state_dir, "patrol-job", patrol_now)[0].status == "rejected"


def test_no_stamp_fallback_text_still_works(
    tmp_path: Path, patrol_now: datetime, registry: dict[str, SkillMeta]
) -> None:
    client = FakeMediaClient(react_ok=False)
    state_dir = tmp_path / "state"
    ask_store = patrol_ask_store(state_dir)
    calls: list[tuple[str, str]] = []

    _run_patrol(
        tmp_path,
        client=client,
        now=patrol_now,
        registry=registry,
        run_approved_calls=calls,
    )

    open_asks = [a for a in ask_store.load(patrol_now) if a.status == "open"]
    assert open_asks == []
    approval_id, _, thread_id = _latest_approval(tmp_path, patrol_now)
    patrol_post = client.posts[0][0]
    assert approval_id in patrol_post
    assert load_approvals(state_dir, "patrol-job", patrol_now)[0].status == "pending"

    ack_reply_result(
        state_dir,
        "patrol-job",
        "general",
        thread_id,
        patrol_now,
        text=f"yes {approval_id}",
    )
    assert load_approvals(state_dir, "patrol-job", patrol_now)[0].status == "approved"


def test_approvals_json_shape(
    tmp_path: Path, patrol_now: datetime, registry: dict[str, SkillMeta]
) -> None:
    client = FakeMediaClient()
    calls: list[tuple[str, str]] = []
    _run_patrol(
        tmp_path,
        client=client,
        now=patrol_now,
        registry=registry,
        run_approved_calls=calls,
    )
    path = tmp_path / "state" / "patrol" / "patrol-job" / "approvals.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data["approvals"]:
        assert set(row.keys()) == _APPROVAL_KEYS


def test_without_ask_client_posts_no_ask(
    tmp_path: Path, patrol_now: datetime, registry: dict[str, SkillMeta]
) -> None:
    client = FakeMediaClient()
    state_dir = tmp_path / "state"
    ask_store = patrol_ask_store(state_dir)
    calls: list[tuple[str, str]] = []

    _run_patrol(
        tmp_path,
        client=client,
        now=patrol_now,
        registry=registry,
        run_approved_calls=calls,
        with_ask_store=False,
    )
    assert [a for a in ask_store.load(patrol_now) if a.status == "open"] == []
    assert load_approvals(state_dir, "patrol-job", patrol_now)[0].status == "pending"

def test_stamp_after_text_answer_does_not_claim_choice(
    tmp_path: Path, patrol_now: datetime, registry: dict[str, SkillMeta]
) -> None:
    client = FakeMediaClient()
    state_dir = tmp_path / "state"
    calls: list[tuple[str, str]] = []
    _run_patrol(
        tmp_path, client=client, now=patrol_now, registry=registry,
        run_approved_calls=calls,
    )
    ask = [a for a in patrol_ask_store(state_dir).load(patrol_now) if a.status == "open"][0]
    approval_id, _post_id, thread_id = _latest_approval(tmp_path, patrol_now)
    ack_reply_result(
        state_dir, "patrol-job", "general", thread_id, patrol_now,
        text=f"cancel {approval_id}",
    )
    hook = patrol_reaction_hook(state_dir, client, clock=lambda: patrol_now)
    hook(
        MediaReaction(
            space_id="general", message_id=ask.message_id,
            name="white_check_mark", author="user-1",
        )
    )
    assert client.updates == []
    still = [a for a in patrol_ask_store(state_dir).load(patrol_now) if a.message_id == ask.message_id]
    assert still[0].status == "open"
    assert load_approvals(state_dir, "patrol-job", patrol_now)[0].status == "rejected"


@pytest.mark.parametrize("text", ["not ok", "I do not approve this", "is this ok?"])
def test_refusal_text_does_not_run_on_next_patrol(
    tmp_path: Path, patrol_now: datetime, registry: dict[str, SkillMeta], text: str
) -> None:
    client = FakeMediaClient()
    state_dir = tmp_path / "state"
    calls: list[tuple[str, str]] = []
    _run_patrol(
        tmp_path, client=client, now=patrol_now, registry=registry,
        run_approved_calls=calls,
    )
    _aid, _pid, thread_id = _latest_approval(tmp_path, patrol_now)
    ack_reply_result(state_dir, "patrol-job", "general", thread_id, patrol_now, text=text)
    _run_patrol(
        tmp_path, client=client, now=patrol_now + timedelta(minutes=5),
        registry=registry, run_approved_calls=calls,
    )
    assert calls == []
    assert load_approvals(state_dir, "patrol-job", patrol_now)[0].status == "pending"

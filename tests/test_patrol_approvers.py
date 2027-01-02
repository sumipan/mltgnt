"""Patrol ``action_args.approvers``: who may approve or cancel a patrol action."""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt.exceptions import ScheduleConfigError
from mltgnt.interfaces import id_map
from mltgnt.media import MediaEvent, record_thread_replies
from mltgnt.media._core.types import MediaReaction
from mltgnt.patrol.asks import patrol_ask_store, patrol_reaction_hook
from mltgnt.patrol.replies import PatrolReply, append_reply, read_replies
from mltgnt.patrol.rules import PatrolApproval
from mltgnt.patrol.state import (
    ack_inbox_replies,
    ack_reply,
    ack_reply_result,
    load_approvals,
    record_approval,
)
from mltgnt.scheduler import PersonaScheduler
from mltgnt.scheduler.loader import load_schedule_jobs
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.models import Declaration, SkillMeta

import test_patrol_stamp_approval as base

NOW = datetime(2025, 6, 15, 13, 5, tzinfo=ZoneInfo("UTC"))
JOB_ID = "patrol-job"


@pytest.fixture
def registry(tmp_path: Path) -> dict[str, SkillMeta]:
    return base._skill_registry(tmp_path)


_ORIG_PATROL_JOB = base._patrol_job


def _job_with(approvers) -> ScheduleJob:
    job = _ORIG_PATROL_JOB()
    if approvers is not None:
        job.action_args["approvers"] = approvers
    return job


def _run(tmp_path, client, registry, calls, now, approvers) -> None:
    base._patrol_job = lambda: _job_with(approvers)
    try:
        base._run_patrol(
            tmp_path, client=client, now=now, registry=registry,
            run_approved_calls=calls,
        )
    finally:
        base._patrol_job = _ORIG_PATROL_JOB


def _stamp(state_dir, client, ask, author, now=NOW) -> None:
    patrol_reaction_hook(state_dir, client, clock=lambda: now)(
        MediaReaction(
            space_id="general", message_id=ask.message_id,
            name="white_check_mark", author=author,
        )
    )


def _open_ask(state_dir):
    asks = [a for a in patrol_ask_store(state_dir).load(NOW) if a.status == "open"]
    assert len(asks) == 1
    return asks[0]


def _status(state_dir, now=NOW) -> str:
    return load_approvals(state_dir, JOB_ID, now)[0].status


def test_stamp_listed_author_approves(tmp_path, registry) -> None:
    client, calls = base.FakeMediaClient(), []
    state_dir = tmp_path / "state"
    _run(tmp_path, client, registry, calls, NOW, ["U1"])
    _stamp(state_dir, client, _open_ask(state_dir), "U1")
    assert _status(state_dir) == "approved"
    later = NOW + timedelta(minutes=5)
    _run(tmp_path, client, registry, calls, later, ["U1"])
    assert len(calls) == 1


def test_stamp_other_author_ignored_then_listed_author_works(
    tmp_path, registry
) -> None:
    client, calls = base.FakeMediaClient(), []
    state_dir = tmp_path / "state"
    _run(tmp_path, client, registry, calls, NOW, ["U1"])
    ask = _open_ask(state_dir)
    _stamp(state_dir, client, ask, "U2")
    assert _status(state_dir) == "pending"
    assert _open_ask(state_dir).message_id == ask.message_id
    _run(tmp_path, client, registry, calls, NOW + timedelta(minutes=1), ["U1"])
    assert calls == []
    _stamp(state_dir, client, ask, "U1")
    _run(tmp_path, client, registry, calls, NOW + timedelta(minutes=5), ["U1"])
    assert len(calls) == 1


def _seed(tmp_path, registry, approvers):
    client, calls = base.FakeMediaClient(), []
    _run(tmp_path, client, registry, calls, NOW, approvers)
    appr = load_approvals(tmp_path / "state", JOB_ID, NOW)[0]
    return appr, calls


@pytest.mark.parametrize(
    "text,expected", [("ok", "approved"), ("cancel", "rejected")]
)
def test_text_reply_listed_author(tmp_path, registry, text, expected) -> None:
    appr, _ = _seed(tmp_path, registry, ["U1"])
    state_dir = tmp_path / "state"
    inbox = tmp_path / "inbox"
    reply_text = _word(text)
    conv = id_map.to_conversation_id(appr.space, appr.thread_id)
    hook = record_thread_replies(inbox)
    hook(
        MediaEvent(
            space_id=appr.space, conversation_id=conv,
            message_id=id_map.to_message_id(appr.space, "M-reply"),
            author="U1", text=reply_text,
            raw={"ts": str(NOW.timestamp() + 1)},
        )
    )
    ack_inbox_replies(state_dir, JOB_ID, inbox, NOW + timedelta(seconds=2))
    assert _status(state_dir) == expected


def _word(kind: str) -> str:
    from mltgnt.config.language import is_approval, is_cancel_request

    for cand in ("ok", "OK", "approve", "\u627f\u8a8d", "\u306f\u3044", "yes", "lgtm"):
        if kind == "ok" and is_approval(cand):
            return cand
    for cand in ("cancel", "\u30ad\u30e3\u30f3\u30bb\u30eb", "\u4e2d\u6b62", "no", "reject"):
        if kind == "cancel" and is_cancel_request(cand):
            return cand
    raise AssertionError("no word")


@pytest.mark.parametrize("author", ["U2", None])
def test_text_reply_other_or_missing_author_ignored(
    tmp_path, registry, author
) -> None:
    appr, _ = _seed(tmp_path, registry, ["U1"])
    state_dir = tmp_path / "state"
    inbox = tmp_path / "inbox"
    append_reply(
        inbox,
        PatrolReply(
            space=appr.space, thread=appr.thread_id, text=_word("ok"),
            at=NOW + timedelta(seconds=1), author=author,
        ),
    )
    ack_inbox_replies(state_dir, JOB_ID, inbox, NOW + timedelta(seconds=2))
    assert _status(state_dir) == "pending"


@pytest.mark.parametrize("author", ["U2", None])
def test_ack_reply_api_other_or_missing_author(tmp_path, registry, author) -> None:
    appr, _ = _seed(tmp_path, registry, ["U1"])
    state_dir = tmp_path / "state"
    kw = {"author": author} if author else {}
    res = ack_reply_result(
        state_dir, JOB_ID, appr.space, appr.thread_id, NOW,
        text=_word("ok"), **kw,
    )
    assert res.approval_id is None
    ack_reply(state_dir, JOB_ID, appr.space, appr.thread_id, NOW,
              text=_word("ok"), **kw)
    assert _status(state_dir) == "pending"
    res = ack_reply_result(
        state_dir, JOB_ID, appr.space, appr.thread_id, NOW,
        text=_word("ok"), author="U1",
    )
    assert res.approval_id == appr.approval_id


def test_without_approvers_any_author(tmp_path, registry) -> None:
    appr, _ = _seed(tmp_path, registry, None)
    assert appr.approvers is None
    res = ack_reply_result(
        tmp_path / "state", JOB_ID, appr.space, appr.thread_id, NOW,
        text=_word("ok"), author="anyone",
    )
    assert res.approval_id == appr.approval_id


def test_without_approvers_stamp_any_author(tmp_path, registry) -> None:
    client, calls = base.FakeMediaClient(), []
    state_dir = tmp_path / "state"
    _run(tmp_path, client, registry, calls, NOW, None)
    _stamp(state_dir, client, _open_ask(state_dir), "whoever")
    assert _status(state_dir) == "approved"


def test_legacy_rows_load(tmp_path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / f"{NOW.date().isoformat()}.jsonl").write_text(
        '{"space":"s","thread":"t","text":"x","at":"%s"}\n' % NOW.isoformat()
    )
    replies, _ = read_replies(inbox, {}, date(2000, 1, 1))
    assert len(replies) == 1 and replies[0].author is None


def test_round_trips(tmp_path, registry) -> None:
    inbox = tmp_path / "inbox"
    append_reply(inbox, PatrolReply(space="s", thread="t", text="x", at=NOW, author="U9"))
    replies, _ = read_replies(inbox, {}, date(2000, 1, 1))
    assert replies[0].author == "U9"
    appr, _ = _seed(tmp_path, registry, ["U1", "U2"])
    assert appr.approvers == ("U1", "U2")
    record_approval(
        tmp_path / "state2", JOB_ID,
        PatrolApproval(**{**appr.__dict__, "approvers": ("A",)}), NOW,
    )
    assert load_approvals(tmp_path / "state2", JOB_ID, NOW)[0].approvers == ("A",)


BAD = [[], None, "U1", ["U1", ""], ["U1", 3], ("U1",)]


def _job_dict(value) -> dict:
    return {
        "id": "p", "mode": "interval", "interval_minutes": 30, "action": "patrol",
        "action_args": {"observe_skill": "o", "speak_skill": "s", "approvers": value},
    }


@pytest.mark.parametrize("value", BAD[:-1])
def test_bad_approvers_yaml(tmp_path, value) -> None:
    import yaml

    path = tmp_path / "schedule.yaml"
    path.write_text(yaml.safe_dump({"jobs": [_job_dict(value)]}))
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(path, default_timezone="UTC")
    assert ei.value.code == "SCHEDULE_INVALID"
    assert "p" in str(ei.value) and "action_args.approvers" in str(ei.value)
    assert ei.value.hint


@pytest.mark.parametrize("value", BAD)
def test_bad_approvers_scheduler(tmp_path, value) -> None:
    job = ScheduleJob.from_dict(_job_dict(["U1"]), default_timezone="UTC")
    job.action_args["approvers"] = value
    with pytest.raises(ScheduleConfigError) as ei:
        PersonaScheduler(
            base.FakeMediaClient(), state_dir=tmp_path / "st", timezone="UTC",
            repo_root=tmp_path, persona_dir=tmp_path / "personas", jobs=[job],
        )
    assert ei.value.code == "SCHEDULE_INVALID"
    assert "action_args.approvers" in str(ei.value) and ei.value.hint


def _sched(tmp_path, registry, approvers):
    job = ScheduleJob.from_dict(_job_dict(approvers or ["U1"]), default_timezone="UTC")
    job.action_args["speak_skill"] = "speak"
    if approvers is None:
        del job.action_args["approvers"]
    sched = PersonaScheduler(
        base.FakeMediaClient(), state_dir=tmp_path / "st", timezone="UTC",
        repo_root=tmp_path, persona_dir=tmp_path / "personas", jobs=[job],
    )
    sched._discover_skills = lambda: registry
    return sched


def _warnings(caplog) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.WARNING and "action_args.approvers" in r.getMessage()
    ]


def test_warning_once_without_approvers(tmp_path, registry, caplog) -> None:
    sched = _sched(tmp_path, registry, None)
    with caplog.at_level(logging.WARNING):
        sched.reload_jobs()
        assert len(_warnings(caplog)) == 1
        assert "p" in _warnings(caplog)[0]
        sched.reload_jobs()
    assert len(_warnings(caplog)) == 1


def test_no_warning_with_approvers_or_no_approval_decl(
    tmp_path, registry, caplog
) -> None:
    with caplog.at_level(logging.WARNING):
        _sched(tmp_path, registry, ["U1"]).reload_jobs()
        plain = dict(registry)
        meta = plain["speak"]
        plain["speak"] = SkillMeta(
            name="speak", description="", argument_hint="", model=None,
            path=meta.path, run=(), declarations=[Declaration(name="X", run=("true",))],
        )
        _sched(tmp_path, plain, None).reload_jobs()
    assert _warnings(caplog) == []

"""Patrol scheduler action integration tests (Issue #9006)."""
from __future__ import annotations

import json
import re
from dataclasses import replace
from unittest.mock import patch
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt.config.language import EN
from mltgnt.patrol.state import load_approvals, load_state
from mltgnt.scheduler import PersonaScheduler, ScheduleJob
from mltgnt.memory._format import format_timestamp
from mltgnt.memory.turn_records import PATROL_SOURCE_TAG, patrol_dedupe_key
from mltgnt.scheduler.actions.patrol import run_patrol_action
from mltgnt.skill.declarations import DeclarationResult
from mltgnt.skill.models import Declaration, SkillMeta
from mltgnt.skill.outcome import Outcome

TZ = ZoneInfo("Asia/Tokyo")


def _meta(name: str, *, run: tuple[str, ...] = ()) -> SkillMeta:
    return SkillMeta(
        name=name,
        description="",
        argument_hint="",
        model=None,
        path=Path("."),
        run=run,
    )


def _patrol_job() -> ScheduleJob:
    return ScheduleJob.from_dict(
        {
            "id": "patrol",
            "mode": "interval",
            "interval_minutes": 10,
            "action": "patrol",
            "persona": "alice",
            "notify": "slack_custom",
            "slack_channel": "room-a",
            "action_args": {
                "observe_skill": "observe",
                "speak_skill": "speak",
                "quiet": {
                    "active_hours": [7, 23],
                    "speak_windows": ["00:00"],
                    "speak_window_minutes": 1440,
                },
            },
        },
        default_timezone="Asia/Tokyo",
    )


def _observation_json() -> str:
    return json.dumps(
        {
            "busy": False,
            "last_user_at": None,
            "candidates": [
                {
                    "id": "t:1",
                    "title": "Task",
                    "urgent": False,
                    "signature": "sig1",
                    "detail": {},
                }
            ],
            "context": {},
        }
    )


def _noop_run_approved(job, line, idem):
    return DeclarationResult(status="done", text="done")


def _run_with_mocks(
    tmp_path: Path,
    *,
    skill_runner,
    post=None,
    record_memory=None,
    run_approved=None,
    now: datetime | None = None,
    job: ScheduleJob | None = None,
    skill_registry: dict[str, SkillMeta] | None = None,
    inbox_dir: Path | None = None,
) -> tuple[bool, str]:
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    registry = skill_registry or {
        "observe": _meta("observe", run=("python",)),
        "speak": _meta("speak"),
    }
    post_calls: list[tuple[str, str | None]] = []

    def _post(job, text, thread=None):
        post_calls.append((text, thread))
        if post is not None:
            return post(job, text, thread)
        return "post-1"

    result = run_patrol_action(
        job or _patrol_job(),
        skill_runner=skill_runner,
        post=_post,
        record_memory=record_memory,
        state_dir=tmp_path / "state",
        audit_path=audit_path,
        skill_registry=registry,
        default_tz="Asia/Tokyo",
        space_for_job=lambda _j: "room-a",
        run_approved=run_approved or _noop_run_approved,
        now=now or datetime(2026, 12, 8, 14, 0, tzinfo=TZ),
        inbox_dir=inbox_dir,
    )
    return result


def _speak_outcome(
    raw: str,
    registry: dict[str, SkillMeta],
    skill_name: str = "speak",
) -> Outcome:
    from mltgnt.skill.declarations import split_declarations

    meta = registry[skill_name]
    body, lines = split_declarations(raw, {skill_name: meta})
    proposals = tuple(line for line in lines if line.declaration.approval)
    return Outcome.ok(body, declarations=proposals)


def _unpack_patrol(result: Outcome) -> tuple[bool, str]:
    if result.outcome == "ok":
        return True, result.body
    if result.outcome == "skipped":
        return True, ""
    return False, result.detail or result.code or ""


def test_invalid_reply_retries_once_then_posts_valid_reply(tmp_path: Path) -> None:
    """Issue #9006 AC-7."""
    speak_calls: list[str] = []

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        speak_calls.append(job.upstream_output or "")
        if len(speak_calls) == 1:
            return Outcome.ok()
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nhello')

    ok, msg = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill))
    assert ok is True
    assert msg == ""
    assert len(speak_calls) == 2
    assert "PATROL_VIOLATION: empty" in speak_calls[1]


def test_successful_post_records_id_targets_memory_and_affects_next_decision(
    tmp_path: Path,
) -> None:
    """Issue #9006 AC-8."""
    memory: list[tuple] = []

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nposted body')

    def record_memory(*args, **kwargs):
        memory.append((args, kwargs))
        return True

    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    ok, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill,
        record_memory=record_memory,
        now=now,
    ))
    assert ok
    state = load_state(tmp_path / "state", "patrol", now)
    assert state.posts.posts[0].post_id == "post-1"
    assert state.posts.posts[0].targets[0].id == "t:1"
    assert memory
    assert memory[0][0][2].startswith("[patrol]")

    speak_called = False

    def run_skill_second(job):
        nonlocal speak_called
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        speak_called = True
        return Outcome.ok('PATROL_TARGETS: []\n')

    later = now + timedelta(minutes=30)
    ok2, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill_second,
        now=later,
    ))
    assert ok2
    assert speak_called is False
    decision_block = json.loads(
        (tmp_path / "jobs" / "audit.jsonl").read_text(encoding="utf-8").splitlines()[-1]
    )
    assert decision_block["reason"] == "recent_post"


def test_patrol_memory_uses_patrol_source_tag(tmp_path: Path) -> None:
    """Issue #9382 AC-8."""
    memory: list[tuple] = []

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nposted body')

    def record_memory(*args, **kwargs):
        memory.append((args, kwargs))
        return True

    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    ok, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill,
        record_memory=record_memory,
        now=now,
    ))
    assert ok
    assert len(memory) == 1
    args, kwargs = memory[0]
    assert args[0] == "alice"
    assert args[1] == "assistant"
    assert args[3] == format_timestamp(now)
    assert kwargs["source_tag"] == PATROL_SOURCE_TAG
    assert kwargs["dedupe_key"] == patrol_dedupe_key("patrol", "post-1")


def test_patrol_memory_callback_values_are_stored_by_memory(tmp_path: Path) -> None:
    """Issue #9386: the time and source handed to the host callback are version 2 values."""
    from functools import partial

    from mltgnt.config import MemoryConfig
    from mltgnt.memory import append_memory_entry, read_memory_entries

    cfg = MemoryConfig(chat_dir=tmp_path / "chat", commit_debounce_sec=None)

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nposted body')

    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    ok, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill,
        record_memory=partial(append_memory_entry, cfg),
        now=now,
    ))
    assert ok
    entries = read_memory_entries(cfg, "alice")
    assert len(entries) == 1
    assert entries[0].source == "patrol"
    assert entries[0].ts == now
    assert entries[0].key == patrol_dedupe_key("patrol", "post-1")


def test_silent_outcomes_return_success_and_write_redacted_audit(
    tmp_path: Path,
) -> None:
    """Issue #9006 AC-9."""
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    observed = {"count": 0}

    def run_skill(job):
        observed["count"] += 1
        return Outcome.failed("FAILED", "broken")

    outside = datetime(2026, 12, 8, 6, 0, tzinfo=TZ)
    ok, msg = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill, now=outside))
    assert ok and msg == ""
    assert observed["count"] == 0
    line = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["reason"] == "outside_active_hours"
    assert "posted body" not in audit_path.read_text(encoding="utf-8")

    observed["count"] = 0
    ok2, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill,
        now=datetime(2026, 12, 8, 14, 0, tzinfo=TZ)),
    )
    assert ok2
    assert observed["count"] == 1
    assert json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])[
        "reason"
    ] == "observation_error"

    def run_skill_no_candidates(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(json.dumps(
                {
                    "busy": False,
                    "last_user_at": None,
                    "candidates": [],
                    "context": {},
                }
            ))
        return Outcome.ok()

    ok3, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill_no_candidates,
        now=datetime(2026, 12, 8, 14, 0, tzinfo=TZ),
    ))
    assert ok3

    invalid_speaks = 0

    def run_skill_invalid(job):
        nonlocal invalid_speaks
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        invalid_speaks += 1
        return Outcome.ok("not a contract")

    ok4, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill_invalid,
        now=datetime(2026, 12, 8, 14, 0, tzinfo=TZ),
    ))
    assert ok4
    assert invalid_speaks == 2
    assert json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])[
        "reason"
    ] == "reply_invalid"


def test_scheduler_registers_patrol_and_does_not_double_post(
    tmp_path: Path,
) -> None:
    """Issue #9006 AC-10."""
    posted: list[str] = []

    class FakeMedia:
        def post(self, text, space, thread=None, *, extra=None):
            posted.append(text)
            return "id-1"

        def update(self, message_id, text):
            return False

        def set_status(self, message_id, status):
            return False

    registry = {
        "observe": _meta("observe", run=("python",)),
        "speak": _meta("speak"),
    }
    calls: list[str] = []

    def fake_skill(job):
        skill = job.action_args.get("skill")
        calls.append(skill)
        if skill == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nfrom scheduler')

    sch = PersonaScheduler(
        FakeMedia(),
        state_dir=tmp_path / "state",
        jobs=[],
        notify_channel_resolver=lambda _j: "room-a",
        repo_root=tmp_path,
        persona_dir=tmp_path / "agents",
    )
    sch._skill_registry = registry
    sch.register_action(
        "skill",
        lambda job: fake_skill(job),
    )
    sch.register_action(
        "patrol",
        lambda job: run_patrol_action(
            job,
            skill_runner=fake_skill,
            post=sch._post_with_id,
            record_memory=None,
            state_dir=sch.state_dir,
            audit_path=tmp_path / "jobs" / "audit.jsonl",
            skill_registry=registry,
            default_tz="Asia/Tokyo",
            space_for_job=sch.notify_channel,
            run_approved=_noop_run_approved,
            now=datetime(2026, 12, 8, 14, 0, tzinfo=TZ),
        ),
    )

    job = _patrol_job()
    result = sch.execute_action(job)
    assert isinstance(result, Outcome)
    assert result.outcome == "ok"
    assert result.body == ""
    assert calls.count("observe") == 1
    assert calls.count("speak") == 1
    assert posted == ["from scheduler"]


def test_speak_skill_inherits_job_persona(tmp_path: Path) -> None:
    """The speak skill runs as a persona skill using job.persona."""
    personas: list[object] = []

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        personas.append(job.action_args.get("persona"))
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nhello')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill))
    assert ok is True
    assert personas == ["alice"]


def test_speak_skill_receives_engine_and_model_overrides(tmp_path: Path) -> None:
    """Issue #9015."""
    speak_args: list[dict] = []
    job = replace(
        _patrol_job(),
        action_args={
            **_patrol_job().action_args,
            "engine": "patrol-engine",
            "model": "patrol-model",
        },
    )

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        speak_args.append(dict(skill_job.action_args))
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nhi')

    ok, msg = _unpack_patrol(_run_with_mocks(tmp_path, job=job, skill_runner=run_skill))
    assert ok and msg == ""
    assert speak_args[0]["engine"] == "patrol-engine"
    assert speak_args[0]["model"] == "patrol-model"


def test_speak_retry_receives_same_engine_and_model(tmp_path: Path) -> None:
    """Issue #9015."""
    speak_pairs: list[tuple[object, object]] = []
    job = replace(
        _patrol_job(),
        action_args={
            **_patrol_job().action_args,
            "engine": "patrol-engine",
            "model": "patrol-model",
        },
    )

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        speak_pairs.append(
            (
                skill_job.action_args.get("engine"),
                skill_job.action_args.get("model"),
            )
        )
        if len(speak_pairs) == 1:
            return Outcome.ok()
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nhi')

    ok, msg = _unpack_patrol(_run_with_mocks(tmp_path, job=job, skill_runner=run_skill))
    assert ok and msg == ""
    assert speak_pairs == [
        ("patrol-engine", "patrol-model"),
        ("patrol-engine", "patrol-model"),
    ]


def test_speak_skill_omits_engine_and_model_when_not_configured(
    tmp_path: Path,
) -> None:
    """Issue #9015."""
    speak_args: list[dict] = []

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        speak_args.append(dict(skill_job.action_args))
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nhi')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill))
    assert ok
    assert "engine" not in speak_args[0]
    assert "model" not in speak_args[0]


def test_observe_skill_does_not_receive_engine_and_model(
    tmp_path: Path,
) -> None:
    """Issue #9015."""
    observe_args: list[dict] = []
    job = replace(
        _patrol_job(),
        action_args={
            **_patrol_job().action_args,
            "engine": "patrol-engine",
            "model": "patrol-model",
        },
    )

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            observe_args.append(dict(skill_job.action_args))
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nhi')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, job=job, skill_runner=run_skill))
    assert ok
    assert "engine" not in observe_args[0]
    assert "model" not in observe_args[0]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("engine", ""),
        ("model", ""),
        ("engine", 1),
        ("model", None),
    ],
)
def test_invalid_engine_or_model_fails_job_before_observe(
    tmp_path: Path, key: str, value: object
) -> None:
    """Issue #9015."""
    job = replace(
        _patrol_job(),
        action_args={**_patrol_job().action_args, key: value},
    )
    calls: list[ScheduleJob] = []

    def run_skill(skill_job):
        calls.append(skill_job)
        return Outcome.ok(_observation_json())

    result = _run_with_mocks(tmp_path, job=job, skill_runner=run_skill)
    assert result.outcome == "failed"
    assert result.code == "USAGE_ERROR"
    assert result.detail == f"job patrol: action_args.{key} must be a non-empty string"
    assert calls == []


def test_cover_all_violation_retries_once_with_missing_ids(tmp_path: Path) -> None:
    """Issue #9081 AC-5."""
    speak_calls: list[str] = []
    job = replace(
        _patrol_job(),
        action_args={**_patrol_job().action_args, "cover_all": True},
    )

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(json.dumps(
                {
                    "busy": False,
                    "last_user_at": None,
                    "candidates": [
                        {
                            "id": "t:1",
                            "title": "A",
                            "urgent": False,
                            "signature": "s1",
                            "detail": {},
                        },
                        {
                            "id": "t:2",
                            "title": "B",
                            "urgent": False,
                            "signature": "s2",
                            "detail": {},
                        },
                    ],
                    "context": {},
                }
            ))
        speak_calls.append(skill_job.upstream_output or "")
        if len(speak_calls) == 1:
            return Outcome.ok('PATROL_TARGETS: ["t:1"]\nhello')
        return Outcome.ok('PATROL_TARGETS: ["t:1", "t:2"]\nhello')

    ok, msg = _unpack_patrol(_run_with_mocks(tmp_path, job=job, skill_runner=run_skill))
    assert ok and msg == ""
    assert len(speak_calls) == 2
    assert "PATROL_VIOLATION: targets_incomplete" in speak_calls[1]
    assert 'PATROL_MISSING_TARGETS: ["t:2"]' in speak_calls[1]


@pytest.mark.parametrize("bad_value", ["true", 1, None])
def test_non_bool_cover_all_fails_job_before_observe(
    tmp_path: Path, bad_value: object
) -> None:
    """Issue #9081 AC-6."""
    job = replace(
        _patrol_job(),
        action_args={**_patrol_job().action_args, "cover_all": bad_value},
    )
    calls: list[ScheduleJob] = []

    def run_skill(skill_job):
        calls.append(skill_job)
        return Outcome.ok(_observation_json())

    result = _run_with_mocks(tmp_path, job=job, skill_runner=run_skill)
    assert result.outcome == "failed"
    assert result.code == "USAGE_ERROR"
    assert result.detail == "job patrol: action_args.cover_all must be a boolean"
    assert calls == []


def test_speak_skill_defaults_to_text_only_permission(tmp_path: Path) -> None:
    """Issue #9185 AC1."""
    speak_args: list[dict] = []

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        speak_args.append(dict(skill_job.action_args))
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nhi')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill))
    assert ok
    assert speak_args[0]["permission"] == "text_only"


def test_speak_skill_receives_configured_permission(tmp_path: Path) -> None:
    """Issue #9185 AC2."""
    speak_args: list[dict] = []
    job = replace(
        _patrol_job(),
        action_args={**_patrol_job().action_args, "permission": "readonly_observe"},
    )

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        speak_args.append(dict(skill_job.action_args))
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nhi')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, job=job, skill_runner=run_skill))
    assert ok
    assert speak_args[0]["permission"] == "readonly_observe"


def test_speak_retry_receives_same_permission(tmp_path: Path) -> None:
    """Issue #9185 AC3."""
    speak_permissions: list[object] = []
    job = replace(
        _patrol_job(),
        action_args={**_patrol_job().action_args, "permission": "readonly_observe"},
    )

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        speak_permissions.append(skill_job.action_args.get("permission"))
        if len(speak_permissions) == 1:
            return Outcome.ok()
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nhi')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, job=job, skill_runner=run_skill))
    assert ok
    assert speak_permissions == ["readonly_observe", "readonly_observe"]


def test_observe_skill_does_not_receive_permission(tmp_path: Path) -> None:
    """Issue #9185 AC4."""
    observe_args: list[dict] = []
    job = replace(
        _patrol_job(),
        action_args={**_patrol_job().action_args, "permission": "readonly_observe"},
    )

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            observe_args.append(dict(skill_job.action_args))
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nhi')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, job=job, skill_runner=run_skill))
    assert ok
    assert "permission" not in observe_args[0]


@pytest.mark.parametrize("bad_value", ["", 1])
def test_invalid_permission_fails_job_without_running_skills(
    tmp_path: Path, bad_value: object
) -> None:
    """Issue #9185 AC5."""
    job = replace(
        _patrol_job(),
        action_args={**_patrol_job().action_args, "permission": bad_value},
    )
    calls: list[ScheduleJob] = []

    def run_skill(skill_job):
        calls.append(skill_job)
        return Outcome.ok(_observation_json())

    result = _run_with_mocks(tmp_path, job=job, skill_runner=run_skill)
    assert result.outcome == "failed"
    assert result.code == "USAGE_ERROR"
    assert result.detail == (
        "job patrol: action_args.permission must be a non-empty string"
    )
    assert calls == []


def test_patrol_decision_audit_records_permission(tmp_path: Path) -> None:
    """Issue #9185 AC6."""
    audit_path = tmp_path / "jobs" / "audit.jsonl"

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nposted')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill))
    assert ok
    line = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["event_type"] == "patrol_decision"
    assert line["permission"] == "text_only"


def test_patrol_decision_audit_records_timestamp(tmp_path: Path) -> None:
    """Issue #9203."""
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nposted')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill, now=now))
    assert ok
    line = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["timestamp"] == now.isoformat()


def test_patrol_decision_audit_timestamp_on_every_outcome(tmp_path: Path) -> None:
    """Issue #9203."""
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    active = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    outside = datetime(2026, 12, 8, 6, 0, tzinfo=TZ)

    def last_audit_line() -> dict:
        rows = audit_path.read_text(encoding="utf-8").splitlines()
        return json.loads(rows[-1])

    def run_skill_observe_fail(skill_job):
        return Outcome.failed("FAILED", "broken")

    ok, _ = _unpack_patrol(_run_with_mocks(
        tmp_path, skill_runner=run_skill_observe_fail, now=outside
    ))
    assert ok
    assert last_audit_line()["timestamp"] == outside.isoformat()

    def run_skill_observe_fail_active(skill_job):
        return Outcome.failed("FAILED", "broken")

    ok, _ = _unpack_patrol(_run_with_mocks(
        tmp_path, skill_runner=run_skill_observe_fail_active, now=active
    ))
    assert ok
    assert last_audit_line()["timestamp"] == active.isoformat()

    def run_skill_no_candidates(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(json.dumps(
                {
                    "busy": False,
                    "last_user_at": None,
                    "candidates": [],
                    "context": {},
                }
            ))
        return Outcome.ok()

    ok, _ = _unpack_patrol(_run_with_mocks(
        tmp_path, skill_runner=run_skill_no_candidates, now=active
    ))
    assert ok
    assert last_audit_line()["timestamp"] == active.isoformat()

    invalid_speaks = 0

    def run_skill_invalid(skill_job):
        nonlocal invalid_speaks
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        invalid_speaks += 1
        return Outcome.ok("not a contract")

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill_invalid, now=active))
    assert ok
    assert invalid_speaks == 2
    assert last_audit_line()["timestamp"] == active.isoformat()

    def run_skill_silent(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok("PATROL_TARGETS: []\n")

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill_silent, now=active))
    assert ok
    assert last_audit_line()["timestamp"] == active.isoformat()

    def run_skill_post(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nposted')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill_post, now=active))
    assert ok
    assert last_audit_line()["timestamp"] == active.isoformat()


def test_patrol_decision_audit_other_fields_unchanged(tmp_path: Path) -> None:
    """Issue #9203."""
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nposted body')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill, now=now))
    assert ok
    line = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    without_ts = {k: v for k, v in line.items() if k != "timestamp"}
    assert set(without_ts) == {
        "event_type",
        "job_id",
        "allowed",
        "reason",
        "eligible_target_ids",
        "selected_target_ids",
        "chargeable_posts_today",
        "permission",
    }
    assert without_ts == {
        "event_type": "patrol_decision",
        "job_id": "patrol",
        "allowed": True,
        "reason": "ok",
        "eligible_target_ids": ["t:1"],
        "selected_target_ids": ["t:1"],
        "chargeable_posts_today": 1,
        "permission": "text_only",
    }


@pytest.mark.parametrize(
    ("first_reply", "job_kwargs", "expected_code"),
    [
        ("", {}, "empty"),
        ("no targets line", {}, "targets_count"),
        ("PATROL_TARGETS: junk\nhi", {}, "targets_json"),
        ('PATROL_TARGETS: ["t:1", "t:1"]\nhi', {}, "targets_duplicate"),
        ("PATROL_TARGETS: []\nextra", {}, "silent_with_text"),
        ('PATROL_TARGETS: ["t:9"]\nhi', {}, "target_not_allowed"),
        (
            'PATROL_TARGETS: ["t:1"]\nhi',
            {"cover_all": True, "two_candidates": True},
            "targets_incomplete",
        ),
        ('PATROL_TARGETS: ["t:1"]\n', {}, "text_empty"),
        ('PATROL_TARGETS: ["t:1"]\n' + ("x" * 401), {}, "text_too_long"),
    ],
)
def test_retry_includes_code_guidance_and_candidate_example_for_each_violation(
    tmp_path: Path,
    first_reply: str,
    job_kwargs: dict,
    expected_code: str,
) -> None:
    """Issue #9242 AC-7."""
    speak_inputs: list[str] = []
    ok_reply = 'PATROL_TARGETS: ["t:1", "t:2"]\nok' if job_kwargs.get(
        "two_candidates"
    ) else 'PATROL_TARGETS: ["t:1"]\nok'

    def observation() -> str:
        candidates = [
            {
                "id": "t:1",
                "title": "A",
                "urgent": False,
                "signature": "s1",
                "detail": {},
            },
        ]
        if job_kwargs.get("two_candidates"):
            candidates.append(
                {
                    "id": "t:2",
                    "title": "B",
                    "urgent": False,
                    "signature": "s2",
                    "detail": {},
                }
            )
        return json.dumps(
            {
                "busy": False,
                "last_user_at": None,
                "candidates": candidates,
                "context": {},
            }
        )

    action_args = {**_patrol_job().action_args}
    if job_kwargs.get("cover_all"):
        action_args["cover_all"] = True
    job = replace(_patrol_job(), action_args=action_args)

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(observation())
        speak_inputs.append(skill_job.upstream_output or "")
        if len(speak_inputs) == 1:
            return Outcome.ok(first_reply)
        return Outcome.ok(ok_reply)

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, job=job, skill_runner=run_skill))
    assert ok
    assert len(speak_inputs) == 2
    retry_input = speak_inputs[1]
    assert f"PATROL_VIOLATION: {expected_code}" in retry_input
    assert "PATROL_GUIDANCE:" in retry_input
    assert "PATROL_EXAMPLE: PATROL_TARGETS:" in retry_input
    if expected_code == "targets_incomplete":
        assert "PATROL_MISSING_TARGETS:" in retry_input


def test_success_after_retry_records_first_violation(tmp_path: Path) -> None:
    """Issue #9242 AC-8."""
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    speak_n = 0

    def run_skill(skill_job):
        nonlocal speak_n
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        speak_n += 1
        if speak_n == 1:
            return Outcome.ok("PATROL_TARGETS: not-matching\nhello")
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nhello')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill))
    assert ok
    assert speak_n == 2
    line = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["reason"] == "ok"
    assert line["violation"] == ["targets_json"]


def test_failed_retry_records_both_violations_in_order(tmp_path: Path) -> None:
    """Issue #9242 AC-9."""
    audit_path = tmp_path / "jobs" / "audit.jsonl"

    def run_skill(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok("not a contract")

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill))
    assert ok
    line = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["reason"] == "reply_invalid"
    assert line["violation"] == ["targets_count", "targets_count"]


def test_reported_observation_error_is_silent_and_audited(
    tmp_path: Path,
) -> None:
    """Issue #9242 AC-11."""
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    speak_called = False
    post_called = False
    msg = "  source unavailable  "

    def run_skill(skill_job):
        nonlocal speak_called
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok(json.dumps({"error": msg}))
        speak_called = True
        return Outcome.ok()

    def post(job, text, thread=None):
        nonlocal post_called
        post_called = True
        return "p1"

    ok, err = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill, post=post))
    assert ok and err == ""
    assert speak_called is False
    assert post_called is False
    line = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["reason"] == "observation_error"
    assert line["detail"] == "source unavailable"


def test_observation_runner_and_parse_failures_record_deterministic_detail(
    tmp_path: Path,
) -> None:
    """Issue #9242 AC-12; Issue #9791 AC2."""
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    active = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)

    def run_fail(skill_job):
        return Outcome.failed("FAILED_EXIT")

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_fail, now=active))
    assert ok
    line = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["detail"] == "FAILED_EXIT"

    long_err = "x" * 400

    def run_fail_msg(skill_job):
        return Outcome.failed("FAILED_EXIT", long_err)

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_fail_msg, now=active))
    assert ok
    line = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["detail"] == f"FAILED_EXIT: {long_err}"[:300]

    def run_fail_boom(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.failed("FAILED_EXIT", "boom")
        return Outcome.ok()

    ok, _ = _unpack_patrol(
        _run_with_mocks(tmp_path, skill_runner=run_fail_boom, now=active)
    )
    assert ok
    line = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["reason"] == "observation_error"
    assert line["detail"] == "FAILED_EXIT: boom"

    def run_bad_json(skill_job):
        if skill_job.action_args.get("skill") == "observe":
            return Outcome.ok("not-json")
        return Outcome.ok()

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_bad_json, now=active))
    assert ok
    line = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["detail"].startswith("invalid_json: ")


def test_legacy_post_message_returns_id_for_patrol(tmp_path: Path) -> None:
    """Legacy Slack clients with display kwargs still yield a post id."""
    calls: list[dict] = []

    class LegacySlack:
        def post(self, text, space, thread=None, *, extra=None):
            raise AssertionError("display kwargs must use post_message")

        def post_message(self, text, channel=None, **kwargs):
            calls.append({"text": text, "channel": channel, **kwargs})
            return {"ok": True, "ts": "123.456"}

    sch = PersonaScheduler(
        LegacySlack(),
        state_dir=tmp_path / "state",
        jobs=[],
        notify_channel_resolver=lambda _j: "room-a",
        repo_root=tmp_path,
        persona_dir=tmp_path / "agents",
        default_slack_post_kwargs=lambda: {"username": "bot"},
    )
    job = replace(_patrol_job(), persona=None)
    assert sch._post_with_id(job, "hi", "111.000") == "123.456"
    assert calls[-1]["thread_ts"] == "111.000"
    assert calls[-1]["username"] == "bot"


def _speak_with_approval() -> SkillMeta:
    return SkillMeta(
        name="speak",
        description="",
        argument_hint="",
        model=None,
        path=Path("."),
        declarations=[
            Declaration(name="RUN_IT", run=("true",), approval=True),
        ],
    )


def test_approval_declaration_is_proposed_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #9313."""
    posted: list[str] = []
    hint = "CUSTOM HINT FOR APPROVAL"
    monkeypatch.setattr(
        "mltgnt.config.language._current",
        replace(EN, patrol_approval_hint=hint),
    )
    registry = {
        "observe": _meta("observe", run=("python",)),
        "speak": _speak_with_approval(),
    }
    run_approved_calls: list = []

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return _speak_outcome('PATROL_TARGETS: ["t:1"]\nbody\nRUN_IT: go', registry)

    def post(job, text, thread=None):
        posted.append(text)
        return "post-approval"

    def run_approved(job, line, idem):
        run_approved_calls.append((line, idem))
        return DeclarationResult(status="done", text="x")

    audit_path = tmp_path / "jobs" / "audit.jsonl"
    ok, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill,
        post=post,
        run_approved=run_approved,
        skill_registry=registry,
    ))
    assert ok
    assert run_approved_calls == []
    assert hint in posted[0]
    assert "not run (approval required)" not in posted[0]
    approvals = load_approvals(tmp_path / "state", "patrol", datetime(2026, 12, 8, 14, 0, tzinfo=TZ))
    assert len(approvals) == 1
    assert approvals[0].status == "pending"
    assert approvals[0].post_id == "post-approval"
    assert approvals[0].targets[0].id == "t:1"
    posts = load_state(
        tmp_path / "state", "patrol", datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    ).posts.posts
    assert approvals[0].expires_at == posts[0].ack_until
    audits = [
        json.loads(row)
        for row in audit_path.read_text(encoding="utf-8").strip().splitlines()
        if json.loads(row).get("event_type") == "patrol_approval"
    ]
    line = audits[0]
    assert line["action"] == "proposed"
    assert "payload" not in line


def _proposing_run_skill(
    registry: dict[str, SkillMeta],
    proposals: int = 1,
):
    remaining = proposals

    def run_skill(job):
        nonlocal remaining
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        if remaining > 0:
            remaining -= 1
            return _speak_outcome(
                'PATROL_TARGETS: ["t:1"]\nbody\nRUN_IT: go',
                registry,
            )
        return Outcome.ok("PATROL_TARGETS: []\n")

    return run_skill


def _approval_registry() -> dict[str, SkillMeta]:
    return {
        "observe": _meta("observe", run=("python",)),
        "speak": _speak_with_approval(),
    }


def test_proposal_post_carries_approval_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #9470 AC-1."""
    monkeypatch.setattr("mltgnt.config.language._current", EN)
    posted: list[str] = []

    def post(job, text, thread=None):
        posted.append(text)
        return "post-approval"

    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    ok, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=_proposing_run_skill(_approval_registry()),
        post=post,
        skill_registry=_approval_registry(),
        now=now,
    ))

    assert ok
    (appr,) = load_approvals(tmp_path / "state", "patrol", now)
    assert re.fullmatch(r"[A-HJKMNP-Z2-9]{4}", appr.approval_id)
    assert f"OK {appr.approval_id}" in posted[0]


def test_custom_hint_without_placeholder_is_appended_verbatim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #9470 AC-6."""
    hint = "Say yes {if} you {want} this."
    monkeypatch.setattr(
        "mltgnt.config.language._current",
        replace(EN, patrol_approval_hint=hint),
    )
    posted: list[str] = []

    def post(job, text, thread=None):
        posted.append(text)
        return "post-approval"

    ok, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=_proposing_run_skill(_approval_registry()),
        post=post,
        skill_registry=_approval_registry(),
    ))

    assert ok
    assert posted[0].endswith(f"\n\n{hint}")


def test_approved_result_and_audit_carry_approval_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #9470 AC-7."""
    from mltgnt.patrol.state import set_approval_status

    monkeypatch.setattr("mltgnt.config.language._current", EN)
    posted: list[str] = []

    def post(job, text, thread=None):
        posted.append(text)
        return "post-approval"

    def run_approved(job, line, idem):
        return DeclarationResult(status="done", text="ran ok")

    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    run_skill = _proposing_run_skill(_approval_registry())
    for step in range(2):
        if step == 1:
            set_approval_status(
                tmp_path / "state", "patrol", "post-approval", "approved", now
            )
        ok, _ = _unpack_patrol(_run_with_mocks(
            tmp_path,
            skill_runner=run_skill,
            post=post,
            run_approved=run_approved,
            skill_registry=_approval_registry(),
            now=now,
        ))
        assert ok

    (appr,) = load_approvals(tmp_path / "state", "patrol", now)
    assert posted[-1] == f"[{appr.approval_id}] ran ok"
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    audits = {
        row["action"]: row["approval_id"]
        for row in map(json.loads, audit_path.read_text(encoding="utf-8").splitlines())
        if row.get("event_type") == "patrol_approval"
    }
    assert audits == {"proposed": appr.approval_id, "done": appr.approval_id}


def test_approved_proposal_runs_when_post_id_has_dollar(tmp_path: Path) -> None:
    """Issue #9948 AC3."""
    from mltgnt.patrol.rules import PatrolApproval, PostTargetSnapshot
    from mltgnt.patrol.state import record_approval
    from mltgnt.scheduler.actions.skill import run_approved_declaration

    post_id = "matrix.ops:$abc"
    idem = f"patrol:patrol:approval:{post_id}"
    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    record_approval(
        tmp_path / "state",
        "patrol",
        PatrolApproval(
            approval_id="AB2C",
            post_id=post_id,
            thread_id=post_id,
            space="room-a",
            skill="speak",
            declaration="RUN_IT",
            payload="go",
            targets=(PostTargetSnapshot("t:1", "sig1"),),
            created_at=now,
            expires_at=now.replace(hour=23),
            status="approved",
        ),
        now,
    )
    registry = {
        "observe": _meta("observe", run=("python",)),
        "speak": _speak_with_approval(),
    }
    run_job_calls: list[str] = []
    posted: list[tuple[str, str | None]] = []

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\npatrol body\n')

    def post(job, text, thread=None):
        posted.append((text, thread))
        return "post-x"

    def run_approved(job, line, idem_key):
        return run_approved_declaration(
            job,
            line,
            idempotency_key=idem_key,
            repo_root=tmp_path,
            default_tz="Asia/Tokyo",
        )

    def fake_run_job(cmd, engine, model, timeout, idempotency_key, jd, ed):
        del cmd, engine, model, timeout, jd, ed
        run_job_calls.append(idempotency_key)
        return Outcome.ok('{"text": "executed"}')

    with patch(
        "mltgnt.bridges.ghdag_bridge.run_job",
        side_effect=fake_run_job,
    ):
        ok, _ = _unpack_patrol(_run_with_mocks(
            tmp_path,
            skill_runner=run_skill,
            post=post,
            run_approved=run_approved,
            skill_registry=registry,
            now=now,
        ))
    assert ok
    assert run_job_calls == [idem]
    assert ("[AB2C] executed", post_id) in posted
    assert ("patrol body", None) in posted
    assert load_approvals(tmp_path / "state", "patrol", now)[0].status == "done"


def test_approved_proposal_runs_once_and_replies_in_thread(tmp_path: Path) -> None:
    """Issue #9313."""
    from mltgnt.patrol.rules import PatrolApproval, PostTargetSnapshot
    from mltgnt.patrol.state import record_approval

    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    record_approval(
        tmp_path / "state",
        "patrol",
        PatrolApproval(
            approval_id="AB2C",
            post_id="post-1",
            thread_id="post-1",
            space="room-a",
            skill="speak",
            declaration="RUN_IT",
            payload="go",
            targets=(PostTargetSnapshot("t:1", "sig1"),),
            created_at=now,
            expires_at=now.replace(hour=23),
            status="approved",
        ),
        now,
    )
    registry = {
        "observe": _meta("observe", run=("python",)),
        "speak": _speak_with_approval(),
    }
    calls: list[tuple] = []
    posted: list[tuple[str, str | None]] = []

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: []\n')

    def post(job, text, thread=None):
        posted.append((text, thread))
        return "post-x"

    def run_approved(job, line, idem):
        calls.append((line.declaration.name, idem))
        return DeclarationResult(status="done", text="ran ok")

    ok, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill,
        post=post,
        run_approved=run_approved,
        skill_registry=registry,
        now=now,
    ))
    assert ok
    assert calls == [("RUN_IT", "patrol:patrol:approval:post-1")]
    assert posted == [("[AB2C] ran ok", "post-1")]
    approvals = load_approvals(tmp_path / "state", "patrol", now)
    assert approvals[0].status == "done"

    ok2, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill,
        post=post,
        run_approved=run_approved,
        skill_registry=registry,
        now=now,
    ))
    assert ok2
    assert len(calls) == 1


def test_failed_approved_proposal_is_not_retried(tmp_path: Path) -> None:
    """Issue #9313."""
    from mltgnt.patrol.rules import PatrolApproval, PostTargetSnapshot
    from mltgnt.patrol.state import record_approval

    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    record_approval(
        tmp_path / "state",
        "patrol",
        PatrolApproval(
            approval_id="AB2C",
            post_id="post-1",
            thread_id="post-1",
            space="room-a",
            skill="speak",
            declaration="RUN_IT",
            payload="go",
            targets=(PostTargetSnapshot("t:1", "sig1"),),
            created_at=now,
            expires_at=now.replace(hour=23),
            status="approved",
        ),
        now,
    )
    registry = {
        "observe": _meta("observe", run=("python",)),
        "speak": _speak_with_approval(),
    }
    calls = 0
    posted: list[tuple[str, str | None]] = []

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok()

    def post(job, text, thread=None):
        posted.append((text, thread))
        return "p"

    def run_approved(job, line, idem):
        nonlocal calls
        calls += 1
        return DeclarationResult(status="failed", detail="boom")

    ok, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill,
        post=post,
        run_approved=run_approved,
        skill_registry=registry,
        now=now,
    ))
    assert ok
    assert posted == [("[AB2C] RUN_IT: failed", "post-1")]
    assert load_approvals(tmp_path / "state", "patrol", now)[0].status == "failed"

    ok2, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill,
        post=post,
        run_approved=run_approved,
        skill_registry=registry,
        now=now,
    ))
    assert ok2
    assert calls == 1


def test_two_approval_declarations_retry_with_guidance(tmp_path: Path) -> None:
    """Issue #9313."""
    registry = {
        "observe": _meta("observe", run=("python",)),
        "speak": _speak_with_approval(),
    }
    speak_inputs: list[str] = []

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        speak_inputs.append(job.upstream_output or "")
        if len(speak_inputs) == 1:
            return _speak_outcome(
                'PATROL_TARGETS: ["t:1"]\nhi\nRUN_IT: a\nRUN_IT: b',
                registry,
            )
        return _speak_outcome(
            'PATROL_TARGETS: ["t:1"]\nhi\nRUN_IT: a',
            registry,
        )

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill, skill_registry=registry))
    assert ok
    assert len(speak_inputs) == 2
    assert "PATROL_VIOLATION: approval_count" in speak_inputs[1]
    assert "Declare at most one approval-required action" in speak_inputs[1]


def test_scheduler_patrol_keeps_approval_lines_and_runs_approved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #9313; Issue #9791 AC1."""
    from mltgnt.patrol.state import set_approval_status

    fixed_now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now if tz is None else fixed_now.astimezone(tz)

    monkeypatch.setattr(
        "mltgnt.scheduler.actions.patrol.datetime", _FixedDatetime
    )

    persona_dir = tmp_path / "agents"
    persona_dir.mkdir(parents=True)
    (persona_dir / "alice.md").write_text(
        "---\npersona:\n  name: alice\nops:\n  engine: claude\n  model: m\n---\n\nP",
        encoding="utf-8",
    )
    (tmp_path / "jobs" / "done").mkdir(parents=True, exist_ok=True)
    for name, run in (("observe", ("true",)), ("speak", ())):
        skill_dir = tmp_path / "skills" / name
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d\n---\n\nbody",
            encoding="utf-8",
        )

    posted: list[tuple[str, str | None]] = []

    class FakeMedia:
        def post(self, text, space, thread=None, *, extra=None):
            posted.append((text, thread))
            return "id-prop"

        def update(self, message_id, text):
            return False

        def set_status(self, message_id, status):
            return False

    speak_n = 0
    _RUN = "mltgnt.bridges.ghdag_bridge.run_job_with_reply"

    def fake_run_job_with_reply(
        prompt,
        engine,
        model,
        timeout,
        idempotency_key,
        jobs_dir,
        exec_done_dir,
        **kwargs,
    ):
        nonlocal speak_n
        del prompt, model, timeout, idempotency_key, jobs_dir, exec_done_dir, kwargs
        if engine == "shell":
            return Outcome.ok(_observation_json()), None
        speak_n += 1
        if speak_n > 1:
            return Outcome.ok("PATROL_TARGETS: []\n"), None
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\npropose\nRUN_IT: x\n'), None

    run_decl_calls: list[dict] = []

    def fake_run_declaration(line, **kwargs):
        run_decl_calls.append({"declaration": line.declaration.name, **kwargs})
        return DeclarationResult(status="done", text="executed")

    monkeypatch.setattr(_RUN, fake_run_job_with_reply)
    monkeypatch.setattr(
        "mltgnt.skill.declarations.run_declaration", fake_run_declaration
    )

    sch = PersonaScheduler(
        FakeMedia(),
        state_dir=tmp_path / "state",
        jobs=[],
        notify_channel_resolver=lambda _j: "room-a",
        repo_root=tmp_path,
        persona_dir=persona_dir,
    )
    observe_path = tmp_path / "skills" / "observe" / "SKILL.md"
    speak_path = tmp_path / "skills" / "speak" / "SKILL.md"
    sch._skill_registry = {
        "observe": replace(_meta("observe", run=("true",)), path=observe_path),
        "speak": replace(_speak_with_approval(), path=speak_path),
    }
    job = _patrol_job()

    first = sch.execute_action(job)
    assert isinstance(first, Outcome)
    assert first.outcome == "ok"
    assert len(posted) == 1
    assert "not run (approval required)" not in posted[0][0]
    assert "RUN_IT" not in posted[0][0]
    assert run_decl_calls == []
    approvals = load_approvals(tmp_path / "state", "patrol", fixed_now)
    assert [(a.post_id, a.status) for a in approvals] == [("id-prop", "pending")]
    approval_id = approvals[0].approval_id

    set_approval_status(
        tmp_path / "state", "patrol", "id-prop", "approved", fixed_now
    )
    second = sch.execute_action(job)
    assert isinstance(second, Outcome)
    assert second.outcome == "ok"
    assert len(run_decl_calls) == 1
    call = run_decl_calls[0]
    assert call["declaration"] == "RUN_IT"
    assert call["approved"] is True
    assert call["idempotency_key"] == "patrol:patrol:approval:id-prop"
    assert call["context"]["job_id"] == "patrol"
    assert (f"[{approval_id}] executed", "id-prop") in posted
    assert load_approvals(tmp_path / "state", "patrol", fixed_now)[0].status == "done"


def _repeat_patrol_job() -> ScheduleJob:
    job = _patrol_job()
    args = dict(job.action_args)
    args["quiet"] = {
        **args["quiet"],
        "between_posts_min": 1,
        "per_target_daily_cap": 5,
        "daily_cap": 5,
    }
    return replace(job, action_args=args)


def _post_three_times(tmp_path: Path) -> list[tuple[str, str | None]]:
    ids = iter(["root", "reply-1", "reply-2"])
    posted: list[tuple[str, str | None]] = []

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nbody')

    def post(job, text, thread=None):
        posted.append((text, thread))
        return next(ids)

    start = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    for i in range(3):
        ok, msg = _unpack_patrol(_run_with_mocks(
            tmp_path,
            skill_runner=run_skill,
            post=post,
            job=_repeat_patrol_job(),
            now=start + timedelta(minutes=10 * i),
        ))
        assert ok, msg
    return posted


def test_second_post_records_root_thread_id(tmp_path: Path) -> None:
    """Issue #9402 AC-1."""
    posted = _post_three_times(tmp_path)

    assert posted[1][1] == "root"
    posts = load_state(
        tmp_path / "state", "patrol", datetime(2026, 12, 8, 15, 0, tzinfo=TZ)
    ).posts.posts
    assert (posts[1].post_id, posts[1].thread_id) == ("reply-1", "root")


def test_third_post_threads_to_root(tmp_path: Path) -> None:
    """Issue #9402 AC-2."""
    posted = _post_three_times(tmp_path)

    assert [thread for _text, thread in posted] == [None, "root", "root"]


def test_approved_proposal_result_posts_to_root_thread(tmp_path: Path) -> None:
    """Issue #9402 AC-9."""
    from mltgnt.patrol.rules import PatrolApproval, PostTargetSnapshot
    from mltgnt.patrol.state import record_approval

    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    record_approval(
        tmp_path / "state",
        "patrol",
        PatrolApproval(
            approval_id="AB2C",
            post_id="reply-1",
            thread_id="root",
            space="room-a",
            skill="speak",
            declaration="RUN_IT",
            payload="go",
            targets=(PostTargetSnapshot("t:1", "sig1"),),
            created_at=now,
            expires_at=now.replace(hour=23),
            status="approved",
        ),
        now,
    )
    posted: list[tuple[str, str | None]] = []

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok("PATROL_TARGETS: []\n")

    def post(job, text, thread=None):
        posted.append((text, thread))
        return "post-x"

    ok, _ = _unpack_patrol(_run_with_mocks(
        tmp_path,
        skill_runner=run_skill,
        post=post,
        skill_registry={
            "observe": _meta("observe", run=("python",)),
            "speak": _speak_with_approval(),
        },
        now=now,
    ))

    assert ok
    assert posted == [("[AB2C] done", "root")]
    assert load_approvals(tmp_path / "state", "patrol", now)[0].status == "done"


def test_patrol_rejects_speak_skill_with_runless_declaration(tmp_path: Path) -> None:
    """Issue #9705 AC21."""
    speak = SkillMeta(
        name="speak",
        description="",
        argument_hint="",
        model=None,
        path=Path("."),
        declarations=[Declaration(name="LATER", run=(), payload="text")],
    )

    def skill_runner(_job):
        return Outcome.ok()

    result = _run_with_mocks(
        tmp_path,
        skill_runner=skill_runner,
        skill_registry={
            "observe": _meta("observe", run=("python",)),
            "speak": speak,
        },
    )
    assert result.outcome == "failed"
    assert result.code == "USAGE_ERROR"
    assert "LATER" in (result.detail or "")


def test_patrol_stores_native_thread_id_from_composite_post_id(tmp_path: Path) -> None:
    """Issue #9899 AC7."""
    from mltgnt.patrol import ack_reply_result

    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nbody')

    def post(job, text, thread=None):
        return "C1:100.0"

    ok, _ = _unpack_patrol(
        _run_with_mocks(tmp_path, skill_runner=run_skill, post=post, now=now)
    )
    assert ok
    state = load_state(tmp_path / "state", "patrol", now)
    rec = state.posts.posts[-1]
    assert rec.post_id == "C1:100.0"
    assert rec.thread_id == "100.0"
    result = ack_reply_result(tmp_path / "state", "patrol", "room-a", "100.0", now, text="ok")
    assert result.target_ids == frozenset({"t:1"})


def test_patrol_keeps_bare_post_id_as_thread_id(tmp_path: Path) -> None:
    """Issue #9899 AC8."""
    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)

    def run_skill(job):
        if job.action_args.get("skill") == "observe":
            return Outcome.ok(_observation_json())
        return Outcome.ok('PATROL_TARGETS: ["t:1"]\nbody')

    ok, _ = _unpack_patrol(_run_with_mocks(tmp_path, skill_runner=run_skill, now=now))
    assert ok
    state = load_state(tmp_path / "state", "patrol", now)
    rec = state.posts.posts[-1]
    assert rec.post_id == "post-1"
    assert rec.thread_id == "post-1"


def _seed_room_a_post_on_thread(
    tmp_path: Path,
    *,
    space: str,
    thread_id: str,
    now: datetime,
    job_id: str = "patrol",
) -> Path:
    from mltgnt.patrol.rules import PostTargetSnapshot, QuietConfig
    from mltgnt.patrol.state import record_post

    record_post(
        tmp_path / "state",
        job_id,
        space=space,
        post_id=thread_id,
        thread_id=thread_id,
        posted_at=now,
        targets=(PostTargetSnapshot("t:1", "sig1"),),
        urgent_only=False,
        config=QuietConfig.defaults(),
        now=now,
    )
    return tmp_path / "state"


def _patrol_outside_active_hours() -> datetime:
    return datetime(2026, 12, 8, 6, 0, tzinfo=TZ)


def test_patrol_applies_slack_inbox_thread_reply_as_same_day_ack(
    tmp_path: Path,
) -> None:
    """Issue #10199 AC1."""
    from mltgnt.media._core.reply_recorder import record_thread_replies
    from mltgnt.media.slack import inbound as slack_inbound

    thread = "100.0"
    now = _patrol_outside_active_hours()
    _seed_room_a_post_on_thread(tmp_path, space="C1", thread_id=thread, now=now)
    reply_ts = f"{now.timestamp() + 1:.6f}"
    inbox = tmp_path / "inbox"
    record_thread_replies(inbox)(
        slack_inbound.to_media_event(
            {
                "type": "message",
                "channel": "C1",
                "user": "U1",
                "text": "seen",
                "ts": reply_ts,
                "thread_ts": thread,
            }
        )
    )

    def run_skill(job):
        raise AssertionError(f"skill_runner called for {job.action_args}")

    ok, _ = _unpack_patrol(
        _run_with_mocks(
            tmp_path,
            skill_runner=run_skill,
            inbox_dir=inbox,
            now=now,
            skill_registry={
                "observe": _meta("observe", run=("python",)),
                "speak": _meta("speak"),
            },
        )
    )
    assert ok
    st = load_state(tmp_path / "state", "patrol", now)
    assert {a.target_id for a in st.acks.acks} == {"t:1"}


def test_patrol_applies_webchat_inbox_thread_reply_as_same_day_ack(
    tmp_path: Path,
) -> None:
    """Issue #10199 AC1."""
    from mltgnt.media._core.reply_recorder import record_thread_replies
    from mltgnt.media._core.types import MediaEvent

    thread = "msg-root"
    now = _patrol_outside_active_hours()
    _seed_room_a_post_on_thread(
        tmp_path, space="room1", thread_id=thread, now=now
    )
    inbox = tmp_path / "inbox"
    record_thread_replies(inbox)(
        MediaEvent(
            space_id="room1",
            conversation_id="room1:msg-root",
            message_id="room1:msg-2",
            author="user",
            text="ack",
            raw={
                "text": "ack",
                "thread_ts": thread,
                "ts": f"{now.timestamp() + 1:.6f}",
            },
        )
    )

    job = replace(_patrol_job(), slack_channel="room1")

    def space_for_room1(_j):
        return "room1"

    audit_path = tmp_path / "jobs" / "audit.jsonl"
    registry = {
        "observe": _meta("observe", run=("python",)),
        "speak": _meta("speak"),
    }
    result = run_patrol_action(
        job,
        skill_runner=lambda _job: (_ for _ in ()).throw(
            AssertionError("skill_runner called")
        ),
        post=lambda *_a, **_k: "post-1",
        record_memory=None,
        state_dir=tmp_path / "state",
        audit_path=audit_path,
        skill_registry=registry,
        default_tz="Asia/Tokyo",
        space_for_job=space_for_room1,
        run_approved=_noop_run_approved,
        now=now,
        inbox_dir=inbox,
    )
    assert result.outcome == "ok"
    st = load_state(tmp_path / "state", "patrol", now)
    assert {a.target_id for a in st.acks.acks} == {"t:1"}


@pytest.mark.parametrize(
    ("reply_text", "expected_status"),
    [
        ("ok ID-msg-1", "done"),
        ("cancel ID-msg-1", "rejected"),
    ],
)
def test_patrol_inbox_reply_changes_pending_proposal_status(
    tmp_path: Path,
    reply_text: str,
    expected_status: str,
) -> None:
    """Issue #10199 AC3."""
    from mltgnt.media._core.reply_recorder import record_thread_replies
    from mltgnt.media._core.types import MediaEvent
    from mltgnt.patrol.rules import PatrolApproval, PostTargetSnapshot
    from mltgnt.patrol.state import record_approval

    now = _patrol_outside_active_hours()
    thread = "msg-1"
    _seed_room_a_post_on_thread(
        tmp_path, space="room1", thread_id=thread, now=now
    )
    record_approval(
        tmp_path / "state",
        "patrol",
        PatrolApproval(
            approval_id="ID-msg-1",
            post_id=thread,
            thread_id=thread,
            space="room1",
            skill="speak",
            declaration="RUN_IT",
            payload="x",
            targets=(PostTargetSnapshot("t:1", "sig1"),),
            created_at=now,
            expires_at=now.replace(hour=23),
            status="pending",
        ),
        now,
    )
    inbox = tmp_path / "inbox"
    record_thread_replies(inbox)(
        MediaEvent(
            space_id="room1",
            conversation_id="room1:msg-1",
            message_id="room1:msg-2",
            author="user",
            text=reply_text,
            raw={
                "text": reply_text,
                "thread_ts": thread,
                "ts": f"{now.timestamp() + 1:.6f}",
            },
        )
    )
    job = replace(_patrol_job(), slack_channel="room1")
    result = run_patrol_action(
        job,
        skill_runner=lambda _job: (_ for _ in ()).throw(
            AssertionError("skill_runner called")
        ),
        post=lambda *_a, **_k: "post-x",
        record_memory=None,
        state_dir=tmp_path / "state",
        audit_path=tmp_path / "jobs" / "audit.jsonl",
        skill_registry={
            "observe": _meta("observe", run=("python",)),
            "speak": _speak_with_approval(),
        },
        default_tz="Asia/Tokyo",
        space_for_job=lambda _j: "room1",
        run_approved=_noop_run_approved,
        now=now,
        inbox_dir=inbox,
    )
    assert result.outcome == "ok"
    assert load_approvals(tmp_path / "state", "patrol", now)[0].status == expected_status


def test_patrol_without_inbox_dir_leaves_inbox_offsets_file_absent(
    tmp_path: Path,
) -> None:
    """Issue #10199."""
    now = _patrol_outside_active_hours()

    def run_skill(job):
        raise AssertionError("skill_runner should not run outside active hours")

    ok, _ = _unpack_patrol(
        _run_with_mocks(tmp_path, skill_runner=run_skill, now=now, inbox_dir=None)
    )
    assert ok
    offsets = tmp_path / "state" / "patrol" / "patrol" / "inbox-offsets.json"
    assert not offsets.is_file()

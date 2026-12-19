"""Tests for PersonaScheduler memory recording (Issue #9382)."""
from __future__ import annotations

import json
import os
import threading
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory._format import format_timestamp
from mltgnt.memory.turn_records import SCHEDULED_SOURCE_TAG, scheduled_dedupe_base
from mltgnt.scheduler import PersonaScheduler
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.outcome import Outcome


def test_record_to_memory_uses_memory_owned_strings(tmp_path: Path) -> None:
    """Issue #9382 AC-7."""
    calls: list[tuple[tuple, dict]] = []

    def append_memory_fn(*args, **kwargs):
        calls.append((args, kwargs))
        return True

    job = ScheduleJob.from_dict(
        {
            "id": "sched-job",
            "mode": "scheduled",
            "action": "fake",
            "notify": "slack_custom",
            "slack_channel": "C1",
            "every_day_at": "10:00",
            "persona": "persona-a",
            "memory": True,
        }
    )
    fired_at = datetime(2026, 12, 10, 9, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[job],
        append_memory_fn=append_memory_fn,
    )
    sch._record_to_memory(job, "done text", True, fired_at)

    ts = format_timestamp(fired_at)
    base = scheduled_dedupe_base(job.id, fired_at)
    assert len(calls) == 2
    assert calls[0] == (
        ("persona-a", "user", "[schedule task: sched-job]", ts),
        {"source_tag": SCHEDULED_SOURCE_TAG, "dedupe_key": f"{base}:user"},
    )
    assert calls[1] == (
        ("persona-a", "assistant", "done text", ts),
        {"source_tag": SCHEDULED_SOURCE_TAG, "dedupe_key": f"{base}:assistant"},
    )


def test_record_to_memory_values_are_stored_by_memory(tmp_path: Path) -> None:
    """Issue #9386: the scheduler's callback values are accepted by the memory entry point."""
    from functools import partial

    from mltgnt.config import MemoryConfig
    from mltgnt.memory import append_memory_entry, read_memory_entries

    cfg = MemoryConfig(chat_dir=tmp_path / "chat", commit_debounce_sec=None)
    job = ScheduleJob.from_dict(
        {
            "id": "sched-job",
            "mode": "scheduled",
            "action": "fake",
            "notify": "slack_custom",
            "slack_channel": "C1",
            "every_day_at": "10:00",
            "persona": "persona-a",
            "memory": True,
        }
    )
    fired_at = datetime(2026, 12, 10, 9, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[job],
        append_memory_fn=partial(append_memory_entry, cfg),
    )
    sch._record_to_memory(job, "done text", True, fired_at)

    entries = read_memory_entries(cfg, "persona-a")
    assert [(e.role, e.source, e.ts) for e in entries] == [
        ("user", "scheduled", fired_at),
        ("assistant", "scheduled", fired_at),
    ]


def test_registers_memory_reflect_with_chat_memory_dir(tmp_path: Path) -> None:
    """Issue #9562: memory_reflect registers when chat_memory_dir is set."""
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    config = MemoryConfig(
        chat_dir=tmp_path,
        chat_memory_dir=mem_dir,
        use_dream_summary=False,
        commit_debounce_sec=None,
    )
    job = ScheduleJob.from_dict(
        {
            "id": "reflect",
            "mode": "scheduled",
            "action": "memory_reflect",
            "notify": "silent",
            "every_day_at": "10:00",
        }
    )
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[],
        memory_config=config,
        repo_root=tmp_path,
    )
    from mltgnt.skill.outcome import Outcome

    result = sch.execute_action(job)
    assert isinstance(result, Outcome)
    assert result.outcome == "ok"

    bare = PersonaScheduler(slack=None, state_dir=tmp_path / "state2", jobs=[])
    with pytest.raises(ValueError):
        bare.execute_action(job)


def _scheduled_hold_job(job_id: str = "running_job") -> ScheduleJob:
    return ScheduleJob.from_dict(
        {
            "id": job_id,
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "hold",
            "notify": "silent",
        }
    )


def test_spawn_job_writes_running_file_while_running(tmp_path: Path) -> None:
    """Issue #9595 AC1."""
    job = _scheduled_hold_job()
    entered = threading.Event()
    release = threading.Event()
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[job])

    def hold_action(_j: ScheduleJob) -> Outcome:
        entered.set()
        release.wait()
        return Outcome.ok()

    sch.register_action("hold", hold_action)
    sch.reload_jobs()
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 6, 1), on_finish=finished.set)
    assert entered.wait()
    running_path = sch.paths.running_path(job.id)
    assert running_path.is_file()
    payload = json.loads(running_path.read_text(encoding="utf-8"))
    assert payload["job_id"] == job.id
    assert payload["pid"] == os.getpid()
    datetime.fromisoformat(payload["started_at"])
    release.set()
    assert finished.wait()
    assert not running_path.is_file()


def test_spawn_job_removes_running_file_on_success(tmp_path: Path) -> None:
    """Issue #9595 AC2."""
    job = ScheduleJob.from_dict(
        {
            "id": "running_job",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "noop",
            "notify": "silent",
        }
    )
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[job])
    sch.reload_jobs()
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 6, 1), on_finish=finished.set)
    assert finished.wait()
    assert not sch.paths.running_path(job.id).is_file()


def test_spawn_job_removes_running_file_on_exception(tmp_path: Path) -> None:
    """Issue #9595 AC3."""
    job = ScheduleJob.from_dict(
        {
            "id": "boom",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "boom",
            "notify": "silent",
        }
    )
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[job])

    def boom_action(_j: ScheduleJob) -> Outcome:
        raise RuntimeError("boom")

    sch.register_action("boom", boom_action)
    sch.reload_jobs()
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 6, 1), on_finish=finished.set)
    assert finished.wait()
    assert not sch.paths.running_path(job.id).is_file()


def test_start_background_removes_running_file_of_other_pid(tmp_path: Path) -> None:
    """Issue #9595 AC4."""
    state_dir = tmp_path / "state"
    job = _scheduled_hold_job("bg")
    sch = PersonaScheduler(slack=None, state_dir=state_dir, jobs=[job])
    stale = state_dir / "running" / "old.json"
    stale.parent.mkdir(parents=True)
    stale.write_text(
        json.dumps({"job_id": "old", "pid": os.getpid() + 1}),
        encoding="utf-8",
    )
    sch.start_background()
    try:
        assert not stale.is_file()
    finally:
        sch.stop()


def test_start_background_removes_running_file_with_non_object_json(
    tmp_path: Path,
) -> None:
    """Issue #9595: a running file whose JSON is not an object is treated as stale."""
    state_dir = tmp_path / "state"
    sch = PersonaScheduler(slack=None, state_dir=state_dir, jobs=[])
    bad = state_dir / "running" / "bad.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("[1, 2]", encoding="utf-8")
    sch.start_background()
    try:
        assert not bad.is_file()
    finally:
        sch.stop()


def test_start_background_keeps_running_file_of_own_pid(tmp_path: Path) -> None:
    """Issue #9595 AC5."""
    state_dir = tmp_path / "state"
    job = _scheduled_hold_job("bg_own")
    sch = PersonaScheduler(slack=None, state_dir=state_dir, jobs=[job])
    mine = state_dir / "running" / "mine.json"
    mine.parent.mkdir(parents=True)
    mine.write_text(
        json.dumps({"job_id": "mine", "pid": os.getpid()}),
        encoding="utf-8",
    )
    sch.start_background()
    try:
        assert mine.is_file()
    finally:
        sch.stop()


def test_spawn_job_runs_when_running_dir_is_not_writable(tmp_path: Path) -> None:
    """Issue #9595 AC6."""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    running_file = state_dir / "running"
    running_file.write_text("not a directory", encoding="utf-8")
    job = ScheduleJob.from_dict(
        {
            "id": "running_job",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "count_once",
            "notify": "silent",
        }
    )
    calls: list[str] = []
    sch = PersonaScheduler(slack=None, state_dir=state_dir, jobs=[job])
    sch.register_action(
        "count_once", lambda j: (calls.append(j.id), Outcome.ok())[1]
    )
    sch.reload_jobs()
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 6, 1), on_finish=finished.set)
    assert finished.wait()
    assert calls == [job.id]
    done = sch.paths.done_path(job.id, date(2026, 6, 1))
    assert done.is_file()


def _skill_meta_with_markers(
    tmp_path: Path,
    name: str,
    status_markers: list[str],
    *,
    declarations: list | None = None,
):
    from mltgnt.skill.models import ProducesSpec, SkillMeta

    skill_dir = tmp_path / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        f"---\nname: {name}\ndescription: t\nskill_io: v1\n---\n\nbody",
        encoding="utf-8",
    )
    decls = declarations or []
    return SkillMeta(
        name=name,
        description="t",
        argument_hint="",
        model=None,
        path=skill_file,
        skill_io="v1",
        produces=ProducesSpec(status_markers=list(status_markers)),
        declarations=decls,
    )


def _scheduled_skill_job(skill_name: str, job_id: str = "sched_skill") -> ScheduleJob:
    return ScheduleJob.from_dict(
        {
            "id": job_id,
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "skill",
            "notify": "slack_custom",
            "slack_channel": "C1",
            "action_args": {"skill": skill_name},
        }
    )


class _FakeSlack:
    def __init__(self) -> None:
        self.posts: list[str] = []

    def post(self, text: str, channel: str, thread_ts=None, extra=None) -> str:
        self.posts.append(text)
        return "msg-id"


def test_spawn_job_strips_trailing_accepted_from_skill_post(
    tmp_path: Path,
) -> None:
    """Issue #9681 AC1."""
    skill_name = "report-skill"
    meta = _skill_meta_with_markers(tmp_path, skill_name, ["ACCEPTED"])
    job = _scheduled_skill_job(skill_name)
    slack = _FakeSlack()
    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    sch._skill_registry = {skill_name: meta}
    sch.execute_action = lambda _j: Outcome.ok(  # type: ignore[method-assign]
        "report body", status="ACCEPTED"
    )
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 8, 1), on_finish=finished.set)
    assert finished.wait()
    assert slack.posts == ["report body"]


def test_spawn_job_does_not_post_when_only_status_line_remains(
    tmp_path: Path,
) -> None:
    """Issue #9681 AC2."""
    skill_name = "quiet-skill"
    meta = _skill_meta_with_markers(tmp_path, skill_name, ["ACCEPTED"])
    job = _scheduled_skill_job(skill_name)
    slack = _FakeSlack()
    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    sch._skill_registry = {skill_name: meta}
    sch.execute_action = lambda _j: Outcome.ok("", status="ACCEPTED")  # type: ignore[method-assign]
    finished = threading.Event()
    d = date(2026, 8, 2)
    sch._spawn_job(job, d, on_finish=finished.set)
    assert finished.wait()
    assert slack.posts == []
    assert sch.paths.done_path(job.id, d).is_file()


def test_spawn_job_moves_rejected_prefix_reason_into_posted_body(
    tmp_path: Path,
) -> None:
    """Issue #9681 AC3."""
    skill_name = "reject-skill"
    meta = _skill_meta_with_markers(tmp_path, skill_name, ["REJECTED"])
    job = _scheduled_skill_job(skill_name)
    slack = _FakeSlack()
    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    sch._skill_registry = {skill_name: meta}
    sch.execute_action = lambda _j: Outcome.ok(  # type: ignore[method-assign]
        "missing argument", status="REJECTED"
    )
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 8, 3), on_finish=finished.set)
    assert finished.wait()
    assert slack.posts == ["missing argument"]


def test_spawn_job_chain_and_memory_use_stripped_skill_body(
    tmp_path: Path,
) -> None:
    """Issue #9681 AC5."""
    skill_name = "upstream-skill"
    meta = _skill_meta_with_markers(tmp_path, skill_name, ["ACCEPTED"])
    upstream = ScheduleJob.from_dict(
        {
            "id": "upstream",
            "mode": "interval",
            "interval_minutes": 10,
            "action": "skill",
            "notify": "slack_custom",
            "slack_channel": "C1",
            "action_args": {"skill": skill_name},
            "persona": "persona-a",
            "memory": True,
        }
    )
    downstream = ScheduleJob.from_dict(
        {
            "id": "downstream",
            "mode": "chained",
            "chain_every_run": True,
            "depends_on": ["upstream"],
            "action": "capture",
            "notify": "silent",
        }
    )
    memory_calls: list[str] = []
    chain_outputs: list[str] = []

    def append_memory_fn(*args, **kwargs):
        if args[1] == "assistant":
            memory_calls.append(args[2])
        return True

    sch = PersonaScheduler(
        slack=_FakeSlack(),
        state_dir=tmp_path / "state",
        jobs=[upstream, downstream],
        repo_root=tmp_path,
        append_memory_fn=append_memory_fn,
    )
    sch._skill_registry = {skill_name: meta}
    sch.execute_action = lambda _j: Outcome.ok(  # type: ignore[method-assign]
        "report body", status="ACCEPTED"
    )
    orig_fire = sch._fire_chain_every_run

    def track_chain(up: ScheduleJob, d: date, output: str) -> None:
        chain_outputs.append(output)
        orig_fire(up, d, output)

    sch._fire_chain_every_run = track_chain  # type: ignore[method-assign]
    finished = threading.Event()
    sch._spawn_job(upstream, date(2026, 8, 4), on_finish=finished.set)
    assert finished.wait()
    assert chain_outputs == ["report body"]
    assert memory_calls == ["report body"]


def test_spawn_job_leaves_registered_action_status_line_in_post(
    tmp_path: Path,
) -> None:
    """Issue #9681 AC9."""
    job = ScheduleJob.from_dict(
        {
            "id": "host_action",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "host_custom",
            "notify": "slack_custom",
            "slack_channel": "C1",
        }
    )
    slack = _FakeSlack()
    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    sch.register_action(
        "host_custom", lambda _j: Outcome.ok("report body\nACCEPTED")
    )
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 8, 5), on_finish=finished.set)
    assert finished.wait()
    assert slack.posts == ["report body\nACCEPTED"]


def test_spawn_job_keeps_declaration_marker_line_when_names_overlap(
    tmp_path: Path,
) -> None:
    """Issue #9681 AC10."""
    from mltgnt.skill.models import Declaration

    skill_name = "note-skill"
    meta = _skill_meta_with_markers(
        tmp_path,
        skill_name,
        ["NOTE_SAVE"],
        declarations=[Declaration(name="NOTE_SAVE", run=("true",))],
    )
    job = _scheduled_skill_job(skill_name)
    slack = _FakeSlack()
    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    sch._skill_registry = {skill_name: meta}
    sch.execute_action = lambda _j: Outcome.ok(  # type: ignore[method-assign]
        "NOTE_SAVE: unreadable payload"
    )
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 8, 6), on_finish=finished.set)
    assert finished.wait()
    assert slack.posts == ["NOTE_SAVE: unreadable payload"]


def test_spawn_job_invokes_runless_declaration_receiver_before_post(
    tmp_path: Path,
) -> None:
    """Issue #9705 AC15."""
    from mltgnt.skill.declarations import DeclaredLine
    from mltgnt.skill.models import Declaration
    from mltgnt.skill.outcome import Outcome

    skill_name = "later-skill"
    decl = Declaration(name="LATER", run=(), payload="text")
    meta = _skill_meta_with_markers(
        tmp_path,
        skill_name,
        ["ACCEPTED"],
        declarations=[decl],
    )
    job = _scheduled_skill_job(skill_name)
    slack = _FakeSlack()
    calls: list[str] = []

    def receiver(_job: ScheduleJob, line: DeclaredLine) -> None:
        assert line.payload == "x"
        calls.append(line.payload)

    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
        declaration_receivers={"LATER": receiver},
    )
    sch._skill_registry = {skill_name: meta}
    line = DeclaredLine(
        skill=skill_name,
        skill_dir=meta.path.parent,
        declaration=decl,
        payload="x",
        raw="LATER: x",
    )
    sch.execute_action = lambda _j: Outcome.ok(  # type: ignore[method-assign]
        "body",
        status="ACCEPTED",
        declarations=(line,),
    )
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 12, 12), on_finish=finished.set)
    assert finished.wait()
    assert calls == ["x"]
    assert slack.posts == ["body"]


def test_start_background_does_not_raise_on_broken_schedule_yaml(
    tmp_path: Path,
) -> None:
    bad_yaml = tmp_path / "schedule.yaml"
    bad_yaml.write_text(":\n  bad: [\n", encoding="utf-8")
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        yaml_path=bad_yaml,
    )
    sch.start_background()
    try:
        assert sch._thread is not None
        assert sch._thread.is_alive()
    finally:
        sch.stop()


def test_start_background_raises_when_runless_declaration_has_no_receiver(
    tmp_path: Path,
) -> None:
    """Issue #9705 AC16."""
    from mltgnt.skill.declarations import DeclarationError

    skill_name = "later-skill"
    _write_decl_skill_without_receiver(tmp_path, skill_name)
    job = _scheduled_skill_job(skill_name)
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    with pytest.raises(DeclarationError) as exc:
        sch.start_background()
    assert "LATER" in "\n".join(exc.value.reasons)
    assert sch._thread is None


def test_missing_declaration_receivers_lists_runless_declaration_without_receiver(
    tmp_path: Path,
) -> None:
    """Issue #10261 AC1."""
    skill_name = "later-skill"
    _write_decl_skill_without_receiver(tmp_path, skill_name)
    job = _scheduled_skill_job(skill_name)
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    missing = sch.missing_declaration_receivers()
    assert len(missing) == 1
    assert "LATER" in missing[0]
    assert job.id in missing[0]
    assert sch._thread is None


def test_missing_declaration_receivers_empty_when_receivers_registered(
    tmp_path: Path,
) -> None:
    """Issue #10261 AC2."""
    skill_name = "later-skill"
    _write_decl_skill_without_receiver(tmp_path, skill_name)
    job = _scheduled_skill_job(skill_name)
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
        declaration_receivers={"LATER": lambda _j, _line: None},
    )
    assert sch.missing_declaration_receivers() == []


def test_missing_declaration_receivers_raises_config_error_on_broken_yaml(
    tmp_path: Path,
) -> None:
    """Issue #10261 AC3."""
    from mltgnt.exceptions import ConfigError

    bad_yaml = tmp_path / "schedule.yaml"
    bad_yaml.write_text(":\n  bad: [\n", encoding="utf-8")
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        yaml_path=bad_yaml,
    )
    with pytest.raises(ConfigError):
        sch.missing_declaration_receivers()


def test_spawn_job_posts_declaration_failed_when_receiver_raises(
    tmp_path: Path,
) -> None:
    """Issue #9705 AC17."""
    from mltgnt.skill.declarations import DeclaredLine
    from mltgnt.skill.models import Declaration
    from mltgnt.skill.outcome import Outcome

    skill_name = "later-skill"
    decl = Declaration(name="LATER", run=(), payload="text")
    meta = _skill_meta_with_markers(
        tmp_path,
        skill_name,
        ["ACCEPTED"],
        declarations=[decl],
    )
    job = _scheduled_skill_job(skill_name)
    slack = _FakeSlack()

    def receiver(_job: ScheduleJob, _line: DeclaredLine) -> None:
        raise RuntimeError("boom")

    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
        declaration_receivers={"LATER": receiver},
    )
    sch._skill_registry = {skill_name: meta}
    line = DeclaredLine(
        skill=skill_name,
        skill_dir=meta.path.parent,
        declaration=decl,
        payload="x",
        raw="LATER: x",
    )
    sch.execute_action = lambda _j: Outcome.ok(  # type: ignore[method-assign]
        "body",
        declarations=(line,),
    )
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 12, 13), on_finish=finished.set)
    assert finished.wait()
    assert slack.posts
    assert "DECLARATION_FAILED" in slack.posts[0]


def test_spawn_job_skipped_outcome_does_not_post(tmp_path: Path) -> None:
    """Issue #9705 AC18."""
    from mltgnt.skill.outcome import Outcome

    skill_name = "demo"
    meta = _skill_meta_with_markers(tmp_path, skill_name, ["ACCEPTED"])
    job = _scheduled_skill_job(skill_name)
    slack = _FakeSlack()
    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    sch._skill_registry = {skill_name: meta}
    sch.execute_action = lambda _j: Outcome.skipped("NOTHING")  # type: ignore[method-assign]
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 12, 14), on_finish=finished.set)
    assert finished.wait()
    assert slack.posts == []


def test_spawn_job_failed_outcome_posts_code_and_output_tail(
    tmp_path: Path,
) -> None:
    """Issue #9705 AC19."""
    from mltgnt.skill.outcome import Outcome

    job = _scheduled_skill_job("demo")
    slack = _FakeSlack()
    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    detail = "x" * 1000
    sch.execute_action = lambda _j: Outcome.failed(  # type: ignore[method-assign]
        "FAILED_EXIT", detail
    )
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 12, 15), on_finish=finished.set)
    assert finished.wait()
    assert "FAILED_EXIT" in slack.posts[0]
    assert detail[-400:][-20:] in slack.posts[0]


def test_spawn_job_tuple_action_is_contract_violation(tmp_path: Path) -> None:
    """AC2: a tuple from an action is P5 CONTRACT_VIOLATION, never posted as a body."""
    job = ScheduleJob.from_dict(
        {
            "id": "custom",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "custom",
            "notify": "slack_custom",
            "slack_channel": "C1",
        }
    )
    slack = _FakeSlack()
    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    sch.register_action("custom", lambda _j: (True, "x"))  # type: ignore[arg-type, return-value]
    finished = threading.Event()
    d = date(2026, 12, 16)
    sch._spawn_job(job, d, on_finish=finished.set)
    assert finished.wait()
    assert len(slack.posts) == 1
    assert "Job failed" in slack.posts[0]
    assert "CONTRACT_VIOLATION" in slack.posts[0]
    assert "P5: action returned tuple" in slack.posts[0]
    assert slack.posts[0] != "x"
    assert sch.paths.failed_path(job.id, d).is_file()
    assert not sch.paths.done_path(job.id, d).is_file()


def _memory_job() -> ScheduleJob:
    return ScheduleJob.from_dict(
        {
            "id": "mem_job",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "custom",
            "notify": "slack_custom",
            "slack_channel": "C1",
            "persona": "persona-a",
            "memory": True,
        }
    )


def _run_memory_job(tmp_path: Path, result: Outcome) -> tuple[list[str], list[tuple]]:
    job = _memory_job()
    slack = _FakeSlack()
    memory_calls: list[tuple] = []

    def append_memory_fn(*args, **kwargs):
        memory_calls.append(args)
        return True

    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
        append_memory_fn=append_memory_fn,
    )
    sch.register_action("custom", lambda _j: result)
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 12, 17), on_finish=finished.set)
    assert finished.wait()
    return slack.posts, memory_calls


def test_spawn_job_empty_body_does_not_post_or_record_memory(tmp_path: Path) -> None:
    """AC14: an empty success body writes nothing to chat and nothing to memory."""
    posts, memory_calls = _run_memory_job(tmp_path, Outcome.ok(""))
    assert posts == []
    assert memory_calls == []


def test_spawn_job_non_empty_body_is_recorded_to_memory(tmp_path: Path) -> None:
    """AC14: a body is still recorded (user line plus assistant line)."""
    posts, memory_calls = _run_memory_job(tmp_path, Outcome.ok("all good"))
    assert posts == ["all good"]
    assert [c[1] for c in memory_calls] == ["user", "assistant"]
    assert memory_calls[1][2] == "all good"


def _script_skill_meta(
    tmp_path: Path,
    name: str,
    status_markers: list[str],
):
    from mltgnt.skill.models import ProducesSpec, SkillMeta

    skill_dir = tmp_path / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    markers = ", ".join(status_markers)
    skill_file.write_text(
        f"---\nname: {name}\ndescription: t\nskill_io: v1\n"
        f"run: [\"true\"]\nproduces:\n  status_markers: [{markers}]\n---\n\nbody",
        encoding="utf-8",
    )
    return SkillMeta(
        name=name,
        description="t",
        argument_hint="",
        model=None,
        path=skill_file,
        skill_io="v1",
        produces=ProducesSpec(status_markers=list(status_markers)),
        run=("true",),
    )


def test_scheduled_script_skill_pipeline_skipped_skips_post_memory_and_dep(
    tmp_path: Path,
) -> None:
    """Issue #9708 AC4."""
    from unittest.mock import patch

    from mltgnt.skill.outcome import Outcome

    skill_name = "script-skip"
    _script_skill_meta(tmp_path, skill_name, ["DONE"])
    (tmp_path / "jobs" / "done").mkdir(parents=True, exist_ok=True)
    upstream = ScheduleJob.from_dict(
        {
            "id": "upstream_skip",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "skill",
            "notify": "slack_custom",
            "slack_channel": "C1",
            "memory": True,
            "persona": "persona-a",
            "action_args": {"skill": skill_name},
        }
    )
    downstream = ScheduleJob.from_dict(
        {
            "id": "downstream_skip",
            "mode": "scheduled",
            "every_day_at": "11:00",
            "action": "noop",
            "notify": "silent",
            "depends_on": ["upstream_skip"],
        }
    )
    memory_calls: list[tuple] = []

    def append_memory_fn(*args, **kwargs):
        memory_calls.append(args)
        return True

    slack = _FakeSlack()
    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[upstream, downstream],
        repo_root=tmp_path,
        append_memory_fn=append_memory_fn,
    )
    sch.reload_jobs()
    run_job = "mltgnt.bridges.ghdag_bridge.run_job_with_reply"
    finished = threading.Event()
    d = date(2026, 12, 14)
    with patch(
        run_job,
        side_effect=lambda *a, **k: (
            Outcome.ok("no new items\nPIPELINE_STATUS: SKIPPED"),
            None,
        ),
    ):
        sch._spawn_job(upstream, d, on_finish=finished.set)
        assert finished.wait()

    assert slack.posts == []
    assert memory_calls == []
    assert sch.paths.skipped_path(upstream.id, d).is_file()
    assert not sch.paths.done_path(upstream.id, d).is_file()

    now = datetime(2026, 12, 14, 11, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
    with patch.object(sch, "execute_action") as mock_exec:
        sch.tick(now)

    mock_exec.assert_not_called()
    assert sch.paths.skipped_path(downstream.id, d).is_file()


def test_chain_every_run_not_fired_when_upstream_emits_pipeline_skipped(
    tmp_path: Path,
) -> None:
    """Issue #9708 AC5."""
    from unittest.mock import patch

    from mltgnt.skill.outcome import Outcome

    skill_name = "interval-skip"
    meta = _script_skill_meta(tmp_path, skill_name, ["DONE"])
    (tmp_path / "jobs" / "done").mkdir(parents=True, exist_ok=True)
    upstream = ScheduleJob.from_dict(
        {
            "id": "check",
            "mode": "interval",
            "interval_minutes": 10,
            "action": "skill",
            "notify": "silent",
            "action_args": {"skill": skill_name},
        }
    )
    dependent = ScheduleJob.from_dict(
        {
            "id": "act",
            "mode": "chained",
            "chain_every_run": True,
            "depends_on": ["check"],
            "action": "capture",
            "notify": "silent",
        }
    )
    capture_runs: list[int] = []
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[upstream, dependent],
        repo_root=tmp_path,
    )
    sch._skill_registry = {skill_name: meta}
    sch.register_action(
        "capture",
        lambda _job: (capture_runs.append(1), Outcome.ok())[1],
    )
    sch.reload_jobs()
    run_job = "mltgnt.bridges.ghdag_bridge.run_job_with_reply"
    upstream_finished = threading.Event()
    original_spawn = sch._spawn_job

    def spawn_with_wait(job, d, on_finish=None, upstream_output=None):
        def done():
            if on_finish:
                on_finish()
            if job.id == "check":
                upstream_finished.set()

        original_spawn(
            job,
            d,
            on_finish=done,
            upstream_output=upstream_output,
        )

    sch._spawn_job = spawn_with_wait  # type: ignore[method-assign]
    with patch(
        run_job,
        side_effect=lambda *a, **k: (Outcome.ok("PIPELINE_STATUS: SKIPPED"), None),
    ):
        sch.tick(datetime(2026, 4, 17, 10, 0, tzinfo=ZoneInfo("Asia/Tokyo")))

    assert upstream_finished.wait()
    assert capture_runs == []


def test_patrol_inbox_dir_connects_inbound_hook_to_patrol_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #10199 AC6."""
    from mltgnt.media._core.reply_recorder import record_thread_replies
    from mltgnt.media.slack import inbound as slack_inbound
    from mltgnt.patrol.rules import PostTargetSnapshot, QuietConfig
    from mltgnt.patrol.state import load_state, record_post
    from mltgnt.skill.models import SkillMeta

    tz = ZoneInfo("Asia/Tokyo")
    fixed_now = datetime(2026, 12, 8, 6, 0, tzinfo=tz)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now if tz is None else fixed_now.astimezone(tz)

    monkeypatch.setattr("mltgnt.scheduler.actions.patrol.datetime", _FixedDatetime)

    state_dir = tmp_path / "state"
    inbox = tmp_path / "inbox"
    thread = "100.0"
    record_post(
        state_dir,
        "patrol",
        space="C1",
        post_id=thread,
        thread_id=thread,
        posted_at=fixed_now,
        targets=(PostTargetSnapshot("t:1", "sig1"),),
        urgent_only=False,
        config=QuietConfig.defaults(),
        now=fixed_now,
    )
    record_thread_replies(inbox)(
        slack_inbound.to_media_event(
            {
                "type": "message",
                "channel": "C1",
                "user": "U1",
                "text": "seen",
                "ts": f"{fixed_now.timestamp() + 1:.6f}",
                "thread_ts": thread,
            }
        )
    )
    job = ScheduleJob.from_dict(
        {
            "id": "patrol",
            "mode": "interval",
            "interval_minutes": 10,
            "action": "patrol",
            "notify": "slack_custom",
            "slack_channel": "C1",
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
    registry = {
        "observe": SkillMeta(
            name="observe",
            description="",
            argument_hint="",
            model=None,
            path=Path("."),
            run=("python",),
        ),
        "speak": SkillMeta(
            name="speak",
            description="",
            argument_hint="",
            model=None,
            path=Path("."),
        ),
    }
    sch = PersonaScheduler(
        slack=None,
        state_dir=state_dir,
        jobs=[job],
        repo_root=tmp_path,
        notify_channel_resolver=lambda _j: "C1",
        patrol_inbox_dir=inbox,
    )
    sch._skill_registry = registry

    result = sch.execute_action(job)
    assert result.outcome == "ok"
    st = load_state(state_dir, "patrol", fixed_now)
    assert {a.target_id for a in st.acks.acks} == {"t:1"}


def _write_run_skill(repo_root: Path, name: str) -> None:
    skill_dir = repo_root / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f'---\nname: {name}\ndescription: test\nrun: ["true"]\n---\n\nbody\n',
        encoding="utf-8",
    )


def _write_decl_skill_without_receiver(repo_root: Path, name: str) -> None:
    skill_dir = repo_root / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"""---
name: {name}
description: test
run: ["true"]
declarations:
  - name: LATER
    payload: text
---

body
""",
        encoding="utf-8",
    )


def _yaml_skill_job(job_id: str, skill_name: str) -> str:
    return f"""  - id: {job_id}
    enabled: true
    mode: scheduled
    every_day_at: '09:00'
    action: skill
    notify: silent
    action_args:
      skill: {skill_name}
"""


def test_reload_jobs_rediscovers_skills_added_after_start(tmp_path: Path) -> None:
    """Issue #10233 AC1."""
    yaml_path = tmp_path / "schedule.yaml"
    yaml_path.write_text("jobs: []\n", encoding="utf-8")
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        yaml_path=yaml_path,
        repo_root=tmp_path,
    )

    _write_run_skill(tmp_path, "late-skill")
    yaml_path.write_text(
        "jobs:\n" + _yaml_skill_job("late_job", "late-skill"),
        encoding="utf-8",
    )
    sch.reload_jobs()

    assert "late-skill" in sch._skill_registry
    assert [j.id for j in sch._jobs] == ["late_job"]


def test_reload_jobs_keeps_old_skills_when_declaration_receiver_missing(
    tmp_path: Path,
) -> None:
    """Issue #10233 AC2."""
    yaml_path = tmp_path / "schedule.yaml"
    _write_run_skill(tmp_path, "old-skill")
    yaml_path.write_text(
        "jobs:\n" + _yaml_skill_job("old_job", "old-skill"),
        encoding="utf-8",
    )
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        yaml_path=yaml_path,
        repo_root=tmp_path,
    )
    sch.reload_jobs()

    _write_decl_skill_without_receiver(tmp_path, "decl-skill")
    yaml_path.write_text(
        "jobs:\n"
        + _yaml_skill_job("old_job", "old-skill")
        + _yaml_skill_job("decl_job", "decl-skill"),
        encoding="utf-8",
    )
    sch.reload_jobs()

    assert "decl-skill" not in sch._skill_registry
    assert [j.id for j in sch._jobs] == ["old_job"]


def test_reload_jobs_keeps_old_skills_on_yaml_error(tmp_path: Path) -> None:
    """Issue #10233 AC3."""
    yaml_path = tmp_path / "schedule.yaml"
    _write_run_skill(tmp_path, "old-skill")
    yaml_path.write_text(
        "jobs:\n" + _yaml_skill_job("old_job", "old-skill"),
        encoding="utf-8",
    )
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        yaml_path=yaml_path,
        repo_root=tmp_path,
    )
    sch.reload_jobs()

    _write_run_skill(tmp_path, "new-skill")
    yaml_path.write_text("jobs:\n  - id: [:\n", encoding="utf-8")
    sch.reload_jobs()

    assert "new-skill" not in sch._skill_registry
    assert [j.id for j in sch._jobs] == ["old_job"]


def test_every_week_on_single_string_fires_only_on_that_day(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #10342 AC1."""
    job = ScheduleJob.from_dict({
        "id": "weekly_mon",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "every_week_on": "monday",
        "action": "noop",
        "notify": "silent",
    })
    assert job.every_week_on == ("monday",)
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    sch.reload_jobs()
    spawned: list[tuple[str, date]] = []

    def capture_spawn(j: ScheduleJob, d: date, **kwargs: object) -> None:
        spawned.append((j.id, d))

    monkeypatch.setattr(sch, "_spawn_job", capture_spawn)

    sch.tick(datetime(2026, 12, 14, 10, 0, tzinfo=ZoneInfo("Asia/Tokyo")))
    assert spawned == [("weekly_mon", date(2026, 12, 14))]

    spawned.clear()
    sch.tick(datetime(2026, 12, 15, 10, 0, tzinfo=ZoneInfo("Asia/Tokyo")))
    assert spawned == []


_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]


def test_every_week_on_weekdays_scheduled_skips_weekend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #10342 AC2."""
    job = ScheduleJob.from_dict({
        "id": "weekday_sched",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "every_week_on": _WEEKDAYS,
        "action": "noop",
        "notify": "silent",
    })
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    sch.reload_jobs()
    spawned: list[tuple[str, date]] = []

    def capture_spawn(j: ScheduleJob, d: date, **kwargs: object) -> None:
        spawned.append((j.id, d))

    monkeypatch.setattr(sch, "_spawn_job", capture_spawn)

    for day in range(14, 19):
        spawned.clear()
        sch.tick(datetime(2026, 12, day, 10, 0, tzinfo=ZoneInfo("Asia/Tokyo")))
        assert spawned == [("weekday_sched", date(2026, 12, day))]

    for day in (19, 20):
        spawned.clear()
        sch.tick(datetime(2026, 12, day, 10, 0, tzinfo=ZoneInfo("Asia/Tokyo")))
        assert spawned == []


def test_every_week_on_weekdays_fuzzy_window_skips_weekend_without_missed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #10342 AC3."""
    job = ScheduleJob.from_dict({
        "id": "weekday_fuzzy",
        "mode": "fuzzy_window",
        "window_start": "09:00",
        "window_end": "11:00",
        "fuzzy_method": "hash",
        "on_window_missed": "notify",
        "notify": "slack_custom",
        "slack_channel": "C1",
        "every_week_on": _WEEKDAYS,
        "action": "noop",
    })
    slack = _FakeSlack()
    sch = PersonaScheduler(
        slack=slack,
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
    )
    sch.reload_jobs()
    spawned: list[tuple[str, date]] = []

    def capture_spawn(j: ScheduleJob, d: date, **kwargs: object) -> None:
        spawned.append((j.id, d))

    monkeypatch.setattr(sch, "_spawn_job", capture_spawn)

    monday = date(2026, 12, 14)
    sch.tick(datetime(2026, 12, 14, 11, 0, tzinfo=ZoneInfo("Asia/Tokyo")))
    assert spawned == [("weekday_fuzzy", monday)]

    saturday = date(2026, 12, 19)
    posts_before = len(slack.posts)
    spawned.clear()
    sch.tick(datetime(2026, 12, 19, 11, 0, tzinfo=ZoneInfo("Asia/Tokyo")))
    sch.tick(datetime(2026, 12, 19, 12, 0, tzinfo=ZoneInfo("Asia/Tokyo")))
    assert spawned == []
    assert not sch.paths.missed_path(job.id, saturday).is_file()
    assert not sch.paths.planned_path(job.id, saturday).is_file()
    assert len(slack.posts) == posts_before

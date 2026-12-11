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
    ok, _msg = sch.execute_action(job)
    assert ok is True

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

    def hold_action(_j: ScheduleJob) -> tuple[bool, str]:
        entered.set()
        release.wait(timeout=5)
        return True, ""

    sch.register_action("hold", hold_action)
    sch.reload_jobs()
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 6, 1), on_finish=finished.set)
    assert entered.wait(timeout=5)
    running_path = sch.paths.running_path(job.id)
    assert running_path.is_file()
    payload = json.loads(running_path.read_text(encoding="utf-8"))
    assert payload["job_id"] == job.id
    assert payload["pid"] == os.getpid()
    datetime.fromisoformat(payload["started_at"])
    release.set()
    assert finished.wait(timeout=5)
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
    assert finished.wait(timeout=5)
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

    def boom_action(_j: ScheduleJob) -> tuple[bool, str]:
        raise RuntimeError("boom")

    sch.register_action("boom", boom_action)
    sch.reload_jobs()
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 6, 1), on_finish=finished.set)
    assert finished.wait(timeout=5)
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
        "count_once", lambda j: (calls.append(j.id) or True, "")
    )
    sch.reload_jobs()
    finished = threading.Event()
    sch._spawn_job(job, date(2026, 6, 1), on_finish=finished.set)
    assert finished.wait(timeout=5)
    assert calls == [job.id]
    done = sch.paths.done_path(job.id, date(2026, 6, 1))
    assert done.is_file()

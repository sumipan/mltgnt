from __future__ import annotations

import dataclasses
import threading
from datetime import datetime, timezone

import pytest

from mltgnt.config import MemoryConfig, SchedulerConfig
from mltgnt.exceptions import ConfigError, ScheduleConfigError
from mltgnt.skill.outcome import Outcome
from mltgnt.scheduler import PersonaScheduler, ScheduleJob, load_schedule_jobs

_BASE = {"id": "a", "mode": "interval", "action": "noop", "interval_minutes": 5}


def test_scheduler_config_requires_timezone(tmp_path):
    with pytest.raises(TypeError, match="timezone"):
        SchedulerConfig(schedule_yaml=tmp_path / "s.yaml", state_dir=tmp_path)


def test_memory_config_has_no_timezone():
    assert "timezone" not in {f.name for f in dataclasses.fields(MemoryConfig)}


def test_scheduler_without_timezone_raises(tmp_path):
    with pytest.raises(ConfigError, match=r"SchedulerConfig\.timezone"):
        PersonaScheduler(None, state_dir=tmp_path, jobs=[])


def test_scheduler_builds_with_timezone(tmp_path):
    PersonaScheduler(None, state_dir=tmp_path, jobs=[], timezone="UTC")
    cfg = SchedulerConfig(schedule_yaml=tmp_path / "s.yaml", state_dir=tmp_path, timezone="UTC")
    PersonaScheduler(None, config=cfg, jobs=[])


def test_scheduler_invalid_timezone(tmp_path):
    with pytest.raises(ConfigError, match="No/Such_Zone"):
        PersonaScheduler(None, state_dir=tmp_path, jobs=[], timezone="No/Such_Zone")
    with pytest.raises(ConfigError):
        PersonaScheduler(None, state_dir=tmp_path, jobs=[], timezone="")


def test_load_schedule_jobs_requires_default_timezone(tmp_path):
    with pytest.raises(TypeError, match="default_timezone"):
        load_schedule_jobs(tmp_path / "s.yaml")


def test_from_dict_requires_default_timezone():
    with pytest.raises(TypeError, match="default_timezone"):
        ScheduleJob.from_dict(dict(_BASE))


def test_job_key_overrides_default(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(
        "jobs:\n"
        "  - id: a\n    mode: interval\n    action: noop\n    interval_minutes: 5\n"
        "    timezone: Europe/Paris\n"
        "  - id: b\n    mode: interval\n    action: noop\n    interval_minutes: 5\n",
        encoding="utf-8",
    )
    jobs = load_schedule_jobs(path, default_timezone="UTC")
    assert [j.timezone for j in jobs] == ["Europe/Paris", "UTC"]


def test_from_dict_invalid_timezone():
    with pytest.raises(ScheduleConfigError) as ei:
        ScheduleJob.from_dict({**_BASE, "timezone": "No/Such_Zone"}, default_timezone="UTC")
    assert ei.value.code == "SCHEDULE_INVALID"
    assert "job a" in str(ei.value)
    assert "timezone" in str(ei.value)


def test_from_dict_empty_timezone():
    with pytest.raises(ScheduleConfigError):
        ScheduleJob.from_dict(dict(_BASE), default_timezone="")


def test_schedule_job_requires_timezone():
    with pytest.raises(TypeError, match="timezone"):
        ScheduleJob(id="a", mode="interval", action="noop", notify="silent")


def test_scheduled_job_runs_in_scheduler_timezone(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(
        "jobs:\n  - id: daily\n    mode: scheduled\n    action: skill\n"
        "    action_args: {probe: rec}\n"
        '    every_day_at: "09:00"\n',
        encoding="utf-8",
    )
    calls = []
    ran = threading.Event()

    def rec(job):
        calls.append(job.id)
        ran.set()
        return Outcome.ok("done")

    sched = PersonaScheduler(
        None,
        state_dir=tmp_path / "state",
        yaml_path=path,
        timezone="UTC",
    )
    sched._actions["skill"] = rec
    sched.reload_jobs()
    sched.tick(datetime(2030, 1, 1, 9, 0, tzinfo=timezone.utc))
    assert ran.wait(5)
    assert calls == ["daily"]

"""Dependents find the upstream run by the date the upstream wrote its mark under."""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from mltgnt.scheduler import PersonaScheduler
from mltgnt.scheduler.state import SchedulePaths
from mltgnt.skill.outcome import Outcome

BRISBANE = "Australia/Brisbane"


def utc(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2030, 1, day, hour, minute, 0, tzinfo=UTC)


def job_yaml(job_id: str, **kw) -> str:
    fields = {
        "id": job_id,
        "action": "skill",
        "action_args": {"skill": "x"},
        "notify": "silent",
        "on_window_missed": "silent",
    }
    fields.update(kw)
    return "".join(
        ("  - " if i == 0 else "    ") + f"{k}: {json.dumps(v)}\n"
        for i, (k, v) in enumerate(fields.items())
    )


UP = job_yaml("up", mode="scheduled", every_day_at="23:59", timezone="UTC")


def build(tmp_path: Path, *jobs: str):
    (tmp_path / "schedule.yaml").write_text("jobs:\n" + "".join(jobs), encoding="utf-8")
    sched = PersonaScheduler(
        None,
        state_dir=tmp_path / "state",
        yaml_path=tmp_path / "schedule.yaml",
        timezone="UTC",
        repo_root=tmp_path,
    )
    ran: list[str] = []
    sched._actions["skill"] = lambda job: ran.append(job.id) or Outcome.ok()
    sched.reload_jobs()
    return sched, ran


def paths_of(tmp_path: Path) -> SchedulePaths:
    return SchedulePaths(tmp_path / "state")


def tick(sched, when: datetime) -> None:
    sched.tick(when)
    for t in threading.enumerate():
        if t.name.startswith("sec-sched-"):
            t.join(timeout=10)


def settle_at(tmp_path: Path, job_id: str, d: date, when: datetime) -> None:
    """The mark is written by the run; say when the upstream finished."""
    path = paths_of(tmp_path).done_path(job_id, d)
    os.utime(path, (when.timestamp(), when.timestamp()))


def hourly(sched, start: datetime, end: datetime) -> None:
    when = start
    while when <= end:
        tick(sched, when)
        when += timedelta(hours=1)


def down_chained(tz: str) -> str:
    return job_yaml("down", mode="chained", depends_on=["up"], timezone=tz)


def test_chained_dependent_ahead_of_upstream_zone_runs_once_per_run(tmp_path):
    sched, ran = build(tmp_path, UP, down_chained(BRISBANE))
    tick(sched, utc(15, 23, 58))
    tick(sched, utc(15, 23, 59))
    assert ran == ["up"]
    settle_at(tmp_path, "up", date(2030, 1, 15), utc(16, 0, 0))
    hourly(sched, utc(16, 0, 1), utc(16, 20))
    assert ran == ["up", "down"]
    # A restart between the run and the next ticks changes nothing.
    sched2, ran2 = build(tmp_path, UP, down_chained(BRISBANE))
    hourly(sched2, utc(16, 21), utc(16, 23, 0))
    assert ran2 == []
    # The next upstream run serves the dependent once more.
    tick(sched2, utc(16, 23, 59))
    settle_at(tmp_path, "up", date(2030, 1, 16), utc(17, 0, 0))
    hourly(sched2, utc(17, 0, 1), utc(17, 6))
    assert ran2 == ["up", "down"]
    sched3, ran3 = build(tmp_path, UP, down_chained(BRISBANE))
    hourly(sched3, utc(17, 7), utc(17, 12))
    assert ran3 == []


def test_chained_dependent_of_run_crossing_midnight_runs_once(tmp_path):
    sched, ran = build(tmp_path, UP, down_chained("UTC"))
    tick(sched, utc(15, 23, 58))
    tick(sched, utc(15, 23, 59))
    settle_at(tmp_path, "up", date(2030, 1, 15), utc(16, 0, 1))
    sched2, ran2 = build(tmp_path, UP, down_chained("UTC"))
    hourly(sched2, utc(16, 0, 2), utc(16, 8))
    assert ran + ran2 == ["up", "down"]
    sched3, ran3 = build(tmp_path, UP, down_chained("UTC"))
    hourly(sched3, utc(16, 9), utc(16, 20))
    assert ran3 == []


def test_chained_dependent_ignores_upstream_marks_older_than_itself(tmp_path):
    paths = paths_of(tmp_path)
    mark = paths.done_path("up", date(2030, 1, 14))
    mark.parent.mkdir(parents=True)
    mark.write_text("ok\n")
    os.utime(mark, (utc(14, 23, 59).timestamp(),) * 2)
    sched, ran = build(tmp_path, UP, down_chained("UTC"))
    hourly(sched, utc(15, 8), utc(15, 12))
    assert ran == []


def test_scheduled_dependent_ahead_of_upstream_zone_runs_once(tmp_path):
    down = job_yaml(
        "down", mode="scheduled", every_day_at="10:30", depends_on=["up"], timezone=BRISBANE
    )
    sched, ran = build(tmp_path, UP, down)
    tick(sched, utc(15, 23, 58))
    tick(sched, utc(15, 23, 59))
    settle_at(tmp_path, "up", date(2030, 1, 15), utc(16, 0, 0))
    # 10:30 in Brisbane is 00:30 UTC.
    tick(sched, utc(16, 0, 30))
    assert ran == ["up", "down"]
    sched2, ran2 = build(tmp_path, UP, down)
    tick(sched2, utc(17, 0, 30))
    assert ran2 == []


def test_fuzzy_dependent_ahead_of_upstream_zone_runs_once(tmp_path):
    down = job_yaml(
        "down",
        mode="fuzzy_window",
        window_start="10:00",
        window_end="11:00",
        depends_on=["up"],
        timezone=BRISBANE,
    )
    sched, ran = build(tmp_path, UP, down)
    tick(sched, utc(15, 23, 58))
    tick(sched, utc(15, 23, 59))
    settle_at(tmp_path, "up", date(2030, 1, 15), utc(16, 0, 0))
    planned = paths_of(tmp_path).planned_path("down", date(2030, 1, 16))
    planned.parent.mkdir(parents=True, exist_ok=True)
    planned.write_text(json.dumps({"run_minute": 630}))
    tick(sched, utc(16, 0, 30))
    assert ran == ["up", "down"]
    tick(sched, utc(16, 0, 40))
    assert ran == ["up", "down"]


def test_scheduled_dependent_in_same_zone_after_run_crossing_midnight(tmp_path):
    down = job_yaml("down", mode="scheduled", every_day_at="09:00", depends_on=["up"], timezone="UTC")
    sched, ran = build(tmp_path, UP, down)
    tick(sched, utc(15, 23, 58))
    tick(sched, utc(15, 23, 59))
    settle_at(tmp_path, "up", date(2030, 1, 15), utc(16, 0, 1))
    tick(sched, utc(16, 9, 0))
    assert ran == ["up", "down"]
    tick(sched, utc(17, 9, 0))
    assert ran == ["up", "down"]


def test_same_zone_without_crossing_uses_unchanged_state_names(tmp_path):
    down = job_yaml("down", mode="scheduled", every_day_at="23:59", depends_on=["up"], timezone="UTC")
    up = job_yaml("up", mode="scheduled", every_day_at="09:00", timezone="UTC")
    sched, ran = build(tmp_path, up, down)
    tick(sched, utc(15, 8, 0))
    tick(sched, utc(15, 9, 0))
    tick(sched, utc(15, 23, 59))
    assert ran == ["up", "down"]
    paths = paths_of(tmp_path)
    assert paths.done_path("up", date(2030, 1, 15)).is_file()
    assert paths.done_path("down", date(2030, 1, 15)).is_file()


def test_daily_mark_round_trip_and_priority(tmp_path):
    paths = paths_of(tmp_path)
    d = date(2030, 1, 15)
    assert paths.read_mark("a", d) is None
    paths.done_path("a", d).parent.mkdir(parents=True)
    paths.done_path("a", d).write_text("ok\n")
    os.utime(paths.done_path("a", d), (utc(15, 9).timestamp(),) * 2)
    mark = paths.read_mark("a", d)
    assert mark is not None
    assert (mark.status, mark.settled_at) == ("done", utc(15, 9))
    assert mark.settled_at.tzinfo is not None
    paths.skipped_path("a", d).parent.mkdir(parents=True)
    paths.skipped_path("a", d).write_text("skipped\n")
    assert paths.read_mark("a", d).status == "skipped"
    paths.failed_path("a", d).parent.mkdir(parents=True)
    paths.failed_path("a", d).write_text("failed\n")
    assert paths.read_mark("a", d).status == "failed"

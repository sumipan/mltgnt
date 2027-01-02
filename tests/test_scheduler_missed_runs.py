"""A scheduled minute that passed without a start is reported as missed."""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from mltgnt.scheduler import PersonaScheduler
from mltgnt.scheduler.state import KnownJob, SchedulePaths
from mltgnt.skill.outcome import Outcome

DAY = date(2030, 1, 15)
PREV = date(2030, 1, 14)


def at(hour: int, minute: int, day: int = 15) -> datetime:
    return datetime(2030, 1, day, hour, minute, 0, tzinfo=UTC)


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def post(self, text, space, thread=None, *, extra=None):
        self.calls.append((text, space, thread, extra))
        return f"{space}:{len(self.calls)}"


def job_yaml(job_id: str, **kw) -> str:
    fields = {
        "id": job_id,
        "action": "skill",
        "action_args": {"skill": "x"},
        "notify": "post",
        "space": "C1",
        "mode": "scheduled",
        "every_day_at": "09:00",
        "on_window_missed": "notify",
    }
    fields.update(kw)
    if fields["notify"] != "post":
        del fields["space"]
    return "".join(
        ("  - " if i == 0 else "    ") + f"{k}: {json.dumps(v)}\n"
        for i, (k, v) in enumerate(fields.items())
    )


def build(tmp_path: Path, *jobs: str, client=None):
    (tmp_path / "schedule.yaml").write_text("jobs:\n" + "".join(jobs), encoding="utf-8")
    client = client if client is not None else FakeClient()
    sched = PersonaScheduler(
        client,
        state_dir=tmp_path / "state",
        yaml_path=tmp_path / "schedule.yaml",
        timezone="UTC",
        repo_root=tmp_path,
    )
    ran: list[str] = []
    sched._actions["skill"] = lambda job: ran.append(job.id) or Outcome.ok("ran")
    sched.reload_jobs()
    return sched, client, ran


def paths_of(tmp_path: Path) -> SchedulePaths:
    return SchedulePaths(tmp_path / "state")


def tick(sched, when: datetime) -> None:
    sched.tick(when)
    for t in threading.enumerate():
        if t.name.startswith("sec-sched-"):
            t.join(timeout=10)


def warnings_of(caplog):
    return [r for r in caplog.records if r.levelno == logging.WARNING and "missed" in r.getMessage()]


def test_tick_after_the_minute_reports_missed_notify(tmp_path, caplog):
    sched, client, ran = build(tmp_path, job_yaml("a"))
    tick(sched, at(8, 0))
    with caplog.at_level(logging.WARNING):
        tick(sched, at(9, 5))
        tick(sched, at(9, 6))
    assert ran == []
    assert paths_of(tmp_path).missed_path("a", DAY).is_file()
    assert len(client.calls) == 1
    (rec,) = warnings_of(caplog)
    assert "a" in rec.getMessage() and "09:00" in rec.getMessage()


@pytest.mark.parametrize("policy", ["notify", "silent", "mark_done"])
def test_policies(tmp_path, policy):
    sched, client, ran = build(tmp_path, job_yaml("a", on_window_missed=policy))
    tick(sched, at(8, 0))
    tick(sched, at(9, 5))
    paths = paths_of(tmp_path)
    assert paths.missed_path("a", DAY).is_file()
    assert len(client.calls) == (1 if policy == "notify" else 0)
    assert paths.done_path("a", DAY).is_file() == (policy == "mark_done")
    assert ran == []


def test_job_held_back_by_pending_dependency_is_reported(tmp_path):
    sched, client, ran = build(
        tmp_path,
        job_yaml("up", every_day_at="09:30", notify="silent"),
        job_yaml("a", depends_on=["up"]),
    )
    tick(sched, at(8, 0))
    tick(sched, at(9, 0))
    assert ran == []
    tick(sched, at(9, 5))
    assert paths_of(tmp_path).missed_path("a", DAY).is_file()
    assert len(client.calls) == 1


def test_restart_after_midnight_reports_previous_day(tmp_path):
    sched, client, _ = build(tmp_path, job_yaml("a", every_day_at="23:59"))
    tick(sched, at(23, 0, day=14))
    restarted, client2, ran = build(tmp_path, job_yaml("a", every_day_at="23:59"))
    tick(restarted, at(0, 30))
    assert paths_of(tmp_path).missed_path("a", PREV).is_file()
    assert not paths_of(tmp_path).missed_path("a", DAY).exists()
    assert len(client2.calls) == 1
    assert ran == []


def test_no_report_older_than_24_hours(tmp_path):
    sched, client, _ = build(tmp_path, job_yaml("a"))
    tick(sched, at(7, 0, day=14))
    tick(sched, at(10, 0))
    assert not paths_of(tmp_path).missed_path("a", PREV).exists()
    assert paths_of(tmp_path).missed_path("a", DAY).is_file()
    assert len(client.calls) == 1


def test_first_start_reports_nothing(tmp_path):
    sched, client, _ = build(tmp_path, job_yaml("a"))
    tick(sched, at(10, 0))
    assert not paths_of(tmp_path).missed_dir.exists()
    assert client.calls == []


def test_new_job_reports_nothing(tmp_path):
    sched, client, _ = build(tmp_path, job_yaml("old", every_day_at="09:30"))
    tick(sched, at(8, 0))
    write = tmp_path / "schedule.yaml"
    write.write_text(
        "jobs:\n" + job_yaml("old", every_day_at="09:30") + job_yaml("a"), encoding="utf-8"
    )
    sched.reload_jobs()
    tick(sched, at(10, 0))
    assert not paths_of(tmp_path).missed_path("a", DAY).exists()


def test_moved_job_reports_nothing(tmp_path):
    sched, client, _ = build(tmp_path, job_yaml("a", every_day_at="11:00"))
    tick(sched, at(8, 0))
    (tmp_path / "schedule.yaml").write_text("jobs:\n" + job_yaml("a"), encoding="utf-8")
    sched.reload_jobs()
    tick(sched, at(10, 0))
    assert not paths_of(tmp_path).missed_path("a", DAY).exists()
    assert client.calls == []


def test_running_job_reports_nothing(tmp_path):
    sched, client, _ = build(tmp_path, job_yaml("a"))
    tick(sched, at(8, 0))
    with sched._run_lock:
        sched._running.add("a")
    sched.tick(at(9, 1))
    assert not paths_of(tmp_path).missed_path("a", DAY).exists()
    assert client.calls == []


def test_excluded_weekday_reports_nothing(tmp_path):
    # 2030-01-15 is a Tuesday.
    sched, client, _ = build(tmp_path, job_yaml("a", every_week_on=["mon"]))
    tick(sched, at(8, 0))
    tick(sched, at(9, 5))
    assert not paths_of(tmp_path).missed_dir.exists()
    assert client.calls == []


def test_job_that_ran_is_not_reported(tmp_path):
    sched, client, ran = build(tmp_path, job_yaml("a", notify="silent"))
    tick(sched, at(8, 0))
    tick(sched, at(9, 0))
    tick(sched, at(9, 5))
    assert ran == ["a"]
    assert not paths_of(tmp_path).missed_dir.exists()


def test_known_record_round_trip(tmp_path):
    paths = paths_of(tmp_path)
    assert paths.read_known("a") is None
    known = KnownJob(every_day_at="09:00", timezone="UTC", since=at(8, 0))
    paths.write_known(known, "a")
    assert paths.read_known("a") == known
    assert json.loads(paths.known_path("a").read_text())["version"] == 1
    paths.write_known(KnownJob(None, "Asia/Tokyo", at(8, 1), job_id="b"))
    assert paths.read_known("b") == KnownJob(None, "Asia/Tokyo", at(8, 1))


def test_unreadable_known_record_warns_and_is_replaced(tmp_path, caplog):
    sched, client, _ = build(tmp_path, job_yaml("a"))
    path = paths_of(tmp_path).known_path("a")
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    with caplog.at_level(logging.WARNING):
        tick(sched, at(10, 0))
    assert any(str(path) in r.getMessage() for r in caplog.records)
    assert paths_of(tmp_path).read_known("a") is not None
    assert client.calls == []

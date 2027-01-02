"""Behaviour tests for PersonaScheduler firing, dependencies and settlement."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from datetime import date, datetime, timezone, UTC
from pathlib import Path

import pytest

from mltgnt.exceptions import MltgntError
from mltgnt.scheduler import PersonaScheduler
from mltgnt.scheduler.state import _PROCESS_TOKEN, SchedulePaths
from mltgnt.skill.outcome import Outcome

DAY = date(2030, 1, 15)


def at(hour: int, minute: int) -> datetime:
    return datetime(2030, 1, 15, hour, minute, 0, tzinfo=UTC)


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def post(self, text, space, thread=None, *, extra=None):
        self.calls.append((text, space, thread, extra))
        return f"{space}:{len(self.calls)}"

    @property
    def texts(self) -> list[str]:
        return [c[0] for c in self.calls]


class Probe:
    """Action that records the jobs it ran for and returns a fixed result."""

    def __init__(self, result=None, exc: Exception | None = None) -> None:
        self.result = result if result is not None else Outcome.ok()
        self.exc = exc
        self.ran: list[str] = []

    def __call__(self, job):
        self.ran.append(job.id)
        if self.exc is not None:
            raise self.exc
        return self.result


_PROBE_NAMES = ('probe', 'other')


def _as_skill(fields: dict) -> dict:
    """Route a probe name through ``action: skill``; the probe is plugged in by ``_plug``."""
    name = fields.get("action")
    if name in _PROBE_NAMES:
        fields["action"] = "skill"
        fields["action_args"] = {**fields.get("action_args", {}), "probe": name}
    return fields


def _plug(sched, actions) -> None:
    if not actions:
        return
    original = sched._actions["skill"]
    sched._actions["skill"] = lambda j: (
        actions[j.action_args["probe"]](j) if "probe" in j.action_args else original(j)
    )


def job_yaml(job_id: str, **kw) -> str:
    fields = {"id": job_id, "action": "probe", "notify": "silent"}
    fields.update(kw)
    _as_skill(fields)
    if fields.get("notify") == "post":
        fields.setdefault("space", "C1")
    lines = [f"  - {k}: {json.dumps(v)}" if i == 0 else f"    {k}: {json.dumps(v)}"
             for i, (k, v) in enumerate(fields.items())]
    return "\n".join(lines) + "\n"


def write_schedule(tmp_path: Path, *jobs: str) -> Path:
    path = tmp_path / "schedule.yaml"
    if jobs:
        path.write_text("jobs:\n" + "".join(jobs), encoding="utf-8")
    else:
        path.write_text("jobs: []\n", encoding="utf-8")
    return path


def build(tmp_path: Path, *jobs: str, actions=None, client=None, **kw):
    write_schedule(tmp_path, *jobs)
    client = client if client is not None else FakeClient()
    sched = PersonaScheduler(
        client,
        state_dir=tmp_path / "state",
        yaml_path=tmp_path / "schedule.yaml",
        timezone="UTC",
        repo_root=tmp_path,
        **kw,
    )
    _plug(sched, actions)
    sched.reload_jobs()
    return sched, client


def paths_of(tmp_path: Path) -> SchedulePaths:
    return SchedulePaths(tmp_path / "state")


def tick(sched: PersonaScheduler, when: datetime) -> None:
    sched.tick(when)
    for t in threading.enumerate():
        if t.name.startswith("sec-sched-"):
            t.join(timeout=10)


SCHEDULED = dict(mode="scheduled", every_day_at="09:00")


# 1. Scheduled firing once per minute


def test_scheduled_job_fires_only_at_its_minute(tmp_path):
    probe = Probe()
    sched, _ = build(tmp_path, job_yaml("a", **SCHEDULED), actions={"probe": probe})
    tick(sched, at(8, 59))
    assert probe.ran == []
    tick(sched, at(9, 0))
    assert probe.ran == ["a"]
    assert paths_of(tmp_path).done_path("a", DAY).is_file()


def test_scheduled_job_does_not_fire_twice_in_same_minute(tmp_path):
    probe = Probe()
    sched, _ = build(tmp_path, job_yaml("a", **SCHEDULED), actions={"probe": probe})
    tick(sched, at(9, 0))
    tick(sched, at(9, 0))
    assert probe.ran == ["a"]
    # Without the done marker only the per-minute slot prevents a rerun.
    paths_of(tmp_path).done_path("a", DAY).unlink()
    tick(sched, at(9, 0))
    assert probe.ran == ["a"]


# 2. Dependencies


def chain_jobs(**chained_kw):
    return (
        job_yaml("up", **SCHEDULED),
        job_yaml("down", mode="chained", depends_on=["up"], notify="post", **chained_kw),
    )


def test_chained_job_waits_until_dependency_done(tmp_path):
    up, down = Probe(), Probe()
    sched, _ = build(tmp_path, *chain_jobs(), actions={"probe": lambda j: (up if j.id == "up" else down)(j)})
    tick(sched, at(8, 59))
    assert down.ran == []
    assert not paths_of(tmp_path).failed_path("down", DAY).exists()
    tick(sched, at(9, 0))
    assert up.ran == ["up"]
    tick(sched, at(9, 1))
    assert down.ran == ["down"]
    assert paths_of(tmp_path).done_path("down", DAY).is_file()


def run_with_upstream(tmp_path, upstream_result, **chained_kw):
    down = Probe()
    up = Probe(upstream_result)
    sched, client = build(
        tmp_path, *chain_jobs(**chained_kw),
        actions={"probe": lambda j: (up if j.id == "up" else down)(j)},
    )
    tick(sched, at(9, 0))
    tick(sched, at(9, 1))
    return down, client


def test_failed_dependency_aborts_and_notifies_with_reason(tmp_path):
    down, client = run_with_upstream(tmp_path, Outcome.failed("BOOM", "disk exploded"))
    assert down.ran == []
    assert paths_of(tmp_path).failed_path("down", DAY).is_file()
    assert len(client.calls) == 1
    assert "disk exploded" in client.texts[0]


def test_failed_dependency_with_silent_policy_posts_nothing(tmp_path):
    down, client = run_with_upstream(
        tmp_path, Outcome.failed("BOOM", "disk exploded"), on_chain_failure="silent"
    )
    assert down.ran == []
    assert paths_of(tmp_path).failed_path("down", DAY).is_file()
    assert client.calls == []


def test_skipped_dependency_marks_dependent_skipped(tmp_path):
    down, client = run_with_upstream(tmp_path, Outcome.skipped("NOPE"))
    assert down.ran == []
    assert paths_of(tmp_path).skipped_path("down", DAY).is_file()
    assert not paths_of(tmp_path).failed_path("down", DAY).exists()
    assert client.calls == []


# 3. Stale running markers


def test_start_background_clears_only_live_running_markers(tmp_path):
    sched, _ = build(tmp_path)
    paths = paths_of(tmp_path)
    paths.running_dir.mkdir(parents=True)
    stale = paths.running_path("stale")
    mine = paths.running_path("mine")
    untokened = paths.running_path("untokened")
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    started = "2030-01-15T12:00:00+00:00"
    stale.write_text(
        json.dumps({"job_id": "stale", "pid": child.pid, "started_at": started})
    )
    mine.write_text(
        json.dumps(
            {
                "version": 2,
                "job_id": "mine",
                "pid": os.getpid(),
                "started_at": started,
                "token": _PROCESS_TOKEN,
                "run_date": None,
                "daily": False,
            }
        )
    )
    # Same pid but no token: left by an earlier process that had this pid.
    untokened.write_text(
        json.dumps({"job_id": "untokened", "pid": os.getpid(), "started_at": started})
    )
    sched.start_background()
    try:
        assert not stale.exists()
        assert not untokened.exists()
        assert mine.is_file()
    finally:
        sched.stop()


# 4. Fuzzy window


FUZZY = dict(mode="fuzzy_window", window_start="10:00", window_end="10:30")


def test_fuzzy_first_tick_plans_a_minute_and_runs_from_there(tmp_path):
    probe = Probe()
    sched, _ = build(tmp_path, job_yaml("f", **FUZZY), actions={"probe": probe})
    tick(sched, at(10, 0))
    planned = paths_of(tmp_path).planned_path("f", DAY)
    run_minute = json.loads(planned.read_text())["run_minute"]
    assert 600 <= run_minute <= 630
    tick(sched, at(run_minute // 60, run_minute % 60))
    assert probe.ran == ["f"]
    assert paths_of(tmp_path).done_path("f", DAY).is_file()


def test_fuzzy_uses_existing_planned_minute(tmp_path):
    probe = Probe()
    sched, _ = build(tmp_path, job_yaml("f", **FUZZY), actions={"probe": probe})
    planned = paths_of(tmp_path).planned_path("f", DAY)
    planned.parent.mkdir(parents=True)
    planned.write_text(json.dumps({"run_minute": 615}))
    tick(sched, at(10, 14))
    assert probe.ran == []
    tick(sched, at(10, 15))
    assert probe.ran == ["f"]
    assert json.loads(planned.read_text()) == {"run_minute": 615}


@pytest.mark.parametrize("policy", ["notify", "mark_done", "silent"])
def test_fuzzy_missed_window_policy(tmp_path, policy):
    probe = Probe()
    sched, client = build(
        tmp_path,
        job_yaml("f", notify="post", on_window_missed=policy, **FUZZY),
        actions={"probe": probe},
    )
    paths = paths_of(tmp_path)
    tick(sched, at(10, 31))
    tick(sched, at(10, 32))
    assert probe.ran == []
    assert paths.missed_path("f", DAY).is_file()
    assert paths.done_path("f", DAY).is_file() == (policy == "mark_done")
    assert len(client.calls) == (1 if policy == "notify" else 0)


# 5. Settlement


def single(tmp_path, probe, **kw):
    return build(
        tmp_path,
        job_yaml("s", notify="post", **SCHEDULED, **kw),
        actions={"probe": probe},
    )


def test_ok_outcome_posts_body_and_marks_done(tmp_path):
    sched, client = single(tmp_path, Probe(Outcome.ok("all good")))
    tick(sched, at(9, 0))
    assert client.texts == ["all good"]
    assert client.calls[0][1] == "C1"
    assert paths_of(tmp_path).done_path("s", DAY).is_file()


def test_failed_outcome_marks_failed_with_detail_and_posts_code(tmp_path):
    sched, client = single(tmp_path, Probe(Outcome.failed("BAD_THING", "the detail")))
    tick(sched, at(9, 0))
    marker = paths_of(tmp_path).failed_path("s", DAY).read_text()
    assert "the detail" in marker
    assert not paths_of(tmp_path).done_path("s", DAY).exists()
    assert len(client.calls) == 1
    assert "BAD_THING" in client.texts[0]


def test_raising_action_marks_failed_and_posts_exception(tmp_path):
    sched, client = single(tmp_path, Probe(exc=RuntimeError("kaboom")))
    tick(sched, at(9, 0))
    assert "kaboom" in paths_of(tmp_path).failed_path("s", DAY).read_text()
    assert len(client.calls) == 1
    assert "RuntimeError" in client.texts[0]
    assert "kaboom" in client.texts[0]


def test_skipped_outcome_marks_skipped_without_post(tmp_path):
    sched, client = single(tmp_path, Probe(Outcome.skipped("LATER")))
    tick(sched, at(9, 0))
    assert paths_of(tmp_path).skipped_path("s", DAY).is_file()
    assert client.calls == []


# 6. run_once


def test_run_once_runs_only_that_job_and_writes_no_markers(tmp_path):
    a, b = Probe(Outcome.ok("A out")), Probe(Outcome.ok("B out"))
    sched, client = build(
        tmp_path,
        job_yaml("a", notify="post", **SCHEDULED),
        job_yaml("b", action="other", notify="post", **SCHEDULED),
        actions={"probe": a, "other": b},
    )
    result = sched.run_once("a")
    assert result.outcome == "ok"
    assert result.body == "A out"
    assert a.ran == ["a"]
    assert b.ran == []
    assert client.calls == []
    paths = paths_of(tmp_path)
    assert not paths.done_path("a", datetime.now(UTC).date()).exists()
    for d in (paths.done_dir, paths.failed_dir, paths.skipped_dir):
        assert not d.exists() or list(d.iterdir()) == []
    sched.run_once("a", notify=True)
    assert client.texts == ["A out"]


def test_run_once_returns_failed_outcome(tmp_path):
    sched, _ = build(
        tmp_path, job_yaml("a", **SCHEDULED),
        actions={"probe": Probe(Outcome.failed("NOPE", "why"))},
    )
    result = sched.run_once("a")
    assert result.outcome == "failed"
    assert result.code == "NOPE"


def test_run_once_unknown_job_raises(tmp_path):
    sched, _ = build(tmp_path, job_yaml("a", **SCHEDULED), actions={"probe": Probe()})
    with pytest.raises(MltgntError) as info:
        sched.run_once("missing")
    assert info.value.code == "SCHEDULE_JOB_NOT_FOUND"


def test_run_once_unknown_job_hint_lists_valid_ids(tmp_path):
    sched, _ = build(
        tmp_path,
        job_yaml("a", **SCHEDULED) + job_yaml("b", **SCHEDULED),
        actions={"probe": Probe()},
    )
    with pytest.raises(MltgntError) as info:
        sched.run_once("missing")
    assert info.value.code == "SCHEDULE_JOB_NOT_FOUND"
    assert "Valid job ids: a, b" in info.value.hint


# 7. reload_jobs


def test_reload_picks_up_new_job_and_drops_removed_one(tmp_path):
    probe = Probe()
    sched, _ = build(tmp_path, job_yaml("old", **SCHEDULED), actions={"probe": probe})
    write_schedule(tmp_path, job_yaml("new", **SCHEDULED))
    sched.reload_jobs()
    tick(sched, at(9, 0))
    assert probe.ran == ["new"]


def _directory_scheduler(tmp_path, probe):
    d = tmp_path / "schedules"
    d.mkdir()
    (d / "a.yaml").write_text("jobs:\n" + job_yaml("one", **SCHEDULED), encoding="utf-8")
    sched = PersonaScheduler(
        FakeClient(),
        state_dir=tmp_path / "state",
        yaml_path=d,
        timezone="UTC",
        repo_root=tmp_path,
    )
    _plug(sched, {"probe": probe})
    sched.reload_jobs()
    return sched, d


def test_reload_with_directory_picks_up_added_file(tmp_path):
    probe = Probe()
    sched, d = _directory_scheduler(tmp_path, probe)
    (d / "b.yaml").write_text("jobs:\n" + job_yaml("two", **SCHEDULED), encoding="utf-8")
    sched.reload_jobs()
    tick(sched, at(9, 0))
    assert sorted(probe.ran) == ["one", "two"]


def test_reload_with_directory_duplicate_id_keeps_previous_jobs(tmp_path, caplog):
    probe = Probe()
    sched, d = _directory_scheduler(tmp_path, probe)
    (d / "c.yaml").write_text("jobs:\n" + job_yaml("one", **SCHEDULED), encoding="utf-8")
    with caplog.at_level(logging.ERROR):
        sched.reload_jobs()
    assert any(r.levelno >= logging.ERROR for r in caplog.records)
    tick(sched, at(9, 0))
    assert probe.ran == ["one"]


@pytest.mark.parametrize(
    "content",
    [
        "jobs: [unclosed\n",
        "jobs:\n  - id: bad\n    action: noop\n    mode: nonsense\n",
    ],
    ids=["bad-yaml", "unknown-mode"],
)
def test_reload_with_invalid_file_keeps_previous_jobs(tmp_path, caplog, content):
    probe = Probe()
    sched, _ = build(tmp_path, job_yaml("old", **SCHEDULED), actions={"probe": probe})
    (tmp_path / "schedule.yaml").write_text(content, encoding="utf-8")
    with caplog.at_level(logging.ERROR):
        sched.reload_jobs()
    assert any(r.levelno >= logging.ERROR for r in caplog.records)
    tick(sched, at(9, 0))
    assert probe.ran == ["old"]


# Further tick branches


def test_scheduled_job_with_failed_dependency_is_aborted(tmp_path):
    sched, client = build(
        tmp_path,
        job_yaml("up", mode="scheduled", every_day_at="08:00"),
        job_yaml("down", depends_on=["up"], notify="post", **SCHEDULED),
        actions={"probe": Probe(Outcome.failed("BOOM", "upstream broke"))},
    )
    tick(sched, at(8, 0))
    tick(sched, at(9, 0))
    assert paths_of(tmp_path).failed_path("down", DAY).is_file()
    assert "upstream broke" in client.texts[-1]


def test_scheduled_job_with_pending_dependency_waits(tmp_path):
    probe = Probe()
    sched, _ = build(
        tmp_path,
        job_yaml("up", mode="scheduled", every_day_at="08:00"),
        job_yaml("down", depends_on=["up"], **SCHEDULED),
        actions={"probe": probe},
    )
    tick(sched, at(9, 0))
    assert probe.ran == []


def test_fuzzy_job_with_skipped_dependency_is_skipped(tmp_path):
    probe = Probe()
    sched, _ = build(
        tmp_path,
        job_yaml("up", mode="scheduled", every_day_at="08:00"),
        job_yaml("f", depends_on=["up"], **FUZZY),
        actions={"probe": lambda j: Outcome.skipped("NOPE") if j.id == "up" else probe(j)},
    )
    tick(sched, at(8, 0))
    planned = paths_of(tmp_path).planned_path("f", DAY)
    planned.parent.mkdir(parents=True)
    planned.write_text(json.dumps({"run_minute": 600}))
    tick(sched, at(10, 0))
    assert probe.ran == []
    assert paths_of(tmp_path).skipped_path("f", DAY).is_file()


def test_chained_job_falls_back_to_its_daily_time(tmp_path):
    probe = Probe()
    sched, _ = build(
        tmp_path,
        job_yaml("up", mode="scheduled", every_day_at="07:00"),
        job_yaml("down", mode="chained", depends_on=["up"], every_day_at="09:00"),
        actions={"probe": probe},
    )
    tick(sched, at(8, 59))
    assert probe.ran == []
    tick(sched, at(9, 0))
    assert probe.ran == ["down"]


def test_weekly_filter_skips_other_weekdays(tmp_path):
    probe = Probe()
    # 2030-01-15 is a Tuesday.
    sched, _ = build(
        tmp_path, job_yaml("w", every_week_on=["mon"], **SCHEDULED), actions={"probe": probe}
    )
    tick(sched, at(9, 0))
    assert probe.ran == []


def test_naive_datetime_is_read_in_scheduler_timezone(tmp_path):
    probe = Probe()
    sched, _ = build(tmp_path, job_yaml("a", **SCHEDULED), actions={"probe": probe})
    tick(sched, datetime(2030, 1, 15, 9, 0))
    assert probe.ran == ["a"]


def test_jobs_are_reloaded_periodically_by_ticks(tmp_path):
    probe = Probe()
    sched, _ = build(tmp_path, job_yaml("old", **SCHEDULED), actions={"probe": probe})
    write_schedule(tmp_path, job_yaml("new", **SCHEDULED))
    for minute in range(0, 59):
        sched.tick(at(8, minute))
    tick(sched, at(9, 0))
    assert probe.ran == ["new"]

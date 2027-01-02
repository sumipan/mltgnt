"""Running markers are owned by a process; runs that were killed are settled at start."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from mltgnt.scheduler import PersonaScheduler
from mltgnt.scheduler.state import _PROCESS_TOKEN, RunningMarker, SchedulePaths
from mltgnt.skill.outcome import Outcome

DAY = date(2030, 1, 15)
STARTED = "2030-01-14T23:59:00+00:00"


def at(hour: int, minute: int, day: int = 15) -> datetime:
    return datetime(2030, 1, day, hour, minute, 0, tzinfo=UTC)


class FakeClient:
    def __init__(self, exc: Exception | None = None) -> None:
        self.calls: list[tuple] = []
        self.exc = exc

    def post(self, text, space, thread=None, *, extra=None):
        if self.exc is not None:
            raise self.exc
        self.calls.append((text, space, thread, extra))
        return f"{space}:{len(self.calls)}"

    @property
    def texts(self) -> list[str]:
        return [c[0] for c in self.calls]


def job_yaml(job_id: str, **kw) -> str:
    fields = {
        "id": job_id,
        "action": "skill",
        "action_args": {"skill": "x"},
        "notify": "post",
        "space": "C1",
    }
    fields.update(kw)
    return "".join(
        ("  - " if i == 0 else "    ") + f"{k}: {json.dumps(v)}\n"
        for i, (k, v) in enumerate(fields.items())
    )


SCHEDULED = dict(mode="scheduled", every_day_at="09:00")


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

    def action(job):
        ran.append(job.id)
        return Outcome.ok()

    sched._actions["skill"] = action
    sched.reload_jobs()
    return sched, client, ran


def paths_of(tmp_path: Path) -> SchedulePaths:
    return SchedulePaths(tmp_path / "state")


def dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def write_marker(tmp_path: Path, job_id: str, pid: int, **extra) -> Path:
    paths = paths_of(tmp_path)
    paths.running_dir.mkdir(parents=True, exist_ok=True)
    body = {"version": 2, "job_id": job_id, "pid": pid, "started_at": STARTED, "token": "old"}
    body.update(extra)
    path = paths.running_path(job_id)
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def start_and_stop(sched) -> None:
    sched.start_background()
    sched.stop()


def tick(sched, when: datetime) -> None:
    sched.tick(when)
    for t in threading.enumerate():
        if t.name.startswith("sec-sched-"):
            t.join(timeout=10)


def errors(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno >= logging.ERROR]


# pid reuse


@pytest.mark.parametrize("extra", [{"token": ""}, {"token": "another"}])
def test_marker_with_current_pid_and_other_token_does_not_block(tmp_path, extra):
    sched, _, ran = build(tmp_path, job_yaml("a", **SCHEDULED))
    write_marker(tmp_path, "a", os.getpid(), run_date=None, daily=False, **extra)
    start_and_stop(sched)
    tick(sched, at(9, 0))
    assert ran == ["a"]


def test_marker_without_token_and_current_pid_does_not_block(tmp_path):
    sched, _, ran = build(tmp_path, job_yaml("a", **SCHEDULED))
    path = paths_of(tmp_path).running_path("a")
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"job_id": "a", "pid": os.getpid(), "started_at": STARTED}),
        encoding="utf-8",
    )
    start_and_stop(sched)
    tick(sched, at(9, 0))
    assert ran == ["a"]


def test_claim_in_current_process_returns_holder(tmp_path):
    paths = paths_of(tmp_path)
    mine = RunningMarker("a", os.getpid(), at(9, 0), token=_PROCESS_TOKEN)
    assert paths.claim_running(mine) is None
    assert paths.claim_running(mine) == mine


def test_claim_held_by_other_live_process_blocks_tick(tmp_path):
    sched, _, ran = build(tmp_path, job_yaml("a", **SCHEDULED))
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        path = write_marker(tmp_path, "a", other.pid)
        holder = paths_of(tmp_path).claim_running(
            RunningMarker("a", os.getpid(), at(9, 0), token=_PROCESS_TOKEN)
        )
        assert holder is not None and holder.pid == other.pid
        tick(sched, at(9, 0))
        assert ran == []
        assert path.is_file()
    finally:
        other.kill()
        other.wait()


def test_marker_round_trip(tmp_path):
    paths = paths_of(tmp_path)
    marker = RunningMarker(
        "a",
        os.getpid(),
        datetime(2030, 1, 15, 9, 0, 0, tzinfo=UTC),
        token=_PROCESS_TOKEN,
        run_date=DAY,
        daily=True,
    )
    assert paths.claim_running(marker) is None
    assert paths.read_running("a") == marker
    data = json.loads(paths.running_path("a").read_text())
    assert data["version"] == 2
    paths.release_running("a", os.getpid(), "other-token")
    assert paths.running_path("a").is_file()
    paths.release_running("a", os.getpid())
    assert not paths.running_path("a").exists()


# killed runs


def test_killed_scheduled_run_is_marked_failed_and_reported_once(tmp_path, caplog):
    sched, client, ran = build(tmp_path, job_yaml("a", **SCHEDULED))
    write_marker(tmp_path, "a", dead_pid(), run_date="2030-01-14", daily=True)
    with caplog.at_level(logging.INFO):
        start_and_stop(sched)
    paths = paths_of(tmp_path)
    failed = paths.failed_path("a", date(2030, 1, 14))
    assert failed.is_file()
    assert "PROCESS_ENDED" in failed.read_text()
    assert not paths.running_path("a").exists()
    assert len(errors(caplog)) == 1
    assert "a" in errors(caplog)[0].getMessage()
    assert len(client.calls) == 1
    assert "PROCESS_ENDED" in client.texts[0]
    assert ran == []


def test_killed_run_with_done_mark_keeps_it_and_posts_nothing(tmp_path, caplog):
    sched, client, _ = build(tmp_path, job_yaml("a", **SCHEDULED))
    paths = paths_of(tmp_path)
    done = paths.done_path("a", date(2030, 1, 14))
    done.parent.mkdir(parents=True)
    done.write_text("ok\n")
    write_marker(tmp_path, "a", dead_pid(), run_date="2030-01-14", daily=True)
    with caplog.at_level(logging.INFO):
        start_and_stop(sched)
    assert done.is_file()
    assert not paths.failed_path("a", date(2030, 1, 14)).exists()
    assert not paths.running_path("a").exists()
    assert client.calls == []
    assert errors(caplog) == []


def test_killed_run_from_old_marker_uses_local_date_of_started_at(tmp_path):
    sched, client, _ = build(
        tmp_path, job_yaml("a", timezone="Asia/Tokyo", **SCHEDULED)
    )
    path = paths_of(tmp_path).running_path("a")
    path.parent.mkdir(parents=True)
    # 2030-01-14 23:59 UTC is already 2030-01-15 in Tokyo.
    path.write_text(
        json.dumps({"job_id": "a", "pid": dead_pid(), "started_at": STARTED}),
        encoding="utf-8",
    )
    start_and_stop(sched)
    assert paths_of(tmp_path).failed_path("a", DAY).is_file()
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    "kind",
    ["interval", "chain_every_run", "run_once"],
)
def test_killed_non_daily_run_is_reported_without_failed_mark(tmp_path, caplog, kind):
    jobs = [job_yaml("up", **SCHEDULED)]
    if kind == "interval":
        jobs.append(job_yaml("a", mode="interval", interval_minutes=5))
    else:
        jobs.append(job_yaml("a", mode="chained", depends_on=["up"], chain_every_run=True))
    sched, client, _ = build(tmp_path, *jobs)
    extra = {"daily": False}
    extra["run_date"] = None if kind == "run_once" else "2030-01-14"
    write_marker(tmp_path, "a", dead_pid(), **extra)
    with caplog.at_level(logging.INFO):
        start_and_stop(sched)
    paths = paths_of(tmp_path)
    assert not paths.failed_dir.exists() or not any(paths.failed_dir.iterdir())
    assert len(errors(caplog)) == 1
    assert len(client.calls) == 1
    assert not paths.running_path("a").exists()


def test_marker_of_unknown_job_is_removed_with_error_and_no_post(tmp_path, caplog):
    sched, client, _ = build(tmp_path, job_yaml("a", **SCHEDULED))
    path = write_marker(tmp_path, "gone", dead_pid(), run_date="2030-01-14", daily=True)
    with caplog.at_level(logging.INFO):
        start_and_stop(sched)
    assert not path.exists()
    assert len(errors(caplog)) == 1
    assert "gone" in errors(caplog)[0].getMessage()
    assert client.calls == []


def test_failing_post_does_not_stop_start(tmp_path, caplog):
    client = FakeClient(exc=RuntimeError("down"))
    sched, _, _ = build(tmp_path, job_yaml("a", **SCHEDULED), client=client)
    write_marker(tmp_path, "a", dead_pid(), run_date="2030-01-14", daily=True)
    with caplog.at_level(logging.INFO):
        sched.start_background()
        try:
            assert sched._thread is not None
        finally:
            sched.stop()
    assert paths_of(tmp_path).failed_path("a", date(2030, 1, 14)).is_file()
    assert any("not posted" in r.getMessage() for r in errors(caplog))


def test_run_writes_marker_with_run_date_and_daily(tmp_path):
    sched, _, _ = build(tmp_path, job_yaml("a", **SCHEDULED))
    seen: list[RunningMarker | None] = []
    sched._actions["skill"] = lambda job: (
        seen.append(paths_of(tmp_path).read_running(job.id)) or Outcome.ok()
    )
    tick(sched, at(9, 0))
    marker = seen[0]
    assert marker is not None
    assert (marker.pid, marker.token) == (os.getpid(), _PROCESS_TOKEN)
    assert (marker.run_date, marker.daily) == (DAY, True)
    assert not paths_of(tmp_path).running_path("a").exists()

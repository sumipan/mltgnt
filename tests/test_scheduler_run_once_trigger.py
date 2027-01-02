"""run_once as an outside trigger: chain opt-in, exclusive running marker."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import types
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from mltgnt.cli.main import main
from mltgnt.exceptions import MltgntError
from mltgnt.scheduler import PersonaScheduler
from mltgnt.scheduler.state import (
    _PROCESS_TOKEN,
    RunningMarker,
    SchedulePaths,
    pid_alive,
)
from mltgnt.skill.outcome import Outcome


def at(hour: int, minute: int) -> datetime:
    return datetime(2030, 1, 15, hour, minute, 0, tzinfo=UTC)


class Probe:
    def __init__(self, bodies=None, gate=None, entered=None, exc=None):
        self.bodies = bodies or {}
        self.gate = gate
        self.entered = entered
        self.exc = exc
        self.runs: list[tuple[str, str | None]] = []

    def __call__(self, job):
        self.runs.append((job.id, job.upstream_output))
        if self.entered is not None and job.id == "up":
            self.entered.set()
        if self.gate is not None and job.id == "up":
            assert self.gate.wait(10)
        if self.exc is not None and job.id == "up":
            raise self.exc
        return self.bodies.get(job.id, Outcome.ok(job.id))

    def count(self, job_id: str) -> int:
        return sum(1 for j, _ in self.runs if j == job_id)


JOBS = """jobs:
  - id: up
    action: skill
    notify: silent
    mode: interval
    interval_minutes: 10
    action_args: {probe: p}
  - id: down
    action: skill
    notify: silent
    mode: chained
    depends_on: [up]
    chain_every_run: true
    action_args: {probe: p}
"""


def build(tmp_path: Path, probe: Probe) -> PersonaScheduler:
    (tmp_path / "schedule.yaml").write_text(JOBS, encoding="utf-8")
    sched = PersonaScheduler(
        None,
        state_dir=tmp_path / "state",
        yaml_path=tmp_path / "schedule.yaml",
        timezone="UTC",
        repo_root=tmp_path,
    )
    sched._actions["skill"] = probe
    sched.reload_jobs()
    return sched


def paths_of(tmp_path: Path) -> SchedulePaths:
    return SchedulePaths(tmp_path / "state")


def join_threads() -> None:
    for t in threading.enumerate():
        if t.name.startswith("sec-sched-"):
            t.join(timeout=10)


def finished_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def write_marker(paths: SchedulePaths, job_id: str, pid: int) -> None:
    paths.running_dir.mkdir(parents=True, exist_ok=True)
    paths.running_path(job_id).write_text(
        json.dumps(
            {"job_id": job_id, "pid": pid, "started_at": "2030-01-15T12:00:00+00:00"}
        ),
        encoding="utf-8",
    )


def test_chain_runs_dependent_with_upstream_output(tmp_path):
    probe = Probe(bodies={"up": Outcome.ok("hello")})
    sched = build(tmp_path, probe)
    outcome = sched.run_once("up", chain=True)
    assert outcome.outcome == "ok"
    assert probe.count("up") == 1
    assert probe.count("down") == 1
    assert ("down", "hello") in probe.runs


def test_without_chain_dependent_does_not_run(tmp_path):
    probe = Probe()
    sched = build(tmp_path, probe)
    sched.run_once("up")
    join_threads()
    assert probe.count("up") == 1
    assert probe.count("down") == 0


def test_cli_chain_runs_dependent(tmp_path, monkeypatch):
    probe = Probe()
    sched = build(tmp_path, probe)
    monkeypatch.setitem(
        sys.modules, "run_once_factory_mod", types.SimpleNamespace(make=lambda: sched)
    )
    with pytest.raises(SystemExit) as ei:
        main(
            ["schedule", "run-once", "up", "--scheduler", "run_once_factory_mod:make", "--chain"]
        )
    assert ei.value.code == 0
    assert probe.count("down") == 1


def test_second_run_once_is_refused_while_running(tmp_path):
    gate, entered = threading.Event(), threading.Event()
    probe = Probe(gate=gate, entered=entered)
    sched = build(tmp_path, probe)
    t = threading.Thread(target=lambda: sched.run_once("up"))
    t.start()
    try:
        assert entered.wait(10)
        with pytest.raises(MltgntError) as info:
            sched.run_once("up")
        assert info.value.code == "SCHEDULE_JOB_RUNNING"
        assert "pid" in str(info.value) or "process" in str(info.value)
    finally:
        gate.set()
        t.join(10)
    assert probe.count("up") == 1


def test_run_once_refused_when_other_process_holds_marker(tmp_path):
    probe = Probe()
    sched = build(tmp_path, probe)
    child = subprocess.Popen(["sleep", "30"])
    try:
        write_marker(paths_of(tmp_path), "up", child.pid)
        with pytest.raises(MltgntError) as info:
            sched.run_once("up")
        assert info.value.code == "SCHEDULE_JOB_RUNNING"
        assert str(child.pid) in str(info.value)
        assert probe.count("up") == 0
    finally:
        child.kill()
        child.wait()


def test_run_once_reports_unwritable_state_dir(tmp_path):
    probe = Probe()
    sched = build(tmp_path, probe)
    paths = paths_of(tmp_path)
    paths.running_dir.parent.mkdir(parents=True, exist_ok=True)
    paths.running_dir.write_text("not a directory", encoding="utf-8")
    with pytest.raises(MltgntError) as info:
        sched.run_once("up")
    assert info.value.code == "SCHEDULE_STATE_UNWRITABLE"
    assert str(paths.running_dir) in info.value.hint
    assert probe.count("up") == 0
    sched._running.clear()


def test_run_once_refused_while_tick_job_runs(tmp_path):
    gate, entered = threading.Event(), threading.Event()
    probe = Probe(gate=gate, entered=entered)
    sched = build(tmp_path, probe)
    sched.tick(at(12, 0))
    try:
        assert entered.wait(10)
        with pytest.raises(MltgntError) as info:
            sched.run_once("up")
        assert info.value.code == "SCHEDULE_JOB_RUNNING"
    finally:
        gate.set()
        join_threads()
    assert probe.count("up") == 1


@pytest.mark.parametrize("kind", ["ok", "failed", "raises"])
def test_marker_removed_after_run_once(tmp_path, kind):
    result = {"ok": Outcome.ok("x"), "failed": Outcome.failed("NOPE", "bad")}
    probe = Probe(
        bodies={"up": result.get(kind, Outcome.ok())},
        exc=RuntimeError("boom") if kind == "raises" else None,
    )
    sched = build(tmp_path, probe)
    sched.run_once("up")
    assert not paths_of(tmp_path).running_path("up").exists()


def test_tick_skips_job_held_by_live_process(tmp_path):
    probe = Probe()
    sched = build(tmp_path, probe)
    paths = paths_of(tmp_path)
    child = subprocess.Popen(["sleep", "30"])
    try:
        write_marker(paths, "up", child.pid)
        sched.tick(at(12, 0))
        join_threads()
        assert probe.count("up") == 0
        assert not paths.interval_last_fired_path("up").exists()
    finally:
        child.kill()
        child.wait()


def test_tick_runs_job_with_dead_process_marker(tmp_path):
    probe = Probe()
    sched = build(tmp_path, probe)
    write_marker(paths_of(tmp_path), "up", finished_pid())
    sched.tick(at(12, 0))
    join_threads()
    assert probe.count("up") == 1


def test_start_background_keeps_live_and_removes_dead_markers(tmp_path):
    sched = build(tmp_path, Probe())
    paths = paths_of(tmp_path)
    child = subprocess.Popen(["sleep", "30"])
    try:
        write_marker(paths, "alive", child.pid)
        write_marker(paths, "dead", finished_pid())
        sched.start_background()
        try:
            assert paths.running_path("alive").is_file()
            assert not paths.running_path("dead").exists()
        finally:
            sched.stop()
    finally:
        child.kill()
        child.wait()


def test_run_once_does_not_move_interval_timing_or_write_marks(tmp_path):
    probe = Probe()
    sched = build(tmp_path, probe)
    paths = paths_of(tmp_path)
    sched.tick(at(12, 0))
    join_threads()
    sched.run_once("up")
    sched.tick(at(12, 10))
    join_threads()
    assert probe.count("up") == 3
    assert paths.load_all_interval_last_fired()["up"] == at(12, 10)
    for d in (paths.done_dir, paths.skipped_dir, paths.failed_dir, paths.planned_dir):
        assert not d.exists() or not any(d.iterdir())


def test_claim_read_release_round_trip(tmp_path):
    paths = paths_of(tmp_path)
    marker = RunningMarker("up", 4242, datetime(2030, 1, 15, 12, 0, 0, tzinfo=UTC))
    assert pid_alive(0) is False
    # claim by a live pid (this process) so a second claim sees a live holder
    mine = RunningMarker(
        "up",
        __import__("os").getpid(),
        marker.started_at,
        token=_PROCESS_TOKEN,
        run_date=date(2030, 1, 15),
        daily=True,
    )
    assert paths.claim_running(mine) is None
    assert paths.read_running("up") == mine
    assert paths.read_running("up").token == _PROCESS_TOKEN
    assert paths.read_running("up").run_date == date(2030, 1, 15)
    assert paths.read_running("up").daily is True
    assert paths.claim_running(marker) == mine
    paths.release_running("up", 4242)
    assert paths.running_path("up").is_file()
    paths.release_running("up", mine.pid)
    assert not paths.running_path("up").exists()
    assert paths.read_running("up") is None

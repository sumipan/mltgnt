"""Load-time checks of depends_on and robust skill discovery on reload."""

from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mltgnt.exceptions import ScheduleConfigError
from mltgnt.scheduler import PersonaScheduler, ScheduleJob, load_schedule_jobs
from mltgnt.skill.outcome import Outcome


def job_text(job_id: str, *, depends: str | None = None, enabled: bool = True) -> str:
    text = (
        f"  - id: {job_id}\n    mode: scheduled\n    every_day_at: '09:00'\n"
        "    action: noop\n    notify: silent\n"
    )
    if depends is not None:
        text += f"    depends_on: [{depends}]\n"
    if not enabled:
        text += "    enabled: false\n"
    return text


def write(path: Path, *jobs: str) -> Path:
    path.write_text("jobs:\n" + "".join(jobs), encoding="utf-8")
    return path


def load(path: Path):
    return load_schedule_jobs(path, default_timezone="UTC")


def test_unknown_dependency_is_rejected(tmp_path):
    path = write(tmp_path / "s.yaml", job_text("down", depends="nope"))
    with pytest.raises(ScheduleConfigError) as info:
        load(path)
    err = info.value
    assert err.code == "SCHEDULE_INVALID"
    assert "'down'" in str(err) and "'nope'" in str(err) and "not defined" in str(err)
    assert err.hint


def test_disabled_dependency_is_rejected(tmp_path):
    path = write(
        tmp_path / "s.yaml", job_text("nope", enabled=False), job_text("down", depends="nope")
    )
    with pytest.raises(ScheduleConfigError, match="disabled"):
        load(path)


def test_disabled_job_with_missing_dependency_loads(tmp_path):
    path = write(tmp_path / "s.yaml", job_text("down", depends="nope", enabled=False))
    assert [j.id for j in load(path)] == ["down"]


def test_all_problems_are_reported_together(tmp_path):
    path = write(
        tmp_path / "s.yaml",
        job_text("a", depends="x"),
        job_text("b", depends="y"),
    )
    with pytest.raises(ScheduleConfigError) as info:
        load(path)
    assert str(info.value).count("\n") == 1
    assert "'x'" in str(info.value) and "'y'" in str(info.value)


def test_dependency_in_another_file_of_a_directory_loads(tmp_path):
    d = tmp_path / "schedule.d"
    d.mkdir()
    write(d / "a.yaml", job_text("up"))
    write(d / "b.yaml", job_text("down", depends="up"))
    assert {j.id for j in load(d)} == {"up", "down"}


def _jobs(**kw) -> list[ScheduleJob]:
    return [
        ScheduleJob.from_dict(
            {"id": i, "mode": "scheduled", "every_day_at": "09:00", "action": "noop",
             "notify": "silent", **extra},
            default_timezone="UTC",
        )
        for i, extra in kw.items()
    ]


def _sched(tmp_path: Path, jobs: list[ScheduleJob]) -> PersonaScheduler:
    return PersonaScheduler(
        None, state_dir=tmp_path / "state", jobs=jobs, timezone="UTC", repo_root=tmp_path
    )


def test_jobs_argument_with_bad_dependency_fails_start_and_run_once(tmp_path):
    sched = _sched(tmp_path, _jobs(down={"depends_on": ["nope"]}))
    with pytest.raises(ScheduleConfigError) as info:
        sched.start_background()
    assert "'down'" in str(info.value) and "'nope'" in str(info.value)
    with pytest.raises(ScheduleConfigError):
        sched.run_once("down")


def test_file_with_bad_dependency_fails_start_background(tmp_path):
    path = write(tmp_path / "s.yaml", job_text("down", depends="nope"))
    sched = PersonaScheduler(
        None, state_dir=tmp_path / "state", yaml_path=path, timezone="UTC", repo_root=tmp_path
    )
    with pytest.raises(ScheduleConfigError, match="nope"):
        sched.start_background()


def test_reload_with_bad_dependency_keeps_previous_jobs(tmp_path, caplog):
    path = write(tmp_path / "s.yaml", job_text("old"))
    sched = PersonaScheduler(
        None, state_dir=tmp_path / "state", yaml_path=path, timezone="UTC", repo_root=tmp_path
    )
    ran: list[str] = []
    sched._actions["noop"] = lambda j: ran.append(j.id) or Outcome.ok()
    sched.reload_jobs()
    write(path, job_text("old"), job_text("down", depends="nope"))
    with caplog.at_level(logging.ERROR):
        sched.reload_jobs()
    assert [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert [j.id for j in sched._jobs] == ["old"]
    sched.tick(datetime(2030, 1, 15, 9, 0, tzinfo=UTC))
    for t in threading.enumerate():
        if t.name.startswith("sec-sched-"):
            t.join(timeout=10)
    assert sched._jobs[0].id == "old"
    assert sched.paths.done_path("old", datetime(2030, 1, 15).date()).is_file()


def test_skill_discovery_error_on_reload_keeps_scheduler_alive(tmp_path, caplog):
    path = write(tmp_path / "s.yaml", job_text("old"))
    sched = PersonaScheduler(
        None, state_dir=tmp_path / "state", yaml_path=path, timezone="UTC", repo_root=tmp_path
    )
    sched.reload_jobs()
    registry = sched._skill_registry
    jobs_before = list(sched._jobs)

    def boom():
        raise OSError("skills directory unreadable")

    sched._discover_skills = boom  # type: ignore[method-assign]
    write(path, job_text("old"), job_text("new"))
    with caplog.at_level(logging.ERROR):
        sched.reload_jobs()
    assert sched._jobs == jobs_before
    assert sched._skill_registry is registry
    assert any("skills directory unreadable" in r.getMessage() for r in caplog.records)

    # The scheduler thread survives a failing first reload.
    reloaded = threading.Event()
    failures: list[BaseException] = []
    real_reload = sched.reload_jobs

    def reload_and_signal() -> None:
        try:
            real_reload()
        except BaseException as exc:
            failures.append(exc)
            raise
        finally:
            reloaded.set()

    sched.reload_jobs = reload_and_signal  # type: ignore[method-assign]
    sched.start_background()
    thread = sched._thread
    try:
        assert thread is not None
        assert reloaded.wait(timeout=5)
        assert failures == []
        assert thread.is_alive()
        assert sched._jobs == jobs_before
        assert sched._skill_registry is registry
    finally:
        sched.stop()

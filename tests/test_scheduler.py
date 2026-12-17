"""
tests/test_mltgnt_scheduler.py — mltgnt.scheduler Unit Test()AC-3)

Design: Issue #118 §7 AC-3
"""
from __future__ import annotations

import threading
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt.exceptions import ConfigError
from mltgnt.skill.outcome import Outcome
from mltgnt.scheduler import (
    ScheduleJob,
    PersonaScheduler,
)
from mltgnt.config import SchedulerConfig

TZ = ZoneInfo("Asia/Tokyo")


def dt_jst(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=TZ)


def make_scheduler(state_dir: Path, jobs: list[ScheduleJob]) -> PersonaScheduler:
    sch = PersonaScheduler(slack=None, state_dir=state_dir, jobs=jobs)
    sch.reload_jobs()
    return sch


def _notify_when_finished(sch: PersonaScheduler, finished: threading.Event) -> None:
    original_spawn = sch._spawn_job

    def spawn_with_completion(job, d, on_finish=None, upstream_output=None):
        original_spawn(job, d, on_finish=finished.set, upstream_output=upstream_output)

    sch._spawn_job = spawn_with_completion  # type: ignore[method-assign]

# ---------------------------------------------------------------------------
# AC-3: Job execution
# ---------------------------------------------------------------------------

def test_scheduled_fires_at_target_time(tmp_path: Path) -> None:
    """mode=scheduled, every_day_at="10:00" Jobs 10:00 Home tick ignition."""
    j = ScheduleJob.from_dict({
        "id": "fire_test",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
    })
    sch = make_scheduler(tmp_path / "state", [j])
    finished = threading.Event()
    _notify_when_finished(sch, finished)
    sch.tick(dt_jst(2026, 4, 17, 10, 0))
    assert finished.wait()
    done = sch.paths.done_path("fire_test", date(2026, 4, 17))
    assert done.is_file()


def test_scheduled_does_not_refire_same_day(tmp_path: Path) -> None:
    """Same Day2 tick Home2does not firedone control by file)."""
    j = ScheduleJob.from_dict({
        "id": "once_test",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "record",
        "notify": "silent",
    })
    sch = make_scheduler(tmp_path / "state", [j])
    calls: list[str] = []
    finished = threading.Event()
    sch.register_action("record", lambda job: (calls.append(job.id) or Outcome.ok()))
    _notify_when_finished(sch, finished)
    sch.tick(dt_jst(2026, 4, 17, 10, 0))
    assert finished.wait()
    done_path = sch.paths.done_path("once_test", date(2026, 4, 17))
    # Reset slot to simulate second tick at same time
    sch._scheduled_fired_slot.clear()
    sch.tick(dt_jst(2026, 4, 17, 10, 0))
    # done file exists from first fire, second should be skipped
    assert done_path.is_file()
    assert calls == ["once_test"]


def test_interval_fires_multiple_times(tmp_path: Path) -> None:
    """mode=interval reigns after enough time after the previous run."""
    j = ScheduleJob.from_dict({
        "id": "interval_test",
        "mode": "interval",
        "interval_minutes": 10,
        "action": "noop",
        "notify": "silent",
    })
    sch = make_scheduler(tmp_path / "state", [j])
    finished = threading.Event()
    _notify_when_finished(sch, finished)
    now = dt_jst(2026, 4, 17, 10, 0)
    sch.tick(now)
    assert finished.wait()
    assert sch._interval_last_fired.get("interval_test") is not None


def test_interval_persists_last_fired_across_restart(tmp_path: Path) -> None:
    """interval Home last_fired will be permanently restored after restarting."""
    j = ScheduleJob.from_dict({
        "id": "persist_test",
        "mode": "interval",
        "interval_minutes": 60,
        "action": "noop",
        "notify": "silent",
    })
    state_dir = tmp_path / "state"

    sch1 = make_scheduler(state_dir, [j])
    finished = threading.Event()
    _notify_when_finished(sch1, finished)
    now = dt_jst(2026, 4, 17, 10, 0)
    sch1.tick(now)
    assert finished.wait()
    assert sch1._interval_last_fired.get("persist_test") is not None
    assert sch1.paths.interval_last_fired_path("persist_test").exists()

    sch2 = make_scheduler(state_dir, [j])
    assert sch2._interval_last_fired.get("persist_test") is not None

    almost_now = dt_jst(2026, 4, 17, 10, 30)
    fired_before = dict(sch2._interval_last_fired)
    sch2.tick(almost_now)
    assert sch2._interval_last_fired["persist_test"] == fired_before["persist_test"]


# ---------------------------------------------------------------------------
# AC-3: Dependent Chain
# ---------------------------------------------------------------------------

def test_cycle_detection_raises(tmp_path: Path) -> None:
    """Cir ating Dependenciesjob_a → job_b → job_a _detect_cycles()  ValueError throw."""
    job_a = ScheduleJob.from_dict({
        "id": "job_a_cycle",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
        "depends_on": ["job_b_cycle"],
    })
    job_b = ScheduleJob.from_dict({
        "id": "job_b_cycle",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
        "depends_on": ["job_a_cycle"],
    })
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[job_a, job_b])
    cycled = sch._detect_cycles([job_a, job_b])
    assert "job_a_cycle" in cycled or "job_b_cycle" in cycled


# ---------------------------------------------------------------------------
# AC-3: SchedulerConfig Contact Us
# ---------------------------------------------------------------------------

def test_missing_state_dir_raises_config_error() -> None:
    """PersonaScheduler without state_dir raises ConfigError."""
    with pytest.raises(ConfigError, match="state_dir") as excinfo:
        PersonaScheduler(slack=None, jobs=[])
    assert "SchedulerConfig" in str(excinfo.value)


def test_missing_schedule_without_jobs_raises_config_error(tmp_path: Path) -> None:
    """Jobs-only scheduler still requires yaml_path when schedule is absent."""
    with pytest.raises(ConfigError) as excinfo:
        PersonaScheduler(slack=None, state_dir=tmp_path / "state")
    msg = str(excinfo.value)
    assert "yaml_path" in msg
    assert "jobs" in msg


def test_jobs_without_yaml_path_is_accepted(tmp_path: Path) -> None:
    """Inline jobs list works without a schedule YAML path."""
    job = ScheduleJob.from_dict({
        "id": "inline_job",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
    })
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[job])
    assert sch.yaml_path is None
    sch.reload_jobs()
    assert sch._jobs == [job]


def test_config_supplies_state_dir_and_schedule(tmp_path: Path) -> None:
    """SchedulerConfig wires state_dir and schedule_yaml into PersonaScheduler."""
    yaml_file = tmp_path / "schedule.yaml"
    yaml_file.write_text("jobs: []\n", encoding="utf-8")
    config = SchedulerConfig(
        schedule_yaml=yaml_file,
        state_dir=tmp_path / "state",
    )
    sch = PersonaScheduler(slack=None, config=config)
    assert sch.state_dir == tmp_path / "state"
    assert sch.yaml_path == yaml_file


def test_noop_action_returns_true(tmp_path: Path) -> None:
    """job.action='noop' → execute_action returns Outcome.ok()"""
    job = ScheduleJob.from_dict({
        "id": "noop_job",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
    })
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[])
    result = sch.execute_action(job)
    assert result == Outcome.ok()


def test_unknown_action_raises_value_error(tmp_path: Path) -> None:
    """Unregistered action → execute_action Home ValueError Home raise """
    job = ScheduleJob.from_dict({
        "id": "unknown_job",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "unknown_action_xyz",
        "notify": "silent",
    })
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[])
    with pytest.raises(ValueError):
        sch.execute_action(job)


def test_register_action_is_called(tmp_path: Path) -> None:
    """register_action Register callback Home execute_action Called via"""
    job = ScheduleJob.from_dict({
        "id": "custom_job",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "custom",
        "notify": "silent",
    })
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[])
    sch.register_action("custom", lambda j: Outcome.ok("ok"))
    assert sch.execute_action(job) == Outcome.ok("ok")




def test_registered_action_failure(tmp_path: Path) -> None:
    """execute_action returns the registered action's Outcome.failed"""
    job = ScheduleJob.from_dict({
        "id": "fail_job",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "fail_action",
        "notify": "silent",
    })
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[])
    sch.register_action("fail_action", lambda j: Outcome.failed("FAILED", "err"))
    assert sch.execute_action(job) == Outcome.failed("FAILED", "err")


def test_registered_action_failure_creates_failed_marker(tmp_path: Path) -> None:
    """On register_action failure, _spawn_job writes failed markers."""
    job = ScheduleJob.from_dict({
        "id": "fail_marker_job",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "fail_action",
        "notify": "silent",
    })
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[job])
    sch.register_action("fail_action", lambda j: Outcome.failed("FAILED", "something went wrong"))
    sch.reload_jobs()
    d = date(2026, 5, 1)
    finished = threading.Event()
    sch._spawn_job(job, d, on_finish=finished.set)
    assert finished.wait()
    failed = sch.paths.failed_path("fail_marker_job", d)
    assert failed.is_file()


def test_slack_none_post_does_not_raise(tmp_path: Path) -> None:
    """slack=None Home PersonaScheduler rate _post() There is no exception."""
    job = ScheduleJob.from_dict({
        "id": "notify_job",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "slack_secretary",
    })
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[])
    sch._post(job, "test message")  # should not raise
def test_load_jobs_invalid_yaml_raises_config_error(tmp_path: Path) -> None:
    """Breakdown YAML Home ConfigError Send"""
    bad_yaml = tmp_path / "schedule.yaml"
    bad_yaml.write_text("jobs:\n  - id: [unclosed\n", encoding="utf-8")
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", yaml_path=bad_yaml)

    with pytest.raises(ConfigError, match="YAML load error"):
        sch._load_jobs()


def test_reload_jobs_cycle_logs_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#10217 AC2: cyclic depends_on logs ERROR with job ids."""
    job_a = ScheduleJob.from_dict({
        "id": "job_a_cycle",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
        "depends_on": ["job_b_cycle"],
    })
    job_b = ScheduleJob.from_dict({
        "id": "job_b_cycle",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
        "depends_on": ["job_a_cycle"],
    })
    sch = PersonaScheduler(
        slack=None, state_dir=tmp_path / "state", jobs=[job_a, job_b]
    )

    with caplog.at_level("ERROR", logger="mltgnt.scheduler.runner"):
        sch.reload_jobs()

    errors = [
        r
        for r in caplog.records
        if r.levelname == "ERROR" and r.name == "mltgnt.scheduler.runner"
    ]
    assert len(errors) == 1
    msg = errors[0].getMessage()
    assert "job_a_cycle" in msg or "job_b_cycle" in msg
    assert "depends_on" in msg


def test_post_without_slack_logs_job_id_not_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#10217 AC3: slack=None notify skips without logging post body."""
    job = ScheduleJob.from_dict({
        "id": "notify_no_slack",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "slack_custom",
        "slack_channel": "C000",
    })
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[job])
    sch.reload_jobs()

    with caplog.at_level("WARNING", logger="mltgnt.scheduler.runner"):
        result = sch._post_with_id(job, "secret body")

    assert result is None
    warnings = [
        r
        for r in caplog.records
        if r.levelname == "WARNING" and r.name == "mltgnt.scheduler.runner"
    ]
    assert len(warnings) == 1
    assert "notify_no_slack" in warnings[0].getMessage()
    assert not any("secret body" in r.getMessage() for r in caplog.records)


def test_reload_jobs_keeps_previous_jobs_on_config_error(tmp_path: Path) -> None:
    """reload_jobs Home YAML Existing when damaged jobs keep."""
    good_yaml = tmp_path / "schedule.yaml"
    good_yaml.write_text(
        "jobs:\n"
        "  - id: morning\n"
        "    enabled: true\n"
        "    mode: scheduled\n"
        "    every_day_at: '09:00'\n"
        "    action: noop\n"
        "    notify: silent\n",
        encoding="utf-8",
    )
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", yaml_path=good_yaml)
    sch.reload_jobs()
    assert len(sch._jobs) == 1
    assert sch._jobs[0].id == "morning"

    good_yaml.write_text("jobs:\n  - id: [unclosed\n", encoding="utf-8")
    sch.reload_jobs()
    assert len(sch._jobs) == 1
    assert sch._jobs[0].id == "morning"
def _raise_boom(job: ScheduleJob) -> Outcome:
    raise RuntimeError("boom")


def test_action_exception_marks_failed_and_notifies(tmp_path: Path) -> None:
    job = ScheduleJob.from_dict({
        "id": "boom_job",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "boom",
        "notify": "slack_secretary",
    })
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[job])
    sch.register_action("boom", _raise_boom)
    sch.reload_jobs()
    posted: list[str] = []
    sch._post = lambda j, text: posted.append(text)  # type: ignore[method-assign]
    finished = threading.Event()
    d = date(2026, 5, 1)

    sch._spawn_job(job, d, on_finish=finished.set)

    assert finished.wait()
    failed = sch.paths.failed_path("boom_job", d)
    assert failed.is_file()
    assert "RuntimeError: boom" in failed.read_text(encoding="utf-8")
    assert len(posted) == 1
    assert "RuntimeError" in posted[0] and "boom" in posted[0]
    assert "boom_job" not in sch._running


def test_interval_action_exception_notifies_without_failed_file(tmp_path: Path) -> None:
    job = ScheduleJob.from_dict({
        "id": "boom_interval",
        "mode": "interval",
        "interval_minutes": 10,
        "action": "boom",
        "notify": "slack_secretary",
    })
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[job])
    sch.register_action("boom", _raise_boom)
    sch.reload_jobs()
    posted: list[str] = []
    sch._post = lambda j, text: posted.append(text)  # type: ignore[method-assign]
    finished = threading.Event()
    d = date(2026, 5, 1)

    sch._spawn_job(job, d, on_finish=finished.set)

    assert finished.wait()
    assert not sch.paths.failed_path("boom_interval", d).exists()
    assert len(posted) == 1
    assert "boom" in posted[0]


def test_tick_prunes_once_per_day(tmp_path: Path) -> None:
    sch = PersonaScheduler(
        slack=None, state_dir=tmp_path / "state", jobs=[], state_keep_days=7
    )
    sch.reload_jobs()
    calls: list[tuple[date, int]] = []
    sch.paths.prune = lambda today, keep_days=30: calls.append((today, keep_days)) or 0  # type: ignore[method-assign]

    sch.tick(dt_jst(2026, 4, 17, 10, 0))
    sch.tick(dt_jst(2026, 4, 17, 10, 1))
    assert calls == [(date(2026, 4, 17), 7)]

    sch.tick(dt_jst(2026, 4, 18, 0, 0))
    assert calls == [(date(2026, 4, 17), 7), (date(2026, 4, 18), 7)]


def test_tick_survives_prune_exception(tmp_path: Path) -> None:
    sch = make_scheduler(tmp_path / "state", [])

    def _bad_prune(today: date, keep_days: int = 30) -> int:
        raise OSError("nope")

    sch.paths.prune = _bad_prune  # type: ignore[method-assign]
    sch.tick(dt_jst(2026, 4, 17, 10, 0))  # must not raise


def test_tick_prune_removes_old_state(tmp_path: Path) -> None:
    sch = make_scheduler(tmp_path / "state", [])
    old = sch.paths.done_path("old_job", date(2026, 1, 1))
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text("ok", encoding="utf-8")
    sch.tick(dt_jst(2026, 4, 17, 10, 0))
    assert not old.exists()


def test_chain_every_run_collision_logs_and_writes_no_state(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    upstream = ScheduleJob.from_dict({
        "id": "probe_up",
        "mode": "interval",
        "interval_minutes": 10,
        "action": "probe",
        "notify": "silent",
    })
    dependent = ScheduleJob.from_dict({
        "id": "act_down",
        "mode": "chained",
        "chain_every_run": True,
        "depends_on": ["probe_up"],
        "action": "capture",
        "notify": "silent",
    })
    sch = PersonaScheduler(
        slack=None, state_dir=tmp_path / "state", jobs=[upstream, dependent]
    )
    sch.register_action("probe", lambda j: Outcome.ok("out"))
    called: list[str] = []
    sch.register_action("capture", lambda j: (called.append("x") or Outcome.ok()))
    sch.reload_jobs()
    sch._running.add("act_down")  # downstream still running from a previous run
    finished = threading.Event()
    d = date(2026, 4, 17)

    with caplog.at_level("ERROR", logger="mltgnt.scheduler.runner"):
        sch._spawn_job(upstream, d, on_finish=finished.set)
        assert finished.wait()

    assert called == []
    assert any(
        "act_down" in r.getMessage() and r.levelname == "ERROR" for r in caplog.records
    )
    assert not sch.paths.skipped_path("act_down", d).exists()
    assert not sch.paths.failed_path("act_down", d).exists()
    assert not sch.paths.done_path("act_down", d).exists()


def test_stop_stops_background_thread(tmp_path: Path) -> None:
    sch = make_scheduler(tmp_path / "state", [])
    sch.start_background()
    thread = sch._thread
    assert thread is not None
    sch.stop()
    thread.join()
    assert not thread.is_alive()

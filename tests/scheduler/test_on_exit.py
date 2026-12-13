"""
tests/scheduler/test_on_exit.py — skip propagation to dependents (Issue #2380)

3 cases:
  1. chained dependency skipped → self also skipped_path; execute_action not called
  2. scheduled dependency skipped → self also skipped_path; execute_action not called
  3. fuzzy_window dependency skipped → self also skipped_path; execute_action not called
"""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from mltgnt.scheduler.models import ScheduleJob
from mltgnt.scheduler.runner import PersonaScheduler
from mltgnt.scheduler.state import SchedulePaths

TZ = ZoneInfo("Asia/Tokyo")


def dt_jst(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=TZ)


def make_scheduler(state_dir: Path, jobs: list[ScheduleJob]) -> PersonaScheduler:
    sch = PersonaScheduler(slack=None, state_dir=state_dir, jobs=jobs)
    sch.reload_jobs()
    return sch


# ---------------------------------------------------------------------------
# Case 1: chained dependency skipped → self also skipped_path; execute_action not called
# ---------------------------------------------------------------------------

def test_chained_dep_skipped_propagates_skip(tmp_path: Path) -> None:
    dep = ScheduleJob.from_dict({
        "id": "dep_job",
        "mode": "scheduled",
        "every_day_at": "09:00",
        "action": "noop",
        "notify": "silent",
    })
    child = ScheduleJob.from_dict({
        "id": "child_job",
        "mode": "chained",
        "action": "noop",
        "notify": "silent",
        "depends_on": ["dep_job"],
    })
    sch = make_scheduler(tmp_path, [dep, child])
    d = date(2026, 7, 21)

    # Mark dependency as skipped
    sch._mark_skipped(dep, d)

    now = dt_jst(2026, 7, 21, 10, 0)
    with patch.object(sch, "execute_action") as mock_exec:
        sch.tick(now)

    mock_exec.assert_not_called()
    assert sch.paths.skipped_path(child.id, d).is_file()
    assert not sch.paths.done_path(child.id, d).is_file()
    assert not sch.paths.failed_path(child.id, d).is_file()


# ---------------------------------------------------------------------------
# Case 2: scheduled dependency skipped → self also skipped_path; execute_action not called
# ---------------------------------------------------------------------------

def test_scheduled_dep_skipped_propagates_skip(tmp_path: Path) -> None:
    dep = ScheduleJob.from_dict({
        "id": "dep_sched",
        "mode": "scheduled",
        "every_day_at": "09:00",
        "action": "noop",
        "notify": "silent",
    })
    child = ScheduleJob.from_dict({
        "id": "child_sched",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
        "depends_on": ["dep_sched"],
    })
    sch = make_scheduler(tmp_path, [dep, child])
    d = date(2026, 7, 21)

    sch._mark_skipped(dep, d)

    now = dt_jst(2026, 7, 21, 10, 0)
    with patch.object(sch, "execute_action") as mock_exec:
        sch.tick(now)

    mock_exec.assert_not_called()
    assert sch.paths.skipped_path(child.id, d).is_file()
    assert not sch.paths.done_path(child.id, d).is_file()
    assert not sch.paths.failed_path(child.id, d).is_file()


# ---------------------------------------------------------------------------
# Case 3: fuzzy_window dependency skipped → self also skipped_path; execute_action not called
# ---------------------------------------------------------------------------

def test_fuzzy_window_dep_skipped_propagates_skip(tmp_path: Path) -> None:
    dep = ScheduleJob.from_dict({
        "id": "dep_fuzzy",
        "mode": "scheduled",
        "every_day_at": "08:00",
        "action": "noop",
        "notify": "silent",
    })
    child = ScheduleJob.from_dict({
        "id": "child_fuzzy",
        "mode": "fuzzy_window",
        "window_start": "09:00",
        "window_end": "11:00",
        "fuzzy_method": "hash",
        "action": "noop",
        "notify": "silent",
        "depends_on": ["dep_fuzzy"],
    })
    sch = make_scheduler(tmp_path, [dep, child])
    d = date(2026, 7, 21)

    sch._mark_skipped(dep, d)

    # Write planned so the hash-chosen run_minute comes before 10:00
    sch._write_planned_minute(child, d, 9 * 60)  # 09:00

    now = dt_jst(2026, 7, 21, 10, 0)
    with patch.object(sch, "execute_action") as mock_exec:
        sch.tick(now)

    mock_exec.assert_not_called()
    assert sch.paths.skipped_path(child.id, d).is_file()
    assert not sch.paths.done_path(child.id, d).is_file()
    assert not sch.paths.failed_path(child.id, d).is_file()

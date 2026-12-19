"""Reject chained jobs that depend on upstreams with no daily done mark (Issue #10463)."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from mltgnt.exceptions import ConfigError
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.scheduler.runner import PersonaScheduler

_RUNNER_LOGGER = "mltgnt.scheduler.runner"


def _interval(job_id: str = "check") -> ScheduleJob:
    return ScheduleJob.from_dict({
        "id": job_id,
        "mode": "interval",
        "interval_minutes": 10,
        "action": "noop",
        "notify": "silent",
    })


def _plain_chained(
    job_id: str = "act",
    *,
    depends_on: list[str],
    **overrides: object,
) -> ScheduleJob:
    data: dict[str, object] = {
        "id": job_id,
        "mode": "chained",
        "depends_on": depends_on,
        "action": "noop",
        "notify": "silent",
    }
    data.update(overrides)
    return ScheduleJob.from_dict(data)


def _scheduled_daily(job_id: str = "daily") -> ScheduleJob:
    return ScheduleJob.from_dict({
        "id": job_id,
        "mode": "scheduled",
        "every_day_at": "08:00",
        "action": "noop",
        "notify": "silent",
    })


def _chain_every_run_upstream(
    job_id: str = "check",
    depends_on: str = "daily",
) -> ScheduleJob:
    return ScheduleJob.from_dict({
        "id": job_id,
        "mode": "chained",
        "chain_every_run": True,
        "depends_on": [depends_on],
        "action": "noop",
        "notify": "silent",
    })


def _error_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelname == "ERROR" and r.name == _RUNNER_LOGGER
    ]


def test_reload_rejects_plain_chain_after_interval(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #10463 AC1."""
    jobs = [_interval(), _plain_chained(depends_on=["check"])]
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=jobs)
    with caplog.at_level(logging.ERROR, logger=_RUNNER_LOGGER):
        sch.reload_jobs()
    assert sch._jobs == []
    msgs = _error_messages(caplog)
    assert len(msgs) == 1
    assert "act" in msgs[0] and "chain_every_run" in msgs[0]


def test_reload_rejects_plain_chain_after_chain_every_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #10463 AC2."""
    jobs = [
        _scheduled_daily(),
        _chain_every_run_upstream(),
        _plain_chained(depends_on=["check"]),
    ]
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=jobs)
    with caplog.at_level(logging.ERROR, logger=_RUNNER_LOGGER):
        sch.reload_jobs()
    assert sch._jobs == []
    msgs = _error_messages(caplog)
    assert len(msgs) == 1
    assert "act" in msgs[0] and "chain_every_run" in msgs[0]


def test_reload_accepts_chain_every_run_downstream(tmp_path: Path) -> None:
    """Issue #10463 AC3."""
    jobs = [
        _interval(),
        _plain_chained(depends_on=["check"], chain_every_run=True),
    ]
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=jobs)
    sch.reload_jobs()
    assert {j.id for j in sch._jobs} == {"check", "act"}


def test_reload_accepts_chain_with_every_day_at_fallback(tmp_path: Path) -> None:
    """Issue #10463 AC4."""
    jobs = [
        _interval(),
        _plain_chained(depends_on=["check"], every_day_at="09:00"),
    ]
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=jobs)
    sch.reload_jobs()
    assert {j.id for j in sch._jobs} == {"check", "act"}


def test_reload_accepts_plain_chain_after_daily_job(tmp_path: Path) -> None:
    """Issue #10463 AC5."""
    jobs = [_scheduled_daily(), _plain_chained(depends_on=["daily"])]
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=jobs)
    sch.reload_jobs()
    assert {j.id for j in sch._jobs} == {"daily", "act"}


def test_start_background_refuses_never_firing_chain(tmp_path: Path) -> None:
    """Issue #10463 AC6."""
    jobs = [_interval(), _plain_chained(depends_on=["check"])]
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=jobs)
    with pytest.raises(ConfigError) as exc:
        sch.start_background()
    assert "act" in str(exc.value)
    assert sch._thread is None

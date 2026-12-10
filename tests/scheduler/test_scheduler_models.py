"""ScheduleJob model and on_exit policy tests."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from mltgnt.scheduler import ScheduleJob
from mltgnt.scheduler.models import OnExitPolicy
from mltgnt.scheduler.state import SchedulePaths as _SchedulePaths

def test_from_dict_valid_scheduled() -> None:
    """Valid scheduled Job fields are set correctly."""
    job = ScheduleJob.from_dict({
        "id": "test_job",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
    })
    assert job.id == "test_job"
    assert job.mode == "scheduled"
    assert job.every_day_at == "10:00"
    assert job.action == "noop"
    assert job.notify == "silent"
    assert job.enabled is True


def test_from_dict_invalid_mode_raises() -> None:
    """`mode` outside scheduled|fuzzy_window|interval|chained → ValueError."""
    with pytest.raises(ValueError, match="unknown mode"):
        ScheduleJob.from_dict({
            "id": "bad",
            "mode": "unknown_mode",
            "action": "noop",
            "notify": "silent",
        })


def test_from_dict_invalid_hhmm_raises() -> None:
    """`every_day_at` not HH:MM → ValueError."""
    with pytest.raises(ValueError):
        ScheduleJob.from_dict({
            "id": "bad_time",
            "mode": "scheduled",
            "every_day_at": "25:99",
            "action": "noop",
            "notify": "silent",
        })


def test_overnight_fuzzy_window_raises() -> None:
    """Overnight fuzzy window → ValueError."""
    with pytest.raises(ValueError, match="overnight"):
        ScheduleJob.from_dict({
            "id": "overnight",
            "mode": "fuzzy_window",
            "window_start": "23:00",
            "window_end": "01:00",
            "action": "noop",
            "notify": "silent",
        })
def test_from_dict_on_exit_skip() -> None:
    """`on_exit: {nonzero: skip}` → `OnExitPolicy(nonzero="skip")`."""
    job = ScheduleJob.from_dict({
        "id": "j",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
        "on_exit": {"nonzero": "skip"},
    })
    assert job.on_exit == OnExitPolicy(nonzero="skip")


def test_from_dict_on_exit_fail_explicit() -> None:
    """`on_exit: {nonzero: fail}` → `OnExitPolicy(nonzero="fail")`."""
    job = ScheduleJob.from_dict({
        "id": "j",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
        "on_exit": {"nonzero": "fail"},
    })
    assert job.on_exit == OnExitPolicy(nonzero="fail")


def test_from_dict_on_exit_none() -> None:
    """`on_exit` Not specified → `job.on_exit is None`."""
    job = ScheduleJob.from_dict({
        "id": "j",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
    })
    assert job.on_exit is None


def test_from_dict_on_exit_invalid_value() -> None:
    """`on_exit: {nonzero: retry}` → `ValueError`."""
    with pytest.raises(ValueError, match="fail.*skip|skip.*fail"):
        ScheduleJob.from_dict({
            "id": "j",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "noop",
            "notify": "silent",
            "on_exit": {"nonzero": "retry"},
        })


def test_from_dict_on_exit_empty_dict() -> None:
    """`on_exit: {}` (English) → `ValueError`."""
    with pytest.raises(ValueError, match="nonzero"):
        ScheduleJob.from_dict({
            "id": "j",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "noop",
            "notify": "silent",
            "on_exit": {},
        })


def test_from_dict_on_exit_not_dict() -> None:
    """`on_exit: "skip"` () → `ValueError`."""
    with pytest.raises(ValueError, match="dict"):
        ScheduleJob.from_dict({
            "id": "j",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "noop",
            "notify": "silent",
            "on_exit": "skip",
        })


def test_from_dict_notify_silent_true_and_default() -> None:
    """Issue #8287 AC1."""
    with_silent = ScheduleJob.from_dict({
        "id": "j",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "slack_secretary",
        "notify_silent": True,
    })
    assert with_silent.notify_silent is True
    default = ScheduleJob.from_dict({
        "id": "j2",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
    })
    assert default.notify_silent is False


def test_from_dict_notify_silent_non_bool_raises() -> None:
    """Issue #8287 AC2."""
    with pytest.raises(ValueError, match="notify_silent"):
        ScheduleJob.from_dict({
            "id": "j",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "noop",
            "notify": "silent",
            "notify_silent": "yes",
        })


def test_from_dict_ac1_unknown_job_key_value_error() -> None:
    """Issue #9173 AC1: bogus job keys raise ValueError with id and key in message."""
    with pytest.raises(ValueError) as exc_info:
        ScheduleJob.from_dict({
            "id": "j1",
            "mode": "interval",
            "interval_minutes": 5,
            "bogus_key": 1,
            "action": "noop",
            "notify": "silent",
        })
    msg = str(exc_info.value)
    assert "j1" in msg
    assert "bogus_key" in msg


def test_from_dict_ac2_on_exits_suggestion() -> None:
    """Issue #9173 AC2: on_exits typo suggests on_exit in message."""
    with pytest.raises(ValueError) as exc_info:
        ScheduleJob.from_dict({
            "id": "j1",
            "mode": "interval",
            "interval_minutes": 5,
            "on_exits": {},
            "action": "noop",
            "notify": "silent",
        })
    msg = str(exc_info.value)
    assert "on_exits" in msg
    assert "did you mean 'on_exit'" in msg


def test_from_dict_ac3_chained_all_job_keys_load() -> None:
    """Issue #9173 AC3: chained job with depends_on and all known keys loads."""
    job = ScheduleJob.from_dict({
        "id": "chain1",
        "mode": "chained",
        "action": "noop",
        "notify": "silent",
        "notify_silent": False,
        "timezone": "Asia/Tokyo",
        "enabled": True,
        "action_args": {},
        "every_day_at": "10:00",
        "interval_minutes": 5,
        "window_start": "09:00",
        "window_end": "11:00",
        "fuzzy_method": "hash",
        "on_window_missed": "notify",
        "slack_channel": None,
        "timeout_seconds": 600,
        "memory": False,
        "persona": None,
        "depends_on": ["upstream"],
        "on_chain_failure": "abort_notify",
        "every_week_on": None,
        "on_exit": {"nonzero": "fail"},
        "chain_every_run": True,
    })
    assert job.id == "chain1"
    assert job.depends_on == ["upstream"]


def test_from_dict_ac4_action_args_unknown_keys_allowed() -> None:
    """Issue #9173 AC4: unknown keys inside action_args are allowed."""
    job = ScheduleJob.from_dict({
        "id": "j1",
        "mode": "interval",
        "interval_minutes": 5,
        "action": "noop",
        "notify": "silent",
        "action_args": {"bogus_arg": 1},
    })
    assert job.action_args == {"bogus_arg": 1}


def test_from_dict_rejects_unknown_job_key() -> None:
    """Issue #9173: unknown job fields are rejected when parsing."""
    with pytest.raises(ValueError, match="every_dayt") as exc_info:
        ScheduleJob.from_dict({
            "id": "j",
            "mode": "scheduled",
            "every_dayt": "10:00",
            "every_day_at": "10:00",
            "action": "noop",
            "notify": "silent",
        })
    msg = str(exc_info.value)
    assert "every_day_at" in msg


def test_skipped_path_format(tmp_path: Path) -> None:
    """`SchedulePaths.skipped_path("j1", date(2026,1,1))` → `<state_dir>/skipped/j1_2026-01-01.skipped`."""
    p = _SchedulePaths(tmp_path / "state")
    result = p.skipped_path("j1", date(2026, 1, 1))
    assert result == tmp_path / "state" / "skipped" / "j1_2026-01-01.skipped"


def test_from_dict_unknown_key_without_id_uses_placeholder() -> None:
    """Issue #9173: missing id is reported as job <unknown>."""
    with pytest.raises(ValueError, match=r"^job <unknown>: unknown keys: bogus_key"):
        ScheduleJob.from_dict({"mode": "interval", "bogus_key": 1})

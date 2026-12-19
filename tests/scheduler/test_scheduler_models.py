"""ScheduleJob model tests."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from mltgnt.scheduler import ScheduleJob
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
def test_from_dict_on_exit_removed() -> None:
    """AC3: `on_exit` is rejected with the job id and the migration hint."""
    with pytest.raises(ValueError) as exc_info:
        ScheduleJob.from_dict({
            "id": "j_on_exit",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "noop",
            "notify": "silent",
            "on_exit": {"nonzero": "skip"},
        })
    msg = str(exc_info.value)
    assert "j_on_exit" in msg
    assert "on_exit was removed" in msg
    assert "PIPELINE_STATUS: SKIPPED" in msg


@pytest.mark.parametrize("enable_pipeline", [True, False])
def test_from_dict_enable_pipeline_removed(enable_pipeline: bool) -> None:
    """AC2: enable_pipeline is rejected with the job id and chain_every_run hint."""
    with pytest.raises(ValueError) as exc_info:
        ScheduleJob.from_dict({
            "id": "j_pipe",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "skill",
            "notify": "silent",
            "action_args": {"skill": "s", "enable_pipeline": enable_pipeline},
        })
    msg = str(exc_info.value)
    assert "j_pipe" in msg
    assert "enable_pipeline was removed" in msg
    assert "chain_every_run" in msg


def test_from_dict_on_exit_removed_before_unknown_key_check() -> None:
    """The on_exit message wins over the generic unknown-keys message."""
    with pytest.raises(ValueError) as exc_info:
        ScheduleJob.from_dict({
            "id": "j",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "noop",
            "notify": "silent",
            "on_exit": "skip",
            "bogus_key": 1,
        })
    msg = str(exc_info.value)
    assert "on_exit was removed" in msg
    assert "unknown keys" not in msg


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


def test_from_dict_ac2_typo_suggestion() -> None:
    """Issue #9173 AC2: a typo suggests the closest known key in the message."""
    with pytest.raises(ValueError) as exc_info:
        ScheduleJob.from_dict({
            "id": "j1",
            "mode": "interval",
            "interval_minutes": 5,
            "on_chain_failures": "silent",
            "action": "noop",
            "notify": "silent",
        })
    msg = str(exc_info.value)
    assert "on_chain_failures" in msg
    assert "did you mean 'on_chain_failure'" in msg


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


@pytest.mark.parametrize(
    "every_week_on",
    [
        ["monday", "funday"],
        [],
        ["monday", "monday"],
    ],
)
def test_from_dict_every_week_on_invalid_list_raises(every_week_on: list[str]) -> None:
    """Issue #10342 AC4."""
    with pytest.raises(ValueError):
        ScheduleJob.from_dict({
            "id": "j1",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "every_week_on": every_week_on,
            "action": "noop",
            "notify": "silent",
        })


@pytest.mark.parametrize(
    "mode,extra",
    [
        ("interval", {"interval_minutes": 5}),
        ("chained", {"depends_on": ["up"]}),
    ],
)
def test_from_dict_every_week_on_rejected_for_interval_and_chained(
    mode: str,
    extra: dict,
) -> None:
    """Issue #10342 AC5."""
    raw = {
        "id": "j1",
        "mode": mode,
        "every_week_on": "monday",
        "action": "noop",
        "notify": "silent",
        **extra,
    }
    if mode == "chained":
        raw["every_day_at"] = "10:00"
    with pytest.raises(ValueError, match="only valid for mode scheduled or fuzzy_window"):
        ScheduleJob.from_dict(raw)

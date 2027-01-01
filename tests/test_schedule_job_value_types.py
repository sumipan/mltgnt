from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.exceptions import ScheduleConfigError
from mltgnt.scheduler.loader import load_schedule_jobs

BASE = '  - id: j1\n    mode: scheduled\n    action: noop\n    every_day_at: "09:00"\n'


def _load(tmp_path: Path, text: str):
    p = tmp_path / "schedule.yaml"
    p.write_text("jobs:\n" + text, encoding="utf-8")
    return load_schedule_jobs(p, default_timezone="UTC")


@pytest.mark.parametrize(
    ("extra", "jid", "key"),
    [
        ('    enabled: "false"\n', "j1", "enabled"),
        ("    depends_on: x\n", "j1", "depends_on"),
        ("    on_chain_failure: abort_notfy\n", "j1", "on_chain_failure"),
    ],
)
def test_bad_value_raises(tmp_path: Path, extra: str, jid: str, key: str) -> None:
    with pytest.raises(ScheduleConfigError) as ei:
        _load(tmp_path, BASE + extra)
    assert ei.value.code == "SCHEDULE_INVALID"
    assert ei.value.hint
    assert jid in str(ei.value)
    assert key in str(ei.value)


def test_null_id_raises(tmp_path: Path) -> None:
    text = "  - id: null\n    mode: scheduled\n    action: noop\n    every_day_at: \"09:00\"\n"
    with pytest.raises(ScheduleConfigError) as ei:
        _load(tmp_path, text)
    assert ei.value.code == "SCHEDULE_INVALID"
    assert ei.value.hint
    assert "<unknown>" in str(ei.value)
    assert "id" in str(ei.value)
    assert "None" not in str(ei.value)


def test_defaults(tmp_path: Path) -> None:
    (job,) = _load(tmp_path, BASE)
    assert job.enabled is True
    assert job.depends_on == []
    assert job.on_chain_failure == "abort_notify"


def test_valid_explicit_values(tmp_path: Path) -> None:
    extra = "    on_chain_failure: silent\n    enabled: false\n"
    (job,) = _load(tmp_path, BASE + extra)
    assert job.depends_on == []
    assert job.on_chain_failure == "silent"
    assert job.enabled is False


def test_depends_on_null_rejected(tmp_path: Path) -> None:
    with pytest.raises(ScheduleConfigError) as ei:
        _load(tmp_path, BASE + "    depends_on: null\n")
    assert ei.value.code == "SCHEDULE_INVALID"
    assert "depends_on" in str(ei.value)
    assert ei.value.hint


@pytest.mark.parametrize(
    "extra",
    [
        "    interval_minutes: true\n",
        "    interval_minutes: 1.5\n",
        "    chain_every_run: yes\n",
        "    every_week_on: ''\n",
    ],
)
def test_wrong_scalar_types_rejected(tmp_path: Path, extra: str) -> None:
    with pytest.raises(ScheduleConfigError) as ei:
        _load(tmp_path, BASE.replace("mode: scheduled", "mode: interval") + extra)
    assert ei.value.code == "SCHEDULE_INVALID"
    assert ei.value.hint


def test_quoted_integer_still_loads(tmp_path: Path) -> None:
    (job,) = _load(tmp_path, BASE.replace("mode: scheduled", "mode: interval") + '    interval_minutes: "30"\n')
    assert job.interval_minutes == 30

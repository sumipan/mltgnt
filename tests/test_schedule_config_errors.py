from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.cli.main import main
from mltgnt.exceptions import ConfigError, ScheduleConfigError
from mltgnt.scheduler import PersonaScheduler
from mltgnt.scheduler.loader import load_schedule_jobs
from mltgnt.scheduler.models import _JOB_KEYS

_UNKNOWN_TOP = "jobs: []\nbogus: 1\n"
_UNKNOWN_JOB = (
    "jobs:\n"
    "  - id: a\n"
    "    mode: interval\n"
    "    action: x\n"
    "    interval_minutes: 5\n"
    "    bogus: 1\n"
)


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "schedule.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def _assert_compat(err: BaseException) -> None:
    assert isinstance(err, ConfigError)
    assert isinstance(err, ValueError)


def test_unknown_top_key(tmp_path):
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(_write(tmp_path, _UNKNOWN_TOP))
    _assert_compat(ei.value)
    assert ei.value.code == "SCHEDULE_UNKNOWN_KEY"
    assert ei.value.hint == "Allowed: jobs"


def test_unknown_job_key(tmp_path):
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(_write(tmp_path, _UNKNOWN_JOB))
    _assert_compat(ei.value)
    assert ei.value.code == "SCHEDULE_UNKNOWN_KEY"
    assert ei.value.hint == "Allowed: " + ", ".join(sorted(_JOB_KEYS))


@pytest.mark.parametrize(
    "text",
    [
        "jobs: foo\n",
        "jobs: [\n",
        "- 1\n",
        "jobs:\n  - foo\n",
        "jobs:\n  - id: a\n    mode: interval\n",
        "jobs:\n  - id: a\n    mode: scheduled\n    action: x\n    every_day_at: '25:00'\n",
    ],
)
def test_invalid(tmp_path, text):
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(_write(tmp_path, text))
    _assert_compat(ei.value)
    assert ei.value.code == "SCHEDULE_INVALID"


def test_missing_required_key_message(tmp_path):
    with pytest.raises(ScheduleConfigError, match="missing required key 'action'"):
        load_schedule_jobs(_write(tmp_path, "jobs:\n  - id: a\n    mode: interval\n"))


def test_scheduler_keeps_code_and_hint(tmp_path):
    path = _write(tmp_path, _UNKNOWN_JOB)
    sched = PersonaScheduler(None, state_dir=tmp_path / "state", yaml_path=path)
    with pytest.raises(ScheduleConfigError) as ei:
        sched._load_all_jobs()
    assert ei.value.code == "SCHEDULE_UNKNOWN_KEY"
    assert ei.value.hint == "Allowed: " + ", ".join(sorted(_JOB_KEYS))


def test_cli_run_once_unknown_key(tmp_path, monkeypatch, capsys):
    path = _write(tmp_path, _UNKNOWN_JOB)
    (tmp_path / "sched_factory_mod.py").write_text(
        "from pathlib import Path\n"
        "from mltgnt.scheduler import PersonaScheduler\n"
        "def make():\n"
        f"    return PersonaScheduler(None, state_dir=Path({str(tmp_path / 'state')!r}),"
        f" yaml_path=Path({str(path)!r}))\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(SystemExit) as ei:
        main(["schedule", "run-once", "x", "--scheduler", "sched_factory_mod:make"])
    err = capsys.readouterr().err
    assert ei.value.code == 2
    assert err.startswith("error[SCHEDULE_UNKNOWN_KEY]: ")
    assert "\nhint: Allowed: " in err

from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.cli.main import main
from mltgnt.exceptions import ConfigError, ScheduleConfigError
from mltgnt.scheduler import PersonaScheduler
from mltgnt.scheduler.loader import load_schedule_jobs
from mltgnt.scheduler.models import _JOB_KEYS, SCHEDULE_ACTIONS, ScheduleJob

_UNKNOWN_TOP = "jobs: []\nbogus: 1\n"
_UNKNOWN_JOB = (
    "jobs:\n"
    "  - id: a\n"
    "    mode: interval\n"
    "    action: noop\n"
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
        load_schedule_jobs(_write(tmp_path, _UNKNOWN_TOP), default_timezone="UTC")
    _assert_compat(ei.value)
    assert ei.value.code == "SCHEDULE_UNKNOWN_KEY"
    assert ei.value.hint == "Allowed: jobs"


def test_unknown_job_key(tmp_path):
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(_write(tmp_path, _UNKNOWN_JOB), default_timezone="UTC")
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
        "jobs:\n  - id: a\n    mode: scheduled\n    action: noop\n    every_day_at: '25:00'\n",
    ],
)
def test_invalid(tmp_path, text):
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(_write(tmp_path, text), default_timezone="UTC")
    _assert_compat(ei.value)
    assert ei.value.code == "SCHEDULE_INVALID"


def test_missing_required_key_message(tmp_path):
    with pytest.raises(ScheduleConfigError, match="missing required key 'action'"):
        load_schedule_jobs(_write(tmp_path, "jobs:\n  - id: a\n    mode: interval\n"), default_timezone="UTC")


def test_scheduler_keeps_code_and_hint(tmp_path):
    path = _write(tmp_path, _UNKNOWN_JOB)
    sched = PersonaScheduler(None, state_dir=tmp_path / "state", yaml_path=path, timezone="UTC")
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
        f" yaml_path=Path({str(path)!r}), timezone='UTC')\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(SystemExit) as ei:
        main(["schedule", "run-once", "x", "--scheduler", "sched_factory_mod:make"])
    err = capsys.readouterr().err
    assert ei.value.code == 2
    assert err.startswith("error[SCHEDULE_UNKNOWN_KEY]: ")
    assert "\nhint: Allowed: " in err


def _notify_job(extra: str) -> str:
    return (
        "jobs:\n"
        "  - id: a\n"
        "    mode: interval\n"
        "    action: noop\n"
        "    interval_minutes: 5\n" + extra
    )


def test_notify_post_silent_and_space_load(tmp_path):
    for extra in ("    notify: post\n", "    notify: silent\n"):
        jobs = load_schedule_jobs(_write(tmp_path, _notify_job(extra)), default_timezone="UTC")
        assert jobs[0].space is None
    jobs = load_schedule_jobs(
        _write(tmp_path, _notify_job("    notify: post\n    space: C1\n")),
        default_timezone="UTC",
    )
    assert jobs[0].space == "C1"


def test_notify_slack_secretary_removed(tmp_path):
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(_write(tmp_path, _notify_job("    notify: slack_secretary\n")), default_timezone="UTC")
    assert ei.value.code == "SCHEDULE_INVALID"
    assert "slack_secretary" in str(ei.value)
    assert "job a" in str(ei.value)
    assert "notify: post" in ei.value.hint


def test_notify_slack_custom_removed(tmp_path):
    text = _notify_job("    notify: slack_custom\n    slack_channel: C1\n")
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(_write(tmp_path, text), default_timezone="UTC")
    assert ei.value.code == "SCHEDULE_INVALID"
    assert "slack_custom" in str(ei.value)
    assert "space: C1" in ei.value.hint


def test_slack_custom_without_channel_hint(tmp_path):
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(_write(tmp_path, _notify_job("    notify: slack_custom\n")), default_timezone="UTC")
    assert "space: <channel>" in ei.value.hint


def test_slack_channel_key_removed(tmp_path):
    text = _notify_job("    notify: post\n    slack_channel: C1\n")
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(_write(tmp_path, text), default_timezone="UTC")
    assert ei.value.code == "SCHEDULE_INVALID"
    assert "slack_channel" in str(ei.value)
    assert "space" in ei.value.hint


def test_slack_channel_not_a_field():
    import dataclasses

    from mltgnt.scheduler.models import ScheduleJob

    assert "slack_channel" not in _JOB_KEYS
    assert "slack_channel" not in {f.name for f in dataclasses.fields(ScheduleJob)}


def test_should_notify_slack_post_only(tmp_path):
    sched = PersonaScheduler(
        None, state_dir=tmp_path / "state", yaml_path=tmp_path / "s.yaml",
        timezone="UTC",
    )
    post = load_schedule_jobs(_write(tmp_path, _notify_job("    notify: post\n")), default_timezone="UTC")[0]
    silent = load_schedule_jobs(_write(tmp_path, _notify_job("    notify: silent\n")), default_timezone="UTC")[0]
    assert sched._should_notify_slack(post) is True
    assert sched._should_notify_slack(silent) is False


def test_cli_run_once_slack_secretary(tmp_path, monkeypatch, capsys):
    path = _write(tmp_path, _notify_job("    notify: slack_secretary\n"))
    (tmp_path / "sched_factory_mod2.py").write_text(
        "from pathlib import Path\n"
        "from mltgnt.scheduler import PersonaScheduler\n"
        "def make():\n"
        f"    return PersonaScheduler(None, state_dir=Path({str(tmp_path / 'state')!r}),"
        f" yaml_path=Path({str(path)!r}), timezone='UTC')\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(SystemExit) as ei:
        main(["schedule", "run-once", "x", "--scheduler", "sched_factory_mod2:make"])
    err = capsys.readouterr().err
    assert ei.value.code == 2
    assert err.startswith("error[SCHEDULE_INVALID]: ")
    assert "hint: use notify: post" in err


def _job_yaml(extra: str, mode: str = "interval") -> str:
    return f"jobs:\n  - id: a\n    mode: {mode}\n    action: noop\n{extra}"


def _bad_cases(tmp_path):
    cases = []

    def _write_case(text: str) -> Path:
        d = tmp_path / f"case{len(cases)}"
        d.mkdir()
        return _write(d, text)

    cases.append(
        (_write_case(_job_yaml("    interval_minutes: 5\n    timeout_seconds: abc\n")),
         "timeout_seconds", "timeout_seconds: 600")
    )
    cases.append(
        (_write_case(_job_yaml("    interval_minutes: 5\n    action_args:\n      timeout_seconds: abc\n")),
         "timeout_seconds", "timeout_seconds: 600")
    )
    cases.append(
        (_write_case(_job_yaml("    interval_minutes: abc\n")),
         "interval_minutes", "interval_minutes: 30")
    )
    return cases


def test_non_integer_values_raise_schedule_error(tmp_path):
    for path, key, hint in _bad_cases(tmp_path):
        with pytest.raises(ScheduleConfigError) as ei:
            load_schedule_jobs(path, default_timezone="UTC")
        _assert_compat(ei.value)
        assert ei.value.code == "SCHEDULE_INVALID"
        assert "job a" in str(ei.value)
        assert key in str(ei.value)
        assert hint in ei.value.hint


def test_non_utf8_file(tmp_path):
    p = tmp_path / "schedule.yaml"
    p.write_bytes(b"\xff\xfe")
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(p, default_timezone="UTC")
    _assert_compat(ei.value)
    assert ei.value.code == "SCHEDULE_INVALID"
    assert str(p) in str(ei.value)


def test_errors_caught_as_value_error(tmp_path):
    paths = [c[0] for c in _bad_cases(tmp_path)]
    bad = tmp_path / "bad"
    bad.mkdir()
    p = bad / "schedule.yaml"
    p.write_bytes(b"\xff\xfe")
    paths.append(p)
    for path in paths:
        try:
            load_schedule_jobs(path, default_timezone="UTC")
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


@pytest.mark.parametrize("t", ["600", '"600"'])
@pytest.mark.parametrize("i", ["30", '"30"'])
def test_accepted_integer_values_unchanged(tmp_path, t, i):
    p = _write(tmp_path, _job_yaml(f"    interval_minutes: {i}\n    timeout_seconds: {t}\n"))
    (job,) = load_schedule_jobs(p, default_timezone="UTC")
    assert job.timeout_seconds == 600
    assert job.interval_minutes == 30


def test_interval_zero_message_unchanged(tmp_path):
    p = _write(tmp_path, _job_yaml("    interval_minutes: 0\n"))
    with pytest.raises(ScheduleConfigError, match="interval requires interval_minutes > 0"):
        load_schedule_jobs(p, default_timezone="UTC")


def test_duplicate_id_in_one_file(tmp_path):
    job = "  - id: dup\n    mode: interval\n    action: noop\n    interval_minutes: 5\n"
    path = _write(tmp_path, "jobs:\n" + job + job)
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(path, default_timezone="UTC")
    _assert_compat(ei.value)
    assert ei.value.code == "SCHEDULE_INVALID"
    assert "dup" in str(ei.value)
    assert path.name in str(ei.value)
    assert ei.value.hint


_UNKNOWN_ACTION = (
    "jobs:\n"
    "  - id: hc\n"
    "    mode: interval\n"
    "    action: health_check\n"
    "    interval_minutes: 5\n"
)


def _assert_unknown_action(err: ScheduleConfigError) -> None:
    assert "hc" in str(err)
    assert "health_check" in str(err)
    for name in SCHEDULE_ACTIONS:
        assert name in err.hint
    assert "action: skill" in err.hint


def test_unknown_action_from_dict():
    raw = {"id": "hc", "mode": "interval", "action": "health_check", "interval_minutes": 5}
    with pytest.raises(ScheduleConfigError) as ei:
        ScheduleJob.from_dict(raw, default_timezone="UTC")
    _assert_unknown_action(ei.value)


def test_unknown_action_from_file(tmp_path):
    with pytest.raises(ScheduleConfigError) as ei:
        load_schedule_jobs(_write(tmp_path, _UNKNOWN_ACTION), default_timezone="UTC")
    _assert_unknown_action(ei.value)


def test_turn_job_loads_without_turn_handler(tmp_path):
    text = _UNKNOWN_ACTION.replace("health_check", "turn")
    jobs = load_schedule_jobs(_write(tmp_path, text), default_timezone="UTC")
    assert [j.action for j in jobs] == ["turn"]


@pytest.mark.parametrize("value", ["null", '""', "0", "false", "{}", "bogus"])
def test_jobs_must_be_list(tmp_path: Path, value: str) -> None:
    with pytest.raises(ScheduleConfigError) as info:
        load_schedule_jobs(_write(tmp_path, f"jobs: {value}\n"), default_timezone="UTC")
    assert info.value.code == "SCHEDULE_INVALID"
    assert "jobs must be a list" in str(info.value)
    assert info.value.hint


def test_missing_jobs_and_empty_file_mean_no_jobs(tmp_path: Path) -> None:
    assert load_schedule_jobs(_write(tmp_path, "{}\n"), default_timezone="UTC") == []
    assert load_schedule_jobs(_write(tmp_path, ""), default_timezone="UTC") == []


@pytest.mark.parametrize(
    "text",
    [
        "jobs: []\n1: x\n",
        "jobs:\n  - id: a\n    mode: interval\n    action: noop\n    interval_minutes: 5\n    1: x\n",
    ],
)
def test_non_string_key_is_unknown_key(tmp_path: Path, text: str) -> None:
    with pytest.raises(ScheduleConfigError) as info:
        load_schedule_jobs(_write(tmp_path, text), default_timezone="UTC")
    assert info.value.code == "SCHEDULE_UNKNOWN_KEY"
    assert info.value.hint

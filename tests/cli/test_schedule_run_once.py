"""Tests for mltgnt schedule run-once (Issue #10470)."""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from mltgnt.cli.main import main
from mltgnt.skill.outcome import Outcome

_RUN_JOB = "mltgnt.bridges.ghdag_bridge.run_job_with_reply"


def _clear_scheduler_modules() -> None:
    for mod_name in ("sched_factory", "sched_test_context"):
        sys.modules.pop(mod_name, None)


def _shell_run_job_with_reply(prompt: str, *args, **kwargs) -> tuple[Outcome, None]:
    proc = subprocess.run(prompt, shell=True, capture_output=True, text=True)
    body = proc.stdout
    if proc.returncode != 0 and not body.strip():
        body = proc.stderr
    return Outcome.ok(body), None


def _write_script_skill(
    tmp_path: Path,
    name: str,
    *,
    script_body: str = 'echo hello\necho "PIPELINE_STATUS: ACCEPTED"',
    markers: list[str] | None = None,
) -> None:
    skill_dir = tmp_path / "skills" / name
    script_dir = skill_dir / "scripts"
    script_dir.mkdir(parents=True)
    script = script_dir / "run.sh"
    script.write_text(script_body, encoding="utf-8")
    script.chmod(0o755)
    markers_yaml = ""
    if markers:
        joined = ", ".join(json.dumps(m) for m in markers)
        markers_yaml = f"skill_io: v1\nproduces:\n  status_markers: [{joined}]\n"
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        "---\n"
        f"name: {name}\n"
        "description: test skill\n"
        f"{markers_yaml}"
        "side_effects:\n"
        "  writes: []\n"
        "run:\n"
        "  - bash\n"
        "  - scripts/run.sh\n"
        "---\n\nbody\n",
        encoding="utf-8",
    )


def _write_schedule(
    tmp_path: Path,
    jobs: list[dict],
    *,
    path: Path | None = None,
) -> Path:
    schedule_path = path or (tmp_path / "schedule.yaml")
    schedule_path.write_text(
        yaml.safe_dump({"jobs": jobs}, sort_keys=False),
        encoding="utf-8",
    )
    return schedule_path


_RECORDING_MEDIA_SOURCE = textwrap.dedent(
    """\
    class RecordingMedia:
        def __init__(self):
            self.posts = []

        def post(self, text, channel, thread_ts=None, extra=None):
            self.posts.append((channel, text))
            return "msg-id"
    """
)


def _write_default_context(tmp_path: Path, *, with_recording_slack: bool = False) -> None:
    ctx_lines = ["slack = None", "actions = None"]
    if with_recording_slack:
        ctx_lines = [_RECORDING_MEDIA_SOURCE, "slack = RecordingMedia()", "actions = None"]
    (tmp_path / "sched_test_context.py").write_text(
        "\n".join(ctx_lines) + "\n",
        encoding="utf-8",
    )


def _write_scheduler_factory(
    tmp_path: Path,
    *,
    schedule_path: Path,
    state_dir: Path,
    reload_jobs: bool = False,
) -> str:
    factory_py = tmp_path / "sched_factory.py"
    factory_py.write_text(
        textwrap.dedent(
            f"""\
            from pathlib import Path

            import sched_test_context as ctx
            from mltgnt.scheduler import PersonaScheduler

            _TMP = Path({str(tmp_path)!r})
            _SCHEDULE = Path({str(schedule_path)!r})
            _STATE = Path({str(state_dir)!r})

            def build_scheduler():
                kwargs = {{
                    "slack": ctx.slack,
                    "state_dir": _STATE,
                    "yaml_path": _SCHEDULE,
                    "repo_root": _TMP,
                }}
                if ctx.actions is not None:
                    kwargs["actions"] = ctx.actions
                scheduler = PersonaScheduler(**kwargs)
                if {str(reload_jobs)}:
                    scheduler.reload_jobs()
                return scheduler
            """
        ),
        encoding="utf-8",
    )
    return "sched_factory:build_scheduler"


def _ok_job(job_id: str = "hello-job", **extra) -> dict:
    base = {
        "id": job_id,
        "mode": "scheduled",
        "every_day_at": "09:00",
        "action": "skill",
        "notify": "silent",
        "action_args": {"skill": "hello-skill"},
    }
    base.update(extra)
    return base


def _invoke_run_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_argv: list[str],
    *,
    schedule_jobs: list[dict],
    job_id: str | None = None,
    with_recording_slack: bool = False,
    script_body: str = 'echo hello\necho "PIPELINE_STATUS: ACCEPTED"',
    skill_name: str = "hello-skill",
    markers: list[str] | None = None,
) -> list[str]:
    _clear_scheduler_modules()
    monkeypatch.syspath_prepend(str(tmp_path))
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "jobs" / "done").mkdir(parents=True, exist_ok=True)
    _write_script_skill(
        tmp_path,
        skill_name,
        script_body=script_body,
        markers=markers or ["ACCEPTED"],
    )
    schedule_path = _write_schedule(tmp_path, schedule_jobs)
    _write_default_context(tmp_path, with_recording_slack=with_recording_slack)
    scheduler_spec = _write_scheduler_factory(
        tmp_path,
        schedule_path=schedule_path,
        state_dir=state_dir,
    )
    return [
        "schedule",
        "run-once",
        job_id or schedule_jobs[0]["id"],
        "--scheduler",
        scheduler_spec,
        *extra_argv,
    ]


def test_run_once_ok_prints_outcome_and_body(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Issue #10470 AC1."""
    argv = _invoke_run_once(monkeypatch, tmp_path, [], schedule_jobs=[_ok_job()])
    with patch(_RUN_JOB, side_effect=_shell_run_job_with_reply):
        with pytest.raises(SystemExit) as exc_info:
            main(argv)
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "outcome: ok" in out
    assert "status: ACCEPTED" in out
    assert "hello" in out


def test_run_once_contract_violation_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Issue #10470 AC2."""
    script = 'echo "PIPELINE_STATUS: BOGUS"'
    argv = _invoke_run_once(
        monkeypatch,
        tmp_path,
        [],
        schedule_jobs=[_ok_job()],
        script_body=script,
    )
    with patch(_RUN_JOB, side_effect=_shell_run_job_with_reply):
        with pytest.raises(SystemExit) as exc_info:
            main(argv)
    assert exc_info.value.code == 3
    out = capsys.readouterr().out
    assert "code: CONTRACT_VIOLATION" in out


def test_run_once_runs_disabled_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Issue #10470 AC3."""
    argv = _invoke_run_once(
        monkeypatch,
        tmp_path,
        [],
        schedule_jobs=[_ok_job(enabled=False)],
    )
    with patch(_RUN_JOB, side_effect=_shell_run_job_with_reply):
        with pytest.raises(SystemExit) as exc_info:
            main(argv)
    assert exc_info.value.code == 0
    assert "outcome: ok" in capsys.readouterr().out


def test_run_once_writes_no_state_and_fires_no_chain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Issue #10470 AC4."""
    _clear_scheduler_modules()
    jobs = [
        _ok_job("upstream"),
        {
            "id": "downstream",
            "mode": "chained",
            "chain_every_run": True,
            "depends_on": ["upstream"],
            "action": "chain_capture",
            "notify": "silent",
        },
    ]
    monkeypatch.syspath_prepend(str(tmp_path))
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "jobs" / "done").mkdir(parents=True, exist_ok=True)
    _write_script_skill(tmp_path, "hello-skill")
    schedule_path = _write_schedule(tmp_path, jobs)
    (tmp_path / "sched_test_context.py").write_text(
        textwrap.dedent(
            """\
            from mltgnt.skill.outcome import Outcome

            _CHAIN_CALLS = []

            def _chain_action(job):
                _CHAIN_CALLS.append(job.id)
                return Outcome.ok("chained")

            slack = None
            actions = {"chain_capture": _chain_action}
            """
        ),
        encoding="utf-8",
    )
    scheduler_spec = _write_scheduler_factory(
        tmp_path,
        schedule_path=schedule_path,
        state_dir=state_dir,
        reload_jobs=True,
    )
    argv = [
        "schedule",
        "run-once",
        "upstream",
        "--scheduler",
        scheduler_spec,
    ]
    with patch(_RUN_JOB, side_effect=_shell_run_job_with_reply):
        with pytest.raises(SystemExit) as exc_info:
            main(argv)
    assert exc_info.value.code == 0
    import sched_test_context as ctx

    assert ctx._CHAIN_CALLS == []
    for sub in ("done", "failed", "skipped", "running"):
        subdir = state_dir / sub
        if subdir.is_dir():
            assert list(subdir.iterdir()) == []


def test_run_once_without_notify_does_not_post(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Issue #10470 AC5."""
    job = _ok_job(notify="slack_custom", slack_channel="C-notify", memory=True)
    argv = _invoke_run_once(
        monkeypatch,
        tmp_path,
        [],
        schedule_jobs=[job],
        with_recording_slack=True,
    )
    with patch(_RUN_JOB, side_effect=_shell_run_job_with_reply):
        with pytest.raises(SystemExit) as exc_info:
            main(argv)
    assert exc_info.value.code == 0
    import sched_test_context as ctx

    assert len(ctx.slack.posts) == 0


def test_run_once_with_notify_posts_to_job_channel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Issue #10470 AC6."""
    job = _ok_job(notify="slack_custom", slack_channel="C-notify", memory=True)
    argv = _invoke_run_once(
        monkeypatch,
        tmp_path,
        ["--notify"],
        schedule_jobs=[job],
        with_recording_slack=True,
    )
    with patch(_RUN_JOB, side_effect=_shell_run_job_with_reply):
        with pytest.raises(SystemExit) as exc_info:
            main(argv)
    assert exc_info.value.code == 0
    import sched_test_context as ctx

    assert len(ctx.slack.posts) == 1
    channel, text = ctx.slack.posts[0]
    assert channel == "C-notify"
    assert "hello" in text


def test_run_once_unknown_job_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Issue #10470 AC7."""
    argv = _invoke_run_once(
        monkeypatch,
        tmp_path,
        [],
        schedule_jobs=[_ok_job(job_id="known")],
        job_id="missing-id",
    )
    with patch(_RUN_JOB, side_effect=_shell_run_job_with_reply):
        with pytest.raises(SystemExit) as exc_info:
            main(argv)
    assert exc_info.value.code == 1
    err = capsys.readouterr().err
    assert "error[SCHEDULE_JOB_NOT_FOUND]" in err
    assert "missing-id" in err


def test_run_once_refuses_while_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Issue #10470 AC8."""
    _clear_scheduler_modules()
    monkeypatch.syspath_prepend(str(tmp_path))
    state_dir = tmp_path / "state"
    running_dir = state_dir / "running"
    running_dir.mkdir(parents=True)
    (running_dir / "hello-job.json").write_text('{"job_id": "hello-job"}', encoding="utf-8")
    (tmp_path / "jobs" / "done").mkdir(parents=True, exist_ok=True)
    _write_script_skill(tmp_path, "hello-skill")
    schedule_path = _write_schedule(tmp_path, [_ok_job()])
    _write_default_context(tmp_path)
    scheduler_spec = _write_scheduler_factory(
        tmp_path,
        schedule_path=schedule_path,
        state_dir=state_dir,
    )
    argv = [
        "schedule",
        "run-once",
        "hello-job",
        "--scheduler",
        scheduler_spec,
    ]
    with patch(_RUN_JOB, side_effect=_shell_run_job_with_reply) as mock_run:
        with pytest.raises(SystemExit) as exc_info:
            main(argv)
    assert exc_info.value.code == 1
    assert mock_run.call_count == 0
    err = capsys.readouterr().err
    assert "error[SCHEDULE_JOB_RUNNING]" in err


def test_run_once_json_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Issue #10470 AC9."""
    argv = _invoke_run_once(monkeypatch, tmp_path, ["--json"], schedule_jobs=[_ok_job()])
    with patch(_RUN_JOB, side_effect=_shell_run_job_with_reply):
        with pytest.raises(SystemExit) as exc_info:
            main(argv)
    assert exc_info.value.code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert payload["outcome"] == "ok"
    assert payload["status"] == "ACCEPTED"
    assert payload["exit_code"] == 0

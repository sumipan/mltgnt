"""run_job tests using ghdag wait_result (Issue #9705)."""
from __future__ import annotations

import inspect
import json
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.bridges.ghdag_bridge import run_dag, run_job, run_job_with_reply
from mltgnt.skill.outcome import Outcome
from tests.ghdag_bridge_helpers import _WAIT, _make_jobs_dir, _task_result


def _write_done_marker(done_dir: Path, step_uuid: str, exit_code: int) -> None:
    done_dir.mkdir(parents=True, exist_ok=True)
    body = "0" if exit_code == 0 else str(exit_code)
    (done_dir / step_uuid).write_text(body, encoding="utf-8")


def _setup_success(
    jobs_dir: Path,
    *,
    body: str,
    with_reply: bool = False,
) -> str:
    step_uuid = str(uuid.uuid4())
    prefix = "20261213040000-cursor"
    order_name = f"{prefix}-order-{step_uuid}.md"
    result_name = f"{prefix}-result-{step_uuid}.md"
    (jobs_dir / order_name).write_text("order", encoding="utf-8")
    content = body
    if with_reply:
        content = (
            f"{body}\n\n```ghdag\nstatus: ok\n```"
        )
    (jobs_dir / result_name).write_text(content, encoding="utf-8")
    done_dir = jobs_dir / "done"
    done_dir.mkdir(exist_ok=True)
    _write_done_marker(done_dir, step_uuid, 0)
    exec_line = json.dumps(
        {
            "uuid": step_uuid,
            "result_path": str(jobs_dir / result_name),
        }
    )
    return exec_line


def _fake_api_enqueue(exec_line: str):
    class _Api:
        def check_idempotency(self, idempotency_key: str) -> bool:
            return True

        def enqueue(self, *args, **kwargs):
            return [exec_line]

    return _Api()


def test_run_job_success_strips_reply_block(tmp_path: Path) -> None:
    """Issue #9705 AC4."""
    jobs_dir = _make_jobs_dir(tmp_path)
    exec_line = _setup_success(jobs_dir, body="skill body", with_reply=True)
    with patch(
        "ghdag.pipeline.TaskQueue",
        return_value=_fake_api_enqueue(exec_line),
    ):
        outcome = run_job(
            "prompt",
            "cursor",
            "auto",
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            jobs_dir / "done",
        )
    assert outcome == Outcome.ok("skill body")


def test_run_job_failed_exit_includes_tail_and_stderr(tmp_path: Path) -> None:
    """Issue #9705 AC5."""
    jobs_dir = _make_jobs_dir(tmp_path)
    step_uuid = str(uuid.uuid4())
    prefix = "20261213040000-shell"
    result_name = f"{prefix}-result-{step_uuid}.md"
    (jobs_dir / result_name).write_text("output line\n", encoding="utf-8")
    stderr_dir = jobs_dir / "stderr" / step_uuid
    stderr_dir.mkdir(parents=True)
    stderr_file = stderr_dir / "0001.log"
    stderr_file.write_text("stderr text", encoding="utf-8")
    done_dir = jobs_dir / "done"
    done_dir.mkdir(exist_ok=True)
    _write_done_marker(done_dir, step_uuid, 1)
    exec_line = json.dumps({"uuid": step_uuid, "result_path": str(jobs_dir / result_name)})
    with patch(
        "ghdag.pipeline.TaskQueue",
        return_value=_fake_api_enqueue(exec_line),
    ):
        outcome = run_job(
            "true",
            "shell",
            "bash",
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            done_dir,
        )
    assert outcome.outcome == "failed"
    assert outcome.code == "FAILED_EXIT"
    assert "output line" in outcome.detail
    assert str(stderr_file) in outcome.detail


def test_run_job_duplicate_is_skipped(tmp_path: Path) -> None:
    """Issue #9705 AC6."""
    jobs_dir = _make_jobs_dir(tmp_path)

    class _Api:
        def check_idempotency(self, _key: str) -> bool:
            return False

        def enqueue(self, *args, **kwargs):
            raise AssertionError("enqueue must not run")

    with patch("ghdag.pipeline.TaskQueue", return_value=_Api()):
        outcome = run_job(
            "prompt",
            "cursor",
            "auto",
            30.0,
            "idem-dup",
            jobs_dir,
            jobs_dir / "done",
        )
    assert outcome == Outcome.skipped("DUPLICATE")


def test_run_job_timeout_requests_cancel(tmp_path: Path) -> None:
    """Issue #9705 AC7."""
    jobs_dir = _make_jobs_dir(tmp_path)
    step_uuid = str(uuid.uuid4())
    exec_line = json.dumps({"uuid": step_uuid, "result_path": ""})

    class _Api:
        def check_idempotency(self, _key: str) -> bool:
            return True

        def enqueue(self, *args, **kwargs):
            return [exec_line]

    with (
        patch("ghdag.pipeline.TaskQueue", return_value=_Api()),
        patch(
            "ghdag.pipeline.wait_result",
            side_effect=TimeoutError("timed out"),
        ),
    ):
        outcome = run_job(
            "prompt",
            "cursor",
            "auto",
            0.01,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            jobs_dir / "done",
        )
    assert outcome.outcome == "failed"
    assert outcome.code == "TIMEOUT"
    cancel_marker = jobs_dir / "cancel" / step_uuid
    assert cancel_marker.is_file()


def test_run_job_success_with_pipeline_skipped_returns_skipped_outcome(
    tmp_path: Path,
) -> None:
    """Issue #9708 AC1."""
    jobs_dir = _make_jobs_dir(tmp_path)
    exec_line = _setup_success(
        jobs_dir,
        body="no new items\nPIPELINE_STATUS: SKIPPED",
    )
    with patch(
        "ghdag.pipeline.TaskQueue",
        return_value=_fake_api_enqueue(exec_line),
    ):
        outcome = run_job(
            "prompt",
            "cursor",
            "auto",
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            jobs_dir / "done",
        )
    assert outcome == Outcome.skipped("SKIPPED")


def test_run_job_success_strips_pipeline_status_accepted(tmp_path: Path) -> None:
    """Issue #9829 AC1."""
    jobs_dir = _make_jobs_dir(tmp_path)
    exec_line = _setup_success(
        jobs_dir,
        body="hello\nPIPELINE_STATUS: ACCEPTED",
    )
    with patch(
        "ghdag.pipeline.TaskQueue",
        return_value=_fake_api_enqueue(exec_line),
    ):
        outcome = run_job(
            "prompt",
            "cursor",
            "auto",
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            jobs_dir / "done",
        )
    assert outcome == Outcome.ok("hello", status="ACCEPTED")


def test_run_job_success_strips_pipeline_status_rejected_with_reason(
    tmp_path: Path,
) -> None:
    """Issue #9829 AC2."""
    jobs_dir = _make_jobs_dir(tmp_path)
    exec_line = _setup_success(
        jobs_dir,
        body="blocked\nPIPELINE_STATUS: REJECTED no data",
    )
    with patch(
        "ghdag.pipeline.TaskQueue",
        return_value=_fake_api_enqueue(exec_line),
    ):
        outcome = run_job(
            "prompt",
            "cursor",
            "auto",
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            jobs_dir / "done",
        )
    assert outcome == Outcome.ok("blocked\nno data", status="REJECTED")


def test_run_job_success_leaves_non_pipeline_status_lines(tmp_path: Path) -> None:
    """Issue #9829 AC3."""
    jobs_dir = _make_jobs_dir(tmp_path)
    exec_line = _setup_success(
        jobs_dir,
        body="done\nTASK_STATUS: DONE",
    )
    with patch(
        "ghdag.pipeline.TaskQueue",
        return_value=_fake_api_enqueue(exec_line),
    ):
        outcome = run_job(
            "prompt",
            "cursor",
            "auto",
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            jobs_dir / "done",
        )
    assert outcome == Outcome.ok("done\nTASK_STATUS: DONE")


@pytest.fixture
def restore_host_roots(monkeypatch):
    import mltgnt.config as config_module

    monkeypatch.setattr(config_module, "_host_roots", None, raising=False)
    yield
    monkeypatch.setattr(config_module, "_host_roots", None, raising=False)


def _enqueue_recording_api(exec_line: str, captured_steps: list):
    class _Api:
        def check_idempotency(self, idempotency_key: str) -> bool:
            return True

        def enqueue(self, step_list, *args, **kwargs):
            captured_steps.extend(step_list)
            return [exec_line]

    return _Api()


def test_run_job_sets_llm_exec_cwd_to_resolved_notes_with_host_roots(
    tmp_path: Path, restore_host_roots
) -> None:
    """Issue #10102 AC3."""
    from mltgnt.config import HostRoots, set_host_roots

    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir()
    host.mkdir()
    set_host_roots(HostRoots(notes=notes, host=host))

    jobs_dir = _make_jobs_dir(tmp_path)
    exec_line = _setup_success(jobs_dir, body="skill body")
    captured: list = []
    with patch(
        "ghdag.pipeline.TaskQueue",
        return_value=_enqueue_recording_api(exec_line, captured),
    ):
        run_job(
            "prompt",
            "claude",
            "claude-sonnet-4-6",
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            jobs_dir / "done",
        )

    assert len(captured) == 1
    assert captured[0].cwd == str(notes.resolve())


def test_run_job_shell_omits_exec_cwd_even_with_host_roots(
    tmp_path: Path, restore_host_roots
) -> None:
    """Issue #10102 AC3."""
    from mltgnt.config import HostRoots, set_host_roots

    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir()
    host.mkdir()
    set_host_roots(HostRoots(notes=notes, host=host))

    jobs_dir = _make_jobs_dir(tmp_path)
    exec_line = _setup_success(jobs_dir, body="")
    captured: list = []
    with patch(
        "ghdag.pipeline.TaskQueue",
        return_value=_enqueue_recording_api(exec_line, captured),
    ):
        run_job(
            "true",
            "shell",
            "bash",
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            jobs_dir / "done",
        )

    assert len(captured) == 1
    assert captured[0].cwd is None


def test_run_job_without_host_roots_omits_exec_cwd_and_uses_text_only(
    tmp_path: Path, restore_host_roots
) -> None:
    """Issue #10102 AC5."""
    jobs_dir = _make_jobs_dir(tmp_path)
    done_dir = jobs_dir / "done"
    done_dir.mkdir()
    with patch(_WAIT, return_value=_task_result("skill body")):
        run_job(
            "prompt",
            "claude",
            "claude-sonnet-4-6",
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            done_dir,
        )

    lines = [
        ln for ln in (jobs_dir / "exec.jsonl").read_text().splitlines() if ln.strip()
    ]
    record = json.loads(lines[0])
    assert "cwd" not in record
    assert "--dangerously-skip-permissions" not in record["command"]
    assert "--permission-mode default" in record["command"]
    annotations = record.get("annotations") or {}
    assert annotations.get("safe_default_preset") == "text_only"


@pytest.mark.parametrize(
    "callable_",
    [run_job, run_job_with_reply, run_dag],
)
def test_job_entrypoints_do_not_accept_cwd_or_root_arguments(callable_):
    """Issue #10102 AC6."""
    names = set(inspect.signature(callable_).parameters)
    assert "cwd" not in names
    rootish = {name for name in names if "root" in name.casefold()}
    assert rootish == set()

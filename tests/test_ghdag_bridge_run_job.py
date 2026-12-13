"""run_job tests using ghdag wait_result (Issue #9705)."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.bridges.ghdag_bridge import run_job
from mltgnt.skill.outcome import Outcome
from tests.ghdag_bridge_helpers import _make_jobs_dir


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

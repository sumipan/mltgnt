"""run_job tests using ghdag wait_result (Issue #9705)."""
from __future__ import annotations

import inspect
import json
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.bridges.ghdag_bridge import (
    EnqueuedTask,
    resume_context,
    run_dag,
    run_job,
    run_job_with_reply,
    task_listener,
)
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


def test_run_job_success_uses_final_body(tmp_path: Path) -> None:
    """Issue #10279."""
    jobs_dir = _make_jobs_dir(tmp_path)
    done_dir = jobs_dir / "done"
    done_dir.mkdir(exist_ok=True)
    with patch(
        _WAIT,
        return_value=_task_result(
            "progress\n\nanswer",
            final_body="answer",
        ),
    ):
        outcome = run_job(
            "prompt",
            "cursor",
            "auto",
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            done_dir,
        )
    assert outcome == Outcome.ok("answer")


def test_run_job_success_keeps_body_when_final_body_matches(tmp_path: Path) -> None:
    """Issue #10279."""
    jobs_dir = _make_jobs_dir(tmp_path)
    done_dir = jobs_dir / "done"
    done_dir.mkdir(exist_ok=True)
    with patch(_WAIT, return_value=_task_result("answer")):
        outcome = run_job(
            "prompt",
            "cursor",
            "auto",
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            done_dir,
        )
    assert outcome == Outcome.ok("answer")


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


def _set_tmp_host_roots(tmp_path: Path) -> Path:
    from mltgnt.config import HostRoots, set_host_roots

    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir()
    host.mkdir()
    set_host_roots(HostRoots(notes=notes, host=host))
    return notes


def _run_job_and_read_exec_record(
    tmp_path: Path, prompt: str, engine: str, model: str
) -> dict:
    jobs_dir = _make_jobs_dir(tmp_path)
    done_dir = jobs_dir / "done"
    done_dir.mkdir(exist_ok=True)
    with patch(_WAIT, return_value=_task_result("skill body")):
        run_job(
            prompt,
            engine,
            model,
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            done_dir,
        )
    lines = [
        ln for ln in (jobs_dir / "exec.jsonl").read_text().splitlines() if ln.strip()
    ]
    assert len(lines) == 1
    return json.loads(lines[0])


def test_run_job_sets_llm_exec_cwd_to_resolved_notes_with_host_roots(
    tmp_path: Path, restore_host_roots
) -> None:
    """Issue #10102 AC3."""
    notes = _set_tmp_host_roots(tmp_path)
    record = _run_job_and_read_exec_record(
        tmp_path, "prompt", "claude", "claude-sonnet-4-6"
    )
    assert record.get("cwd") == str(notes.resolve())


def test_run_job_shell_omits_exec_cwd_even_with_host_roots(
    tmp_path: Path, restore_host_roots
) -> None:
    """Issue #10102 AC3."""
    _set_tmp_host_roots(tmp_path)
    record = _run_job_and_read_exec_record(tmp_path, "true", "shell", "bash")
    assert "cwd" not in record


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


def test_run_job_notifies_task_listener_with_uuid(tmp_path: Path) -> None:
    """Issue #10250 AC2."""
    jobs_dir = _make_jobs_dir(tmp_path)
    exec_line = _setup_success(jobs_dir, body="skill body")
    seen: list[EnqueuedTask] = []

    def capture(task: EnqueuedTask) -> None:
        seen.append(task)

    with (
        patch(
            "ghdag.pipeline.TaskQueue",
            return_value=_fake_api_enqueue(exec_line),
        ),
        task_listener(capture),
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
    assert len(seen) == 1
    assert seen[0].uuid in exec_line
    assert seen[0].jobs_dir == jobs_dir
    assert seen[0].exec_done_dir == jobs_dir / "done"


def test_run_job_without_listener_does_not_notify(tmp_path: Path) -> None:
    """Issue #10250 AC3."""
    jobs_dir = _make_jobs_dir(tmp_path)
    exec_line = _setup_success(jobs_dir, body="skill body")
    calls: list[EnqueuedTask] = []

    def capture(task: EnqueuedTask) -> None:
        calls.append(task)

    with task_listener(capture):
        pass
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
    assert calls == []


def test_resume_context_passes_resume_and_reads_result(tmp_path: Path) -> None:
    """Issue #10309 AC14."""
    jobs_dir = _make_jobs_dir(tmp_path)
    done_dir = jobs_dir / "done"
    done_dir.mkdir(exist_ok=True)
    captured: list[object] = []

    class _Api:
        def check_idempotency(self, _key: str) -> bool:
            return True

        def enqueue(self, steps, **_kwargs):  # noqa: ANN001
            captured.extend(steps)
            step_uuid = str(uuid.uuid4())
            return [json.dumps({"uuid": step_uuid, "result_path": "x"})]

    wait_result = _task_result(
        "",
        outcome="failed",
        done="RESUME_UNAVAILABLE:missing_session",
        resumed=False,
    )
    with (
        patch("ghdag.pipeline.TaskQueue", return_value=_Api()),
        patch(_WAIT, return_value=wait_result),
    ):
        with resume_context("task-a") as run:
            run_job_with_reply(
                "prompt",
                "cursor",
                "auto",
                30.0,
                f"idem-{uuid.uuid4()}",
                jobs_dir,
                done_dir,
            )
            assert len(captured) == 1
            step = captured[0]
            assert step.resume_from_task == "task-a"
            assert step.resume_required is True
            assert run.resume_error == "RESUME_UNAVAILABLE"
            assert run.task_uuid is not None


def test_env_passthrough_written_to_exec_record(tmp_path: Path) -> None:
    """Issue #10359 AC4."""
    jobs_dir = _make_jobs_dir(tmp_path)
    done_dir = jobs_dir / "done"
    done_dir.mkdir(exist_ok=True)
    with patch(
        _WAIT,
        side_effect=TimeoutError("timed out"),
    ):
        outcome, _reply = run_job_with_reply(
            "echo ok",
            "shell",
            "bash",
            0.5,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            done_dir,
            env_passthrough=("EXAMPLE_TOKEN",),
        )
    assert outcome.outcome == "failed"
    assert outcome.code == "TIMEOUT"
    lines = [
        ln for ln in (jobs_dir / "exec.jsonl").read_text().splitlines() if ln.strip()
    ]
    assert len(lines) == 1
    record = json.loads(lines[0])
    annotations = record.get("annotations") or {}
    assert annotations.get("env_passthrough") == ["EXAMPLE_TOKEN"]


def test_no_env_passthrough_by_default(tmp_path: Path) -> None:
    """Issue #10359 AC5."""
    jobs_dir = _make_jobs_dir(tmp_path)
    done_dir = jobs_dir / "done"
    done_dir.mkdir(exist_ok=True)
    with patch(_WAIT, return_value=_task_result("skill body")):
        run_job_with_reply(
            "echo ok",
            "shell",
            "bash",
            30.0,
            f"idem-{uuid.uuid4()}",
            jobs_dir,
            done_dir,
        )
    lines = [
        ln for ln in (jobs_dir / "exec.jsonl").read_text().splitlines() if ln.strip()
    ]
    record = json.loads(lines[0])
    annotations = record.get("annotations") or {}
    assert "env_passthrough" not in annotations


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

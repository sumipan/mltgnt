"""Tests for mltgnt.bridges.runner_hooks."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from ghdag.dag import AuditHooks, Task
from ghdag.metrics import TaskMetrics

from mltgnt.bridges.ghdag_bridge import read_pipeline_status, read_rejected
from mltgnt.bridges.runner_hooks import RunnerHooks, TaskNotice


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _task(uuid: str, *, command: str = "echo hi") -> Task:
    return Task(uuid=uuid, command=command)


def _metrics(uuid: str, *, status: str = "failure", stderr_path: str | None = None) -> TaskMetrics:
    return TaskMetrics(
        uuid=uuid,
        engine="shell",
        model=None,
        wall_time_sec=1.0,
        token_count=None,
        status=status,
        started_at=0.0,
        finished_at=1.0,
        stderr_path=stderr_path,
    )


def test_check_methods_use_mltgnt_readers(tmp_path: Path) -> None:
    """AC1: subclass of AuditHooks; check_* return the ghdag_bridge reader values."""
    hooks = RunnerHooks(tmp_path / "audit.jsonl")
    assert isinstance(hooks, AuditHooks)

    rejected = tmp_path / "rejected.md"
    rejected.write_text("REJECTED: reason\n\nbody\n", encoding="utf-8")
    assert hooks.check_rejected(str(rejected)) is True
    assert hooks.check_rejected(str(rejected)) == read_rejected(str(rejected))

    status = tmp_path / "status.md"
    status.write_text("body\n\nPIPELINE_STATUS: FOO\n", encoding="utf-8")
    assert hooks.check_pipeline_status(str(status)) == "FOO"
    assert hooks.check_pipeline_status(str(status)) == read_pipeline_status(str(status))


def test_failure_and_empty_result_notify_once_each(tmp_path: Path) -> None:
    """AC2: failure and empty_result each produce one TaskNotice."""
    received: list[TaskNotice] = []
    hooks = RunnerHooks(tmp_path / "audit.jsonl", notify=received.append)

    hooks.on_task_failure(
        "u1", _task("u1", command="cmd-1"), 2, "boom", _metrics("u1", stderr_path="stderr/u1/0.log")
    )
    hooks.on_task_empty_result(
        "u2", _task("u2", command="cmd-2"), "", _metrics("u2", status="empty", stderr_path="stderr/u2/0.log")
    )

    assert received == [
        TaskNotice(uuid="u1", kind="failure", returncode=2, command="cmd-1", stderr_path="stderr/u1/0.log"),
        TaskNotice(uuid="u2", kind="empty_result", returncode=None, command="cmd-2", stderr_path="stderr/u2/0.log"),
    ]


def test_other_events_do_not_notify(tmp_path: Path) -> None:
    """AC3: success / rejected / dep_failed / cancelled do not call notify."""
    received: list[TaskNotice] = []
    hooks = RunnerHooks(tmp_path / "audit.jsonl", notify=received.append)

    hooks.on_task_success("s", _task("s"), _metrics("s", status="success"))
    hooks.on_task_rejected("r", _task("r"), 0, True, _metrics("r", status="rejected"))
    hooks.on_task_dep_failed("d", _task("d"), "s")
    hooks.on_task_cancelled("c", _task("c"))

    assert received == []


def test_notify_error_is_swallowed_and_audit_written(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """AC4: a RuntimeError from notify is logged and the audit line remains."""
    audit_path = tmp_path / "audit.jsonl"

    def boom(_notice: TaskNotice) -> None:
        raise RuntimeError("delivery down")

    hooks = RunnerHooks(audit_path, notify=boom)
    hooks.on_task_failure("u1", _task("u1"), 1, "err", _metrics("u1"))

    failed = [rec for rec in _read_jsonl(audit_path) if rec["event_type"] == "task_failed"]
    assert len(failed) == 1
    assert any("notify raised" in rec.message for rec in caplog.records)


def test_no_notify_is_noop(tmp_path: Path) -> None:
    """AC5: without notify, hooks return and still write audit lines."""
    audit_path = tmp_path / "audit.jsonl"
    hooks = RunnerHooks(audit_path=audit_path)

    hooks.on_task_failure("u1", _task("u1"), 1, "err", _metrics("u1"))
    hooks.on_task_empty_result("u2", _task("u2"), "", _metrics("u2", status="empty"))

    event_types = [rec["event_type"] for rec in _read_jsonl(audit_path)]
    assert "task_failed" in event_types
    assert "task_empty_result" in event_types

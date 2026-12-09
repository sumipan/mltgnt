"""Runner hooks for ghdag runner processes."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from ghdag.dag import AuditHooks
from ghdag.metrics import TaskMetrics

from mltgnt.bridges.runner_hooks import RunnerHooks, TaskNotice


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _task(*, command: str = "echo hi") -> MagicMock:
    task = MagicMock()
    task.command = command
    return task


def _metrics(*, stderr_path: str | None = "jobs/stderr.md") -> TaskMetrics:
    return TaskMetrics(
        uuid="metrics-uuid",
        engine="shell",
        model=None,
        wall_time_sec=1.0,
        token_count=None,
        status="failure",
        started_at=0.0,
        finished_at=1.0,
        stderr_path=stderr_path,
    )


def test_task_failure_writes_audit_before_notify(tmp_path: Path) -> None:
    """Issue #9334."""
    audit_path = tmp_path / "audit.jsonl"
    snapshots: list[str] = []

    def notify(_notice: TaskNotice) -> None:
        snapshots.append(audit_path.read_text(encoding="utf-8"))

    hooks = RunnerHooks(audit_path, notify=notify)
    hooks.on_task_failure("job-uuid", _task(), 42, "boom", _metrics())

    assert len(snapshots) == 1
    records = _read_jsonl(audit_path)
    assert records[0]["event_type"] == "task_failed"
    assert records[0]["uuid"] == "job-uuid"
    assert "task_failed" in snapshots[0]


def test_empty_result_notice_has_no_returncode(tmp_path: Path) -> None:
    """Issue #9334."""
    audit_path = tmp_path / "audit.jsonl"
    received: list[TaskNotice] = []

    hooks = RunnerHooks(audit_path, notify=received.append)
    hooks.on_task_empty_result("empty-uuid", _task(command="run-thing"), "", _metrics(stderr_path=None))

    assert len(received) == 1
    notice = received[0]
    assert notice.job_id == "empty-uuid"
    assert notice.kind == "empty_result"
    assert notice.returncode is None
    assert notice.command == "run-thing"
    assert notice.stderr_location is None


def test_notify_exception_does_not_abort_hook(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Issue #9334."""
    audit_path = tmp_path / "audit.jsonl"

    def boom(_notice: TaskNotice) -> None:
        raise RuntimeError("slack down")

    hooks = RunnerHooks(audit_path, notify=boom)
    hooks.on_task_failure("uuid", _task(), 1, "err", _metrics())

    assert _read_jsonl(audit_path)
    assert any("notify raised" in rec.message for rec in caplog.records)


def test_runner_hooks_is_audit_hooks_subclass() -> None:
    """Issue #9334."""
    hooks = RunnerHooks(None, notify=None)
    assert isinstance(hooks, AuditHooks)


def test_check_rejected_delegates_to_mltgnt_reader(tmp_path: Path) -> None:
    """Issue #9334."""
    result = tmp_path / "result.md"
    result.write_text("REJECTED: needs rework\n\nbody\n", encoding="utf-8")
    hooks = RunnerHooks(None)
    assert hooks.check_rejected(str(result)) is True


def test_dag_hooks_methods_are_callable() -> None:
    """Issue #9334."""
    from ghdag.dag import DagHooks

    names: set[str] = set()
    for klass in DagHooks.__mro__:
        if klass is object or klass.__module__ == "typing":
            continue
        for name, value in vars(klass).items():
            if not name.startswith("_") and callable(value):
                names.add(name)

    hooks = RunnerHooks(None)
    missing = [name for name in sorted(names) if not callable(getattr(hooks, name, None))]
    assert missing == []

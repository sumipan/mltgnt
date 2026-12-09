"""mltgnt.bridges.runner_hooks — AuditHooks with optional task-failure notifications."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ghdag.dag import AuditHooks, Task
from ghdag.metrics import TaskMetrics

from mltgnt.bridges.ghdag_bridge import read_pipeline_status, read_rejected

__all__ = ["RunnerHooks", "TaskNotice"]

_logger = logging.getLogger(__name__)

NotifyCallback = Callable[["TaskNotice"], None]


@dataclass(frozen=True)
class TaskNotice:
    job_id: str
    kind: Literal["failure", "empty_result"]
    returncode: int | None
    command: str
    stderr_location: str | None


class RunnerHooks(AuditHooks):
    """ghdag runner hooks: audit lines via ``AuditHooks``, then optional ``notify``."""

    def __init__(
        self,
        audit_path: Path | None,
        *,
        tz_name: str | None = "UTC",
        notify: NotifyCallback | None = None,
    ) -> None:
        super().__init__(audit_path, tz_name=tz_name)
        self._notify = notify

    def check_rejected(self, result_path: str) -> bool:
        return read_rejected(result_path)

    def check_pipeline_status(self, result_path: str) -> str | None:
        return read_pipeline_status(result_path)

    def on_task_failure(
        self,
        uuid: str,
        task: Task,
        returncode: int,
        stderr_text: str,
        metrics: TaskMetrics,
    ) -> None:
        super().on_task_failure(uuid, task, returncode, stderr_text, metrics)
        self._deliver_notice(
            TaskNotice(
                job_id=uuid,
                kind="failure",
                returncode=returncode,
                command=task.command,
                stderr_location=metrics.stderr_path,
            ),
        )

    def on_task_empty_result(
        self,
        uuid: str,
        task: Task,
        stderr_text: str,
        metrics: TaskMetrics,
    ) -> None:
        super().on_task_empty_result(uuid, task, stderr_text, metrics)
        self._deliver_notice(
            TaskNotice(
                job_id=uuid,
                kind="empty_result",
                returncode=None,
                command=task.command,
                stderr_location=metrics.stderr_path,
            ),
        )

    def _deliver_notice(self, notice: TaskNotice) -> None:
        if self._notify is None:
            return
        try:
            self._notify(notice)
        except Exception as exc:
            _logger.warning("notify raised: %s", exc)

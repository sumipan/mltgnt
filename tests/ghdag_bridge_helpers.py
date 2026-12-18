"""Shared helpers for ghdag_bridge tests."""
from __future__ import annotations

from pathlib import Path

from ghdag.pipeline import TaskResult

_WAIT = "ghdag.pipeline.wait_result"

FINAL_RESPONSE_ORDER_SUFFIX = (
    "\n\n## Final response\n\n"
    "Write the complete user-facing response in your final assistant message. "
    "Earlier assistant messages are not delivered to the user. "
    "After using tools, do not end with only a verification note."
)


def _make_jobs_dir(tmp_path: Path) -> Path:
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "exec.jsonl").write_text("", encoding="utf-8")
    return jobs


def _make_jobs_dir_dag(tmp_path: Path) -> tuple[Path, Path]:
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "exec.jsonl").write_text("", encoding="utf-8")
    done = jobs / "done"
    done.mkdir()
    return jobs, done


def _task_result(
    body: str = "",
    *,
    outcome: str = "success",
    done: str = "",
    output_tail: str = "",
    stderr_path: str | None = None,
    final_body: str | None = None,
    resumed: bool = False,
) -> TaskResult:
    """Build the ``TaskResult`` that a patched ``wait_result`` returns."""
    return TaskResult(
        outcome=outcome,
        done=done,
        body=body,
        final_body=body if final_body is None else final_body,
        reply=None,
        output_tail=output_tail,
        stderr_path=stderr_path,
        resumed=resumed,
    )

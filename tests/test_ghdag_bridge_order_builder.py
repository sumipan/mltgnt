"""tests/test_ghdag_bridge_order_builder.py — injection tests for the order_builder argument.

Acceptance criteria:
  - Passing order_builder to run_dag / run_job injects it into TaskQueue
  - When order_builder is omitted, orders are written verbatim (no template pass)
"""
from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

from mltgnt.bridges.ghdag_bridge import DagStep, run_dag, run_job
from tests.ghdag_bridge_helpers import _WAIT, _task_result


def _make_jobs_dir(tmp: Path) -> Path:
    d = tmp / "jobs"
    d.mkdir()
    (d / "done").mkdir()
    return d


def _make_jobs_dir_dag(tmp: Path) -> tuple[Path, Path]:
    jobs = tmp / "jobs"
    jobs.mkdir()
    done = jobs / "done"
    done.mkdir()
    return jobs, done


def _latest_order_body(jobs_dir: Path) -> str:
    orders = sorted(jobs_dir.glob("*-order-*.md"), key=lambda p: p.stat().st_mtime)
    assert orders, "expected a written order file"
    return orders[-1].read_text(encoding="utf-8")


class TestRunJobOrderBuilder:
    def test_custom_order_builder_is_passed_to_pipeline_api(self, tmp_path):
        """Passing order_builder injects it into TaskQueue."""
        from ghdag.pipeline import TaskQueue

        jobs_dir = _make_jobs_dir(tmp_path)
        custom_builder = MagicMock(name="custom_builder")
        custom_builder.build_order.return_value = "## Order\ntest prompt"
        captured: list = []
        original_init = TaskQueue.__init__

        def capture_init(self_api, *args, **kwargs):
            captured.append(kwargs.get("order_builder"))
            original_init(self_api, *args, **kwargs)

        with (
            patch.object(TaskQueue, "__init__", capture_init),
            patch(_WAIT, return_value=_task_result("result")),
        ):
            run_job(
                prompt="prompt",
                engine="cursor",
                model="auto",
                timeout=5.0,
                idempotency_key=f"test:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=jobs_dir / "done",
                order_builder=custom_builder,
            )

        assert len(captured) == 1
        assert captured[0] is custom_builder

    def test_order_is_written_verbatim_by_default(self, tmp_path):
        """Issue #9901 AC1: dollar names in the order are not substituted by default."""
        jobs_dir = _make_jobs_dir(tmp_path)
        order = "cost $$5 $ts and $order_uuid and ${HOME}"
        with patch(_WAIT, return_value=_task_result("")):
            run_job(
                prompt=order,
                engine="cursor",
                model="auto",
                timeout=5.0,
                idempotency_key=f"test:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=jobs_dir / "done",
            )

        assert _latest_order_body(jobs_dir) == order


class TestRunDagOrderBuilder:
    def test_custom_order_builder_is_passed_to_pipeline_api(self, tmp_path):
        """Passing order_builder injects it into TaskQueue."""
        from ghdag.pipeline import TaskQueue

        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        custom_builder = MagicMock(name="custom_builder")
        custom_builder.build_order.return_value = "## Order\ntest prompt"
        captured: list = []
        original_init = TaskQueue.__init__

        def capture_init(self_api, *args, **kwargs):
            captured.append(kwargs.get("order_builder"))
            original_init(self_api, *args, **kwargs)

        with (
            patch.object(TaskQueue, "__init__", capture_init),
            patch(_WAIT, return_value=_task_result("result")),
        ):
            run_dag(
                steps=[DagStep(id="s1", prompt="P1", engine="cursor")],
                timeout=5.0,
                idempotency_key=f"dag:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
                order_builder=custom_builder,
            )

        assert len(captured) == 1
        assert captured[0] is custom_builder

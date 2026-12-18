"""tests/test_ghdag_bridge_order_builder.py — injection tests for the order_builder argument.

Acceptance criteria:
  - Passing order_builder to run_dag / run_job injects it into TaskQueue
  - When order_builder is omitted, orders are written verbatim (no template pass)
"""
from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import patch

from mltgnt.bridges.ghdag_bridge import DagStep, run_dag, run_job
from tests.ghdag_bridge_helpers import FINAL_RESPONSE_ORDER_SUFFIX, _WAIT, _task_result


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


class _MarkerOrderBuilder:
    def __init__(self, marker: str) -> None:
        self._marker = marker

    def build_order(self, template: str, context: object = None, **kwargs: object) -> str:
        return f"{self._marker}\n{template}"


_MARKER = "ORDER_BUILDER_MARKER"


class TestRunJobOrderBuilder:
    def test_custom_order_builder_is_passed_to_pipeline_api(self, tmp_path):
        """Passing order_builder writes templated order content via the builder."""
        jobs_dir = _make_jobs_dir(tmp_path)
        custom_builder = _MarkerOrderBuilder(_MARKER)
        with patch(_WAIT, return_value=_task_result("result")):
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

        body = _latest_order_body(jobs_dir)
        assert _MARKER in body
        assert "prompt" in body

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

        body = _latest_order_body(jobs_dir)
        assert body.startswith(order)
        assert "$$5" in body
        assert "${HOME}" in body

    def test_llm_order_ends_with_final_response_rule(self, tmp_path):
        """Issue #10279."""
        jobs_dir = _make_jobs_dir(tmp_path)
        prompt = "Do the task"
        with patch(_WAIT, return_value=_task_result("")):
            run_job(
                prompt=prompt,
                engine="cursor",
                model="auto",
                timeout=5.0,
                idempotency_key=f"test:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=jobs_dir / "done",
            )

        body = _latest_order_body(jobs_dir)
        assert body.startswith(prompt)
        assert body.count("## Final response") == 1
        assert body.endswith(
            "After using tools, do not end with only a verification note."
        )
        assert (
            "Write the complete user-facing response in your final assistant message."
            in body
        )
        assert (
            "Earlier assistant messages are not delivered to the user." in body
        )

    def test_shell_order_is_unchanged(self, tmp_path):
        """Issue #10279."""
        jobs_dir = _make_jobs_dir(tmp_path)
        prompt = "printf ok"
        with patch(_WAIT, return_value=_task_result("")):
            run_job(
                prompt=prompt,
                engine="shell",
                model="bash",
                timeout=5.0,
                idempotency_key=f"test:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=jobs_dir / "done",
            )

        assert _latest_order_body(jobs_dir) == prompt
        assert "## Final response" not in _latest_order_body(jobs_dir)


def test_dag_dependent_order_appends_final_response_after_upstream(tmp_path):
    """Issue #10279."""
    jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
    steps = [
        DagStep(id="a", prompt="P_a", engine="cursor"),
        DagStep(id="b", prompt="use $a_result", engine="cursor", depends=["a"]),
    ]
    results_iter = iter(
        [
            _task_result("A-OUT\nPIPELINE_STATUS: ACCEPTED\n"),
            _task_result("summary"),
        ]
    )
    with patch(_WAIT, side_effect=lambda *a, **k: next(results_iter)):
        run_dag(
            steps=steps,
            timeout=5.0,
            idempotency_key=f"dag:upstream:{uuid.uuid4()}",
            jobs_dir=jobs_dir,
            exec_done_dir=done_dir,
        )

    bodies = sorted(
        jobs_dir.glob("*-order-*.md"),
        key=lambda path: path.stat().st_mtime,
    )
    assert len(bodies) == 2
    dependent_body = bodies[1].read_text(encoding="utf-8")
    assert dependent_body == (
        "use $a_result\n\n## Upstream output (a)\n\nA-OUT\nPIPELINE_STATUS: ACCEPTED"
        + FINAL_RESPONSE_ORDER_SUFFIX
    )


class TestRunDagOrderBuilder:
    def test_custom_order_builder_is_passed_to_pipeline_api(self, tmp_path):
        """Passing order_builder writes templated order content via the builder."""
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        custom_builder = _MarkerOrderBuilder(_MARKER)
        with patch(_WAIT, return_value=_task_result("result")):
            run_dag(
                steps=[DagStep(id="s1", prompt="P1", engine="cursor")],
                timeout=5.0,
                idempotency_key=f"dag:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
                order_builder=custom_builder,
            )

        body = _latest_order_body(jobs_dir)
        assert _MARKER in body
        assert "P1" in body

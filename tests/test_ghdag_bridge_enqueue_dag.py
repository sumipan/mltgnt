"""run_dag tests for ghdag_bridge."""
from __future__ import annotations

import json
import uuid
from unittest.mock import patch

import pytest
from ghdag.llm import Permission
from ghdag.pipeline import TaskQueue

from mltgnt.bridges.ghdag_bridge import DagStep, run_dag
from mltgnt.skill.outcome import Outcome
from tests.ghdag_bridge_helpers import (
    FINAL_RESPONSE_ORDER_SUFFIX,
    _WAIT,
    _make_jobs_dir_dag,
    _task_result,
)


def _two_steps() -> list[DagStep]:
    return [
        DagStep(id="step_a", prompt="P_a", engine="cursor"),
        DagStep(id="step_b", prompt="P_b", engine="cursor", depends=["step_a"]),
    ]


def _order_bodies(jobs_dir) -> list[str]:
    return [
        p.read_text(encoding="utf-8")
        for p in sorted(jobs_dir.glob("*-order-*.md"), key=lambda path: path.stat().st_mtime)
    ]


def _capture_enqueue(submitted_ids: list[str], contexts: list[dict] | None = None):
    original = TaskQueue.enqueue

    def capture(self_api, step_list, base_context=None, **kwargs):
        for s in step_list:
            submitted_ids.append(s.template)
        if contexts is not None:
            contexts.append(dict(base_context or {}))
        return original(self_api, step_list, base_context=base_context, **kwargs)

    return capture


@pytest.fixture
def restore_host_roots(monkeypatch):
    import mltgnt.config as config_module

    monkeypatch.setattr(config_module, "_host_roots", None, raising=False)
    yield
    monkeypatch.setattr(config_module, "_host_roots", None, raising=False)


def test_run_dag_sets_each_step_exec_cwd_to_notes_with_host_roots(
    tmp_path, restore_host_roots
):
    """Issue #10102 AC4."""
    from mltgnt.config import HostRoots, set_host_roots

    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir()
    host.mkdir()
    set_host_roots(HostRoots(notes=notes, host=host))

    jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
    with patch(_WAIT, return_value=_task_result("")):
        run_dag(
            steps=_two_steps(),
            timeout=5.0,
            idempotency_key=f"dag:cwd:{uuid.uuid4()}",
            jobs_dir=jobs_dir,
            exec_done_dir=done_dir,
        )

    records = [
        json.loads(ln)
        for ln in (jobs_dir / "exec.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    assert len(records) == 2
    expected = str(notes.resolve())
    for record in records:
        assert record.get("cwd") == expected


def test_run_dag_without_permission_uses_text_only(tmp_path):
    """Issue #9187 AC1: omitted permission applies claude text_only preset on DAG steps."""
    jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
    steps = [
        DagStep(id="s1", prompt="P1", engine="claude", model="claude-sonnet-4-6"),
    ]

    with patch(_WAIT, return_value=_task_result("")):
        run_dag(
            steps=steps,
            timeout=5.0,
            idempotency_key=f"dag:tts:{uuid.uuid4()}",
            jobs_dir=jobs_dir,
            exec_done_dir=done_dir,
        )

    lines = [
        ln for ln in (jobs_dir / "exec.jsonl").read_text().splitlines() if ln.strip()
    ]
    record = json.loads(lines[0])
    command = record["command"]
    assert "--dangerously-skip-permissions" not in command
    assert "--permission-mode default" in command
    annotations = record.get("annotations") or {}
    assert annotations.get("safe_default_preset") == "text_only"


class TestRunDagPermissionPassThrough:
    """ghdag Permission values pass through run_dag to each StepConfig."""

    def test_run_dag_passes_permission_value_to_the_command(self, tmp_path):
        """Ref #7429: DAG-level permission embeds allowed_tools in every step command."""
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        perm = Permission(allowed_tools=("Read", "Bash(ls:*)"))
        steps = [
            DagStep(id="s1", prompt="P1", engine="claude", model="claude-sonnet-4-6"),
            DagStep(
                id="s2",
                prompt="P2",
                engine="claude",
                model="claude-sonnet-4-6",
                depends=["s1"],
            ),
        ]

        with patch(_WAIT, return_value=_task_result("")):
            run_dag(
                steps=steps,
                timeout=5.0,
                idempotency_key=f"perm:dag:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
                permission=perm,
            )

        lines = [
            ln for ln in (jobs_dir / "exec.jsonl").read_text().splitlines() if ln.strip()
        ]
        assert len(lines) == 2
        for line in lines:
            command = json.loads(line)["command"]
            assert "Read" in command
            assert "Bash(ls:*)" in command


class TestRunDag:
    def test_empty_steps_raises_value_error(self, tmp_path):
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)

        with pytest.raises(ValueError, match="empty"):
            run_dag(
                steps=[],
                timeout=5.0,
                idempotency_key="dag:ac3:k",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
            )

    def test_idempotency_prevents_duplicate_submission(self, tmp_path):
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        key = f"dag:ac4:{uuid.uuid4()}"
        steps = [
            DagStep(id="s1", prompt="P1", engine="cursor"),
            DagStep(id="s2", prompt="P2", engine="cursor", depends=["s1"]),
        ]

        with patch(_WAIT, return_value=_task_result("out")):
            first = run_dag(
                steps=steps,
                timeout=5.0,
                idempotency_key=key,
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
            )
            second = run_dag(
                steps=steps,
                timeout=5.0,
                idempotency_key=key,
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
            )

        assert first == [Outcome.ok("out"), Outcome.ok("out")]
        lines = [
            ln for ln in (jobs_dir / "exec.jsonl").read_text().splitlines() if ln.strip()
        ]
        assert len(lines) == 2
        assert second == [Outcome.skipped("DUPLICATE")] * 2

    def test_step_idempotency_keys(self, tmp_path):
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        key = f"dag:keys:{uuid.uuid4()}"
        with patch(_WAIT, return_value=_task_result("out")):
            run_dag(
                steps=_two_steps(),
                timeout=5.0,
                idempotency_key=key,
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
            )
        records = [
            json.loads(ln)
            for ln in (jobs_dir / "exec.jsonl").read_text().splitlines()
            if ln.strip()
        ]
        assert [r["idempotency_key"] for r in records] == [key, f"{key}:step_b"]

    def test_results_follow_input_order(self, tmp_path):
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        steps = [
            DagStep(id="step_b", prompt="P_b", engine="cursor", depends=["step_a"]),
            DagStep(id="step_a", prompt="P_a", engine="cursor"),
        ]
        bodies = iter([_task_result("from a"), _task_result("from b")])
        with patch(_WAIT, side_effect=lambda *a, **k: next(bodies)):
            results = run_dag(
                steps=steps,
                timeout=5.0,
                idempotency_key=f"dag:order:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
            )
        assert results == [Outcome.ok("from b"), Outcome.ok("from a")]

    def test_failed_step_blocks_dependent_submission(self, tmp_path):
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        submitted_ids: list[str] = []

        with (
            patch.object(TaskQueue, "enqueue", _capture_enqueue(submitted_ids)),
            patch(
                _WAIT,
                return_value=_task_result(
                    "", outcome="failed_exit", done="1", output_tail="boom"
                ),
            ),
        ):
            results = run_dag(
                steps=_two_steps(),
                timeout=5.0,
                idempotency_key=f"dag:ac11:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
            )

        assert "P_a" in submitted_ids
        assert "P_b" not in submitted_ids
        assert results[0].outcome == "failed"
        assert results[0].code == "FAILED_EXIT"
        assert results[1] == Outcome.failed("DEPENDENCY_FAILED")


def test_upstream_output_is_appended_to_dependent_order(tmp_path):
    """Issue #9901 AC2: upstream body and status appear in the dependent order file."""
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
        results = run_dag(
            steps=steps,
            timeout=5.0,
            idempotency_key=f"dag:upstream:{uuid.uuid4()}",
            jobs_dir=jobs_dir,
            exec_done_dir=done_dir,
        )

    assert results == [
        Outcome.ok("A-OUT", status="ACCEPTED"),
        Outcome.ok("summary"),
    ]
    assert len(_order_bodies(jobs_dir)) == 2
    assert _order_bodies(jobs_dir)[1] == (
        "use $a_result\n\n## Upstream output (a)\n\nA-OUT\nPIPELINE_STATUS: ACCEPTED"
        + FINAL_RESPONSE_ORDER_SUFFIX
    )


class TestRunDagPipelineStatus:
    """Status words are split from step output and handed to dependents."""

    def test_invalid_state_blocks_downstream(self, tmp_path):
        """AC10: INVALID_STATE on step 1 means step 2 is never run."""
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        submitted_ids: list[str] = []

        with (
            patch.object(TaskQueue, "enqueue", _capture_enqueue(submitted_ids)),
            patch(
                _WAIT,
                return_value=_task_result("blocked\nPIPELINE_STATUS: INVALID_STATE\n"),
            ),
        ):
            results = run_dag(
                steps=_two_steps(),
                timeout=5.0,
                idempotency_key=f"dag:invalid:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
            )

        assert submitted_ids == ["P_a"]
        assert results == [
            Outcome.failed("INVALID_STATE", "blocked"),
            Outcome.failed("DEPENDENCY_FAILED"),
        ]

    def test_skipped_step_is_skipped_outcome_and_blocks_downstream(self, tmp_path):
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        submitted_ids: list[str] = []

        with (
            patch.object(TaskQueue, "enqueue", _capture_enqueue(submitted_ids)),
            patch(
                _WAIT,
                return_value=_task_result("nothing to do\nPIPELINE_STATUS: SKIPPED\n"),
            ),
        ):
            results = run_dag(
                steps=_two_steps(),
                timeout=5.0,
                idempotency_key=f"dag:skipped:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
            )

        assert submitted_ids == ["P_a"]
        assert results[0] == Outcome.skipped("SKIPPED")
        assert results[1] == Outcome.failed("DEPENDENCY_FAILED")

    def test_status_text_in_the_middle_of_output_is_not_a_status(self, tmp_path):
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        body = "PIPELINE_STATUS: INVALID_STATE\nstill going\nPIPELINE_STATUS: ACCEPTED"
        with patch(_WAIT, return_value=_task_result(body)):
            results = run_dag(
                steps=[DagStep(id="s1", prompt="P1", engine="cursor")],
                timeout=5.0,
                idempotency_key=f"dag:mid:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
            )
        assert results == [
            Outcome.ok("PIPELINE_STATUS: INVALID_STATE\nstill going", status="ACCEPTED")
        ]

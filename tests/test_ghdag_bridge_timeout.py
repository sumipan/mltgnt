"""Timeout annotation and cancel marker tests for ghdag_bridge."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from unittest.mock import patch

from mltgnt.bridges.ghdag_bridge import (
    DagStep,
    _request_cancel,
    run_dag,
    run_job,
)
from mltgnt.skill.outcome import Outcome
from tests.ghdag_bridge_helpers import (
    _WAIT,
    _make_jobs_dir,
    _make_jobs_dir_dag,
    _task_result,
)

class TestTaskTimeoutSecAnnotations:
    """task_timeout_sec is written to exec.jsonl annotations.timeout_sec."""

    @staticmethod
    def _records(jobs_dir: Path) -> list[dict]:
        text = (jobs_dir / "exec.jsonl").read_text(encoding="utf-8")
        return [json.loads(ln) for ln in text.splitlines() if ln.strip()]

    def _run_single(self, tmp_path: Path, **kwargs) -> list[dict]:
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        with patch(_WAIT, return_value=_task_result("")):
            run_job(
                prompt="test prompt",
                engine="cursor",
                model="auto",
                timeout=5.0,
                idempotency_key=f"scheduler:tts:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
                **kwargs,
            )
        return self._records(jobs_dir)

    def _run_dag(self, tmp_path: Path, **kwargs) -> list[dict]:
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        with patch(_WAIT, return_value=_task_result("")):
            run_dag(
                steps=[
                    DagStep(id="s1", prompt="P1", engine="cursor"),
                    DagStep(id="s2", prompt="P2", engine="cursor", depends=["s1"]),
                ],
                timeout=5.0,
                idempotency_key=f"dag:tts:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
                **kwargs,
            )
        return self._records(jobs_dir)

    def test_run_job_writes_timeout_sec(self, tmp_path):
        records = self._run_single(tmp_path, task_timeout_sec=300)
        assert len(records) == 1
        annotations = records[0].get("annotations") or {}
        assert "timeout_sec" in annotations
        assert float(annotations["timeout_sec"]) == 300

    def test_run_job_omits_timeout_sec_by_default(self, tmp_path):
        records = self._run_single(tmp_path)
        assert len(records) == 1
        assert "timeout_sec" not in (records[0].get("annotations") or {})

    def test_run_dag_writes_timeout_sec_on_all_steps(self, tmp_path):
        records = self._run_dag(tmp_path, task_timeout_sec=300)
        assert len(records) == 2
        for record in records:
            annotations = record.get("annotations") or {}
            assert float(annotations["timeout_sec"]) == 300

    def test_run_dag_omits_timeout_sec_by_default(self, tmp_path):
        records = self._run_dag(tmp_path)
        assert len(records) == 2
        for record in records:
            assert "timeout_sec" not in (record.get("annotations") or {})


# ---------------------------------------------------------------------------
# Timeout requests cancel via jobs/cancel/<uuid> marker (#5034)
# ---------------------------------------------------------------------------


def _exec_uuids(jobs_dir: Path) -> list[str]:
    lines = (jobs_dir / "exec.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(ln)["uuid"] for ln in lines if ln.strip()]


class TestTimeoutCancel:

    def test_run_job_cancel_failure_appended(self, tmp_path):
        jobs_dir = _make_jobs_dir(tmp_path)
        # A regular file where the cancel directory should be makes mkdir fail.
        (jobs_dir / "cancel").write_text("blocker", encoding="utf-8")
        with patch(_WAIT, side_effect=TimeoutError):
            outcome = run_job(
                prompt="prompt",
                engine="cursor",
                model="auto",
                timeout=3.0,
                idempotency_key=f"scheduler:cancel:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=jobs_dir / "done",
            )
        assert outcome.outcome == "failed"
        assert outcome.code == "TIMEOUT"
        assert outcome.detail.startswith("timeout (3.0s); cancel failed: ")
        assert len(outcome.detail) > len("timeout (3.0s); cancel failed: ")

    def test_request_cancel_returns_error_string_on_oserror(self, tmp_path):
        blocker = tmp_path / "jobs" / "cancel"
        blocker.parent.mkdir()
        blocker.write_text("not a dir", encoding="utf-8")
        err = _request_cancel(tmp_path / "jobs" / "done", "abc")
        assert isinstance(err, str) and err

    def test_request_cancel_success_returns_none(self, tmp_path):
        assert _request_cancel(tmp_path / "jobs" / "done", "abc") is None
        assert (tmp_path / "jobs" / "cancel" / "abc").is_file()

    def test_run_dag_timeout_writes_cancel_marker_for_step(self, tmp_path):
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        with patch(_WAIT, side_effect=TimeoutError):
            results = run_dag(
                steps=[DagStep(id="s1", prompt="P1", engine="cursor")],
                timeout=3.0,
                idempotency_key=f"dag:cancel:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
            )
        assert results == [Outcome.failed("TIMEOUT", "timeout (3.0s)")]
        uuids = _exec_uuids(jobs_dir)
        assert len(uuids) == 1
        assert (jobs_dir / "cancel" / uuids[0]).is_file()

    def test_run_dag_remaining_exhausted_does_not_submit(self, tmp_path):
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        with patch(_WAIT) as mock_wait:
            results = run_dag(
                steps=[DagStep(id="s1", prompt="P1", engine="cursor")],
                timeout=0.0,
                idempotency_key=f"dag:cancel:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
            )
        mock_wait.assert_not_called()
        assert results == [Outcome.failed("TIMEOUT", "timeout (0.0s)")]
        assert _exec_uuids(jobs_dir) == []

    def test_run_dag_budget_is_shared_across_steps(self, tmp_path):
        jobs_dir, done_dir = _make_jobs_dir_dag(tmp_path)
        timeouts: list[float] = []

        def fake_wait(exec_done_dir, jobs, step_uuid, *, timeout):
            timeouts.append(timeout)
            return _task_result("out")

        with patch(_WAIT, side_effect=fake_wait):
            run_dag(
                steps=[
                    DagStep(id="s1", prompt="P1", engine="cursor"),
                    DagStep(id="s2", prompt="P2", engine="cursor", depends=["s1"]),
                ],
                timeout=100.0,
                idempotency_key=f"dag:budget:{uuid.uuid4()}",
                jobs_dir=jobs_dir,
                exec_done_dir=done_dir,
            )
        assert len(timeouts) == 2
        assert timeouts[0] <= 100.0
        assert timeouts[1] <= timeouts[0]

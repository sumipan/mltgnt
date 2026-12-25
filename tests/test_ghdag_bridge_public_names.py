"""The bridge uses ghdag's public cancel, engine-paused and done-code names."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from ghdag import EnginePausedError, GhdagError

from mltgnt.bridges.ghdag_bridge import (
    _resume_error_from_done,
    _timeout_message,
    run_job_with_reply,
)
from mltgnt.skill.outcome import Outcome

TASK_UUID = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"


def _args(tmp_path: Path):
    jobs = tmp_path / "jobs"
    done = jobs / "done"
    done.mkdir(parents=True, exist_ok=True)
    return ("prompt", "claude", None, 0.2, "key-public-names", jobs, done)


def test_timeout_writes_cancel_marker_for_unstarted_task(tmp_path, monkeypatch):
    import json

    line = json.dumps({"uuid": TASK_UUID, "engine": "claude"})
    monkeypatch.setattr(
        "ghdag.pipeline.TaskQueue.enqueue", lambda self, *a, **k: [line]
    )

    def _wait(*_a, **_k):
        raise TimeoutError("never started")

    monkeypatch.setattr("ghdag.pipeline.wait_result", _wait)
    args = _args(tmp_path)
    outcome, _ = run_job_with_reply(*args)
    assert outcome == Outcome.failed("TIMEOUT", outcome.detail)
    assert (args[5] / "cancel" / TASK_UUID).exists()


def test_timeout_message_creates_marker(tmp_path):
    done = tmp_path / "jobs" / "done"
    done.mkdir(parents=True)
    msg = _timeout_message(1.0, done, TASK_UUID)
    assert (tmp_path / "jobs" / "cancel" / TASK_UUID).exists()
    assert "cancel failed:" not in msg


def test_timeout_message_reports_marker_failure(tmp_path):
    done = tmp_path / "jobs" / "done"
    done.mkdir(parents=True)
    (tmp_path / "jobs" / "cancel").write_bytes(b"")
    msg = _timeout_message(1.0, done, TASK_UUID)
    assert "cancel failed:" in msg
    assert "cancel" in msg.split("cancel failed:", 1)[1]


def test_engine_paused_is_skipped(tmp_path, monkeypatch):
    def _enqueue(self, *_a, **_k):
        raise EnginePausedError(
            "paused", step_id="skill", engines=("claude",), reason="quota", resume_at=None
        )

    monkeypatch.setattr("ghdag.pipeline.TaskQueue.enqueue", _enqueue)
    assert run_job_with_reply(*_args(tmp_path)) == (Outcome.skipped("ENGINE_PAUSED"), None)


def test_other_ghdag_error_propagates(tmp_path, monkeypatch):
    def _enqueue(self, *_a, **_k):
        raise GhdagError("x", code="OTHER")

    monkeypatch.setattr("ghdag.pipeline.TaskQueue.enqueue", _enqueue)
    with pytest.raises(GhdagError):
        run_job_with_reply(*_args(tmp_path))


def test_resume_error_from_done():
    assert _resume_error_from_done("RESUME_UNAVAILABLE:no session") == "RESUME_UNAVAILABLE"
    assert _resume_error_from_done("RESUME_FAILED") == "RESUME_FAILED"
    assert _resume_error_from_done("") is None

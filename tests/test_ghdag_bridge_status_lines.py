"""run_job, run_job_with_reply and wait_job apply the same status-line rule."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mltgnt.bridges.ghdag_bridge import run_job, run_job_with_reply, wait_job
from mltgnt.skill.outcome import Outcome

TASK_UUID = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
_keys = itertools.count()


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch):
    state = {"body": "report", "outcome": "success"}
    line = json.dumps({"uuid": TASK_UUID, "engine": "claude"})

    def _enqueue(self, *_a, idempotency_key=None, **_k):
        # Record the key like the real enqueue does, so a repeat is a duplicate.
        with open(self._exec_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"idempotency_key": idempotency_key}) + "\n")
        return [line]

    monkeypatch.setattr("ghdag.pipeline.TaskQueue.enqueue", _enqueue)

    def _wait(*_a, **_k):
        return SimpleNamespace(
            outcome=state["outcome"],
            final_body=state["body"],
            reply=None,
            output_tail="",
            done="",
            stderr_path=None,
            resumed=False,
        )

    monkeypatch.setattr("ghdag.pipeline.wait_result", _wait)
    return state


def _args(tmp_path: Path, key: str | None = None):
    jobs = tmp_path / "jobs"
    done = jobs / "done"
    done.mkdir(parents=True, exist_ok=True)
    return ("prompt", "claude", None, 0.2, key or f"k{next(_keys)}", jobs, done)


CASES = [
    ("report", Outcome.ok("report")),
    ("report\nPIPELINE_STATUS: DONE", Outcome.ok("report", status="DONE")),
    ("report\nPIPELINE_STATUS: SKIPPED", Outcome.skipped("SKIPPED")),
    ("report\nPIPELINE_STATUS: INVALID_STATE", Outcome.failed("INVALID_STATE", "report")),
    (
        "report\nPIPELINE_STATUS: DONE because x",
        Outcome.ok("report\nbecause x", status="DONE"),
    ),
]


@pytest.mark.parametrize("body,expected", CASES)
def test_run_job_equals_with_reply(tmp_path, fake, body, expected):
    fake["body"] = body
    a = run_job(*_args(tmp_path))
    b = run_job_with_reply(*_args(tmp_path))[0]
    assert a == b == expected


@pytest.mark.parametrize("body,expected", CASES)
def test_wait_job_equals_run_job(tmp_path, fake, body, expected):
    fake["body"] = body
    args = _args(tmp_path)
    assert wait_job(TASK_UUID, args[5], args[6], 0.2) == run_job(*_args(tmp_path)) == expected


def test_failed_task(tmp_path, fake):
    fake["outcome"] = "failed_exit"
    a = run_job(*_args(tmp_path))
    b = run_job_with_reply(*_args(tmp_path))[0]
    assert a == b
    assert a.outcome == "failed"
    assert a.code == "FAILED_EXIT"
    args = _args(tmp_path)
    assert wait_job(TASK_UUID, args[5], args[6], 0.2) == a


@pytest.mark.parametrize("first,second", [(run_job, run_job_with_reply), (run_job_with_reply, run_job)])
def test_duplicate_key(tmp_path, fake, first, second):
    args = _args(tmp_path, "dup")
    assert first(*args) is not None  # records the key
    r1 = run_job(*args)
    r2 = run_job_with_reply(*args)[0]
    assert r1 == r2 == Outcome.skipped("DUPLICATE")

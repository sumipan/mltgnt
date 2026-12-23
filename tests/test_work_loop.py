import dataclasses
import json

import pytest

import mltgnt.agent
from mltgnt.agent import WorkLoopConfig, WorkLoopOutcome, WorkLoopStatus, run_work_loop


def _outcome(status):
    return WorkLoopOutcome(
        status=status, reason="finished", message="", artifacts=[], plan=None, trace=None
    )


def test_outcome_converts_string_and_is_frozen():
    outcome = _outcome("IMPL_DONE")
    assert isinstance(outcome.status, WorkLoopStatus)
    assert outcome.status == "IMPL_DONE"
    with pytest.raises(dataclasses.FrozenInstanceError):
        outcome.status = "BLOCKED"


def test_outcome_rejects_unknown_status():
    with pytest.raises(ValueError):
        _outcome("NOT_A_STATUS")


def test_run_work_loop_returns_impl_done():
    replies = iter([
        json.dumps({"items": [{"id": "1", "title": "Answer"}]}),
        json.dumps({"thought": "done", "tool": "finish", "args": {"message": "UTC"}}),
    ])
    outcome = run_work_loop(
        "Which timezone?",
        llm_call=lambda prompt, *, tool_result=None: next(replies),
        tools=lambda name, args: "",
        cfg=WorkLoopConfig(),
    )
    assert outcome.status is WorkLoopStatus.IMPL_DONE
    assert outcome.message == "UTC"


def test_package_exports_outcome_types():
    assert {"WorkLoopOutcome", "WorkLoopStatus"} <= set(mltgnt.agent.__all__)

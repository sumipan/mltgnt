"""tests for scheduler turn action (#8628)."""
from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.scheduler.actions.turn import run_turn_action
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.outcome import Outcome


@dataclass
class RecordingTurnHandler:
    calls: list[TurnInput] = field(default_factory=list)

    def handle(self, turn: TurnInput) -> TurnResult:
        self.calls.append(turn)
        return TurnResult(kind="reply", text="hello")


def _turn_job(**overrides: object) -> ScheduleJob:
    upstream_output = overrides.pop("upstream_output", None)
    raw = {
        "id": "job-turn",
        "mode": "scheduled",
        "action": "turn",
        "notify": "silent",
        "every_day_at": "10:00",
        "persona": "p",
        "action_args": {"instruction": "I"},
    }
    raw.update(overrides)
    job = ScheduleJob.from_dict(raw)
    if upstream_output is not None:
        job.upstream_output = str(upstream_output)
    return job


def test_run_turn_action_builds_turn_input() -> None:
    """#8628 AC-1: upstream output is appended and handler result is returned."""
    handler = RecordingTurnHandler()
    job = _turn_job(upstream_output="U")

    result = run_turn_action(job, turn_handler=handler, channel="C1")

    assert result.outcome == "ok"
    assert result.body == "hello"
    assert len(handler.calls) == 1
    turn = handler.calls[0]
    assert turn.conversation_id == "C1:job-turn"
    assert turn.text == "I\n\nU"
    assert turn.persona_id == "p"


def test_run_turn_action_same_job_same_conversation() -> None:
    """#8628 AC-2: repeated runs use the same conversation id."""
    handler = RecordingTurnHandler()
    job = _turn_job()

    run_turn_action(job, turn_handler=handler, channel="C1")
    run_turn_action(job, turn_handler=handler, channel="C1")

    assert len(handler.calls) == 2
    assert handler.calls[0].conversation_id == handler.calls[1].conversation_id


@pytest.mark.parametrize(
    ("job_kwargs", "channel"),
    [
        ({"persona": None}, "C1"),
        ({"action_args": {}}, "C1"),
        ({}, ""),
    ],
    ids=["missing_persona", "missing_instruction", "empty_channel"],
)
def test_run_turn_action_rejects_missing_input(
    job_kwargs: dict[str, object],
    channel: str,
) -> None:
    """#8628 AC-3: invalid input returns failure without calling the handler."""
    handler = RecordingTurnHandler()
    job = _turn_job(**job_kwargs)

    result = run_turn_action(job, turn_handler=handler, channel=channel)

    assert result.outcome == "failed"
    assert result.code == "USAGE_ERROR"
    assert result.detail.startswith(f"job {job.id}:")
    assert handler.calls == []

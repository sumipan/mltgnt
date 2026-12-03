"""PersonaScheduler turn job integration (#8628)."""
from __future__ import annotations

import threading
from datetime import date
from pathlib import Path
from unittest.mock import Mock

from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.scheduler import PersonaScheduler, ScheduleJob


class FakeMedia:
    def __init__(self) -> None:
        self.posts: list[tuple[str, str, str | None]] = []

    def post(
        self,
        text: str,
        space: str,
        thread: str | None = None,
        *,
        extra: object = None,
    ) -> str | None:
        self.posts.append((text, space, thread))
        return "M1"

    def update(self, message_id: str, text: str) -> bool:
        return True

    def set_status(self, message_id: str, status: object) -> bool:
        return True

    def upload(self, path: str, space: str, thread: str | None = None) -> bool:
        return False

    def react(self, message_id: str, name: str) -> bool:
        return True


class TurnStub:
    def handle(self, turn: TurnInput) -> TurnResult:
        return TurnResult(kind="reply", text="turn reply")


def test_turn_job_posts_result_without_scheduler_memory(tmp_path: Path) -> None:
    """#8628 AC-4: turn posts once and scheduler memory hook stays idle."""
    media = FakeMedia()
    memory = Mock()
    job = ScheduleJob.from_dict(
        {
            "id": "turn_job",
            "mode": "scheduled",
            "every_day_at": "10:00",
            "action": "turn",
            "action_args": {"instruction": "go"},
            "notify": "slack_custom",
            "slack_channel": "C1",
            "memory": True,
            "persona": "p",
        },
    )
    finished = threading.Event()
    sch = PersonaScheduler(
        media,
        state_dir=tmp_path / "state",
        jobs=[job],
        turn_handler=TurnStub(),
        append_memory_fn=memory,
    )
    sch.reload_jobs()
    sch._spawn_job(job, date(2026, 6, 1), on_finish=finished.set)
    assert finished.wait(timeout=10)
    assert len(media.posts) == 1
    assert media.posts[0][0] == "turn reply"
    assert media.posts[0][1] == "C1"
    memory.assert_not_called()

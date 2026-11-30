"""PersonaScheduler notifies through MediaClient and the legacy protocol (#4027)."""
from __future__ import annotations

import threading
from datetime import date
from pathlib import Path

import pytest

from mltgnt.interfaces.media import Status
from mltgnt.scheduler import PersonaScheduler
from mltgnt.scheduler.models import ScheduleJob

_NO_EXTRA = object()


class FakeMedia:
    def __init__(self) -> None:
        self.posts: list[tuple[str, str, str | None]] = []
        self.post_extras: list[object] = []

    def post(
        self,
        text: str,
        space: str,
        thread: str | None = None,
        *,
        extra: object = _NO_EXTRA,
    ) -> str | None:
        self.posts.append((text, space, thread))
        self.post_extras.append(extra)
        return "M1"

    def update(self, message_id: str, text: str) -> bool:
        return True

    def set_status(self, message_id: str, status: Status) -> bool:
        return True

    def upload(self, path: str, space: str, thread: str | None = None) -> bool:
        return False

    def react(self, message_id: str, name: str) -> bool:
        return True


class LegacySlack:
    def __init__(self) -> None:
        self.posts: list[tuple[str, dict]] = []

    def post_message(self, text: str, channel: str, thread_ts: str | None = None, **kwargs: object) -> bool:
        self.posts.append((text, {"channel": channel, "thread_ts": thread_ts, **kwargs}))
        return True


class MemoryLog:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []
        self.assistant_recorded = threading.Event()

    def __call__(self, persona: str, role: str, text: str, ts: str, **kwargs: object) -> bool:
        self.rows.append((persona, role, text))
        if role == "assistant":
            self.assistant_recorded.set()
        return True


def _job() -> ScheduleJob:
    return ScheduleJob.from_dict(
        {
            "id": "job-a",
            "mode": "scheduled",
            "action": "fake",
            "notify": "slack_secretary",
            "every_day_at": "10:00",
            "persona": "persona-a",
            "memory": True,
        }
    )


def _run(slack: object, tmp_path: Path) -> MemoryLog:
    memory = MemoryLog()
    sch = PersonaScheduler(
        slack,  # type: ignore[arg-type]
        state_dir=tmp_path / "state",
        jobs=[_job()],
        repo_root=tmp_path,
        notify_channel_resolver=lambda job: "S1",
        append_memory_fn=memory,
        actions={"fake": lambda job: (True, "done text")},
    )
    sch.reload_jobs()
    sch._spawn_job(_job(), date(2026, 1, 5))
    assert memory.assistant_recorded.wait()
    return memory


def test_media_client_notify_and_memory(tmp_path: Path) -> None:
    media = FakeMedia()
    memory = _run(media, tmp_path)
    assert media.posts == [("done text", "S1", None)]
    assert [r[1] for r in memory.rows if r[1] == "assistant"] == ["assistant"]
    assert ("persona-a", "assistant", "done text") in memory.rows


def test_notify_silent_job_posts_with_silent_extra(tmp_path: Path) -> None:
    """Issue #8287 AC3."""
    media = FakeMedia()
    job = ScheduleJob.from_dict(
        {
            "id": "job-a",
            "mode": "scheduled",
            "action": "fake",
            "notify": "slack_secretary",
            "every_day_at": "10:00",
            "notify_silent": True,
        }
    )
    sch = PersonaScheduler(
        media,  # type: ignore[arg-type]
        state_dir=tmp_path / "state",
        jobs=[job],
        repo_root=tmp_path,
        notify_channel_resolver=lambda _job: "S1",
    )
    sch._post(job, "done text")
    assert media.posts == [("done text", "S1", None)]
    assert media.post_extras == [{"silent": True}]


def test_job_without_notify_silent_posts_without_extra_kwarg(tmp_path: Path) -> None:
    """Issue #8287 AC4."""
    media = FakeMedia()
    _run(media, tmp_path)
    assert media.post_extras == [_NO_EXTRA]


def test_legacy_protocol_notify_and_memory(tmp_path: Path) -> None:
    legacy = LegacySlack()
    with pytest.warns(DeprecationWarning):
        memory = _run(legacy, tmp_path)
    assert legacy.posts == [("done text", {"channel": "S1", "thread_ts": None})]
    assert ("persona-a", "assistant", "done text") in memory.rows

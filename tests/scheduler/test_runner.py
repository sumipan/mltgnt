"""Tests for PersonaScheduler memory recording (Issue #9382)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory._format import format_timestamp
from mltgnt.memory.turn_records import SCHEDULED_SOURCE_TAG, scheduled_dedupe_base
from mltgnt.scheduler import PersonaScheduler
from mltgnt.scheduler.models import ScheduleJob


def test_record_to_memory_uses_memory_owned_strings(tmp_path: Path) -> None:
    """Issue #9382 AC-7."""
    calls: list[tuple[tuple, dict]] = []

    def append_memory_fn(*args, **kwargs):
        calls.append((args, kwargs))
        return True

    job = ScheduleJob.from_dict(
        {
            "id": "sched-job",
            "mode": "scheduled",
            "action": "fake",
            "notify": "slack_custom",
            "slack_channel": "C1",
            "every_day_at": "10:00",
            "persona": "persona-a",
            "memory": True,
        }
    )
    fired_at = datetime(2026, 12, 10, 9, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[job],
        append_memory_fn=append_memory_fn,
    )
    sch._record_to_memory(job, "done text", True, fired_at)

    ts = format_timestamp(fired_at)
    base = scheduled_dedupe_base(job.id, fired_at)
    assert len(calls) == 2
    assert calls[0] == (
        ("persona-a", "user", "[schedule task: sched-job]", ts),
        {"source_tag": SCHEDULED_SOURCE_TAG, "dedupe_key": f"{base}:user"},
    )
    assert calls[1] == (
        ("persona-a", "assistant", "done text", ts),
        {"source_tag": SCHEDULED_SOURCE_TAG, "dedupe_key": f"{base}:assistant"},
    )


def test_record_to_memory_values_are_stored_by_memory(tmp_path: Path) -> None:
    """Issue #9386: the scheduler's callback values are accepted by the memory entry point."""
    from functools import partial

    from mltgnt.config import MemoryConfig
    from mltgnt.memory import append_memory_entry, read_memory_entries

    cfg = MemoryConfig(chat_dir=tmp_path / "chat", commit_debounce_sec=None)
    job = ScheduleJob.from_dict(
        {
            "id": "sched-job",
            "mode": "scheduled",
            "action": "fake",
            "notify": "slack_custom",
            "slack_channel": "C1",
            "every_day_at": "10:00",
            "persona": "persona-a",
            "memory": True,
        }
    )
    fired_at = datetime(2026, 12, 10, 9, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[job],
        append_memory_fn=partial(append_memory_entry, cfg),
    )
    sch._record_to_memory(job, "done text", True, fired_at)

    entries = read_memory_entries(cfg, "persona-a")
    assert [(e.role, e.source, e.ts) for e in entries] == [
        ("user", "scheduled", fired_at),
        ("assistant", "scheduled", fired_at),
    ]


def test_registers_memory_reflect_with_chat_memory_dir(tmp_path: Path) -> None:
    """Issue #9562: memory_reflect registers when chat_memory_dir is set."""
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    config = MemoryConfig(
        chat_dir=tmp_path,
        chat_memory_dir=mem_dir,
        use_dream_summary=False,
        commit_debounce_sec=None,
    )
    job = ScheduleJob.from_dict(
        {
            "id": "reflect",
            "mode": "scheduled",
            "action": "memory_reflect",
            "notify": "silent",
            "every_day_at": "10:00",
        }
    )
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[],
        memory_config=config,
        repo_root=tmp_path,
    )
    ok, _msg = sch.execute_action(job)
    assert ok is True

    bare = PersonaScheduler(slack=None, state_dir=tmp_path / "state2", jobs=[])
    with pytest.raises(ValueError):
        bare.execute_action(job)

"""Round trips on real files: memory, scheduler state."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.scheduler.state import SchedulePaths


@pytest.mark.parametrize(
    "dt",
    [
        datetime(2026, 9, 25, 12, 30, 15),
        datetime(2026, 9, 25, 12, 30, 15, tzinfo=timezone(timedelta(hours=9))),
    ],
    ids=["naive", "aware"],
)
def test_interval_last_fired_round_trip(tmp_path: Path, dt: datetime) -> None:
    paths = SchedulePaths(tmp_path)
    paths.write_interval_last_fired("job-a", dt)
    loaded = paths.load_all_interval_last_fired()
    assert loaded == {"job-a": dt}
    assert loaded["job-a"].tzinfo == dt.tzinfo

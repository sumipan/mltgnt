"""Round trips on real files: memory, scheduler state."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.scheduler.state import SchedulePaths
from mltgnt.skill.models import MatchKind, make_rationale, rationale_kind
from mltgnt.skill.signals import format_status_line, split_status_lines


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


@pytest.mark.parametrize("word", ["ACCEPTED", "ALREADY_APPLIED", "SKIPPED"])
def test_format_status_line_round_trips_through_split_status_lines(word: str) -> None:
    """Issue #9900 AC1."""
    body = "body"
    split = split_status_lines(f"{body}\n{format_status_line(word)}", [word])
    assert split.status == word
    assert split.body == body


@pytest.mark.parametrize("invalid", ["", "not a name", "A\nB"])
def test_format_status_line_rejects_invalid_words(invalid: str) -> None:
    """Issue #9900 AC1."""
    with pytest.raises(ValueError):
        format_status_line(invalid)


def test_rationale_kind_round_trips_make_rationale() -> None:
    """Issue #9900 AC4."""
    for kind in MatchKind:
        if kind is MatchKind.NONE:
            continue
        assert rationale_kind(make_rationale(kind, "x:y")) == kind
    assert make_rationale(MatchKind.NONE) == "none"
    assert rationale_kind("none") == MatchKind.NONE
    assert rationale_kind("foo:bar") is None
    assert rationale_kind("literal") is None

"""Tests for schedule YAML loading (Issue #9173)."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml

from mltgnt.scheduler.loader import load_schedule_jobs

_LOADER_LOGGER = "mltgnt.scheduler.loader"


def _write_schedule(path: Path, document: object) -> None:
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def test_load_schedule_jobs_ac5_unknown_top_level_job_key(tmp_path: Path) -> None:
    """Issue #9173 AC5: typo job: suggests jobs in ValueError message."""
    path = tmp_path / "schedule.yaml"
    _write_schedule(path, {"job": [], "jobs": []})
    with pytest.raises(ValueError) as exc_info:
        load_schedule_jobs(path)
    msg = str(exc_info.value)
    assert "job" in msg
    assert "did you mean 'jobs'" in msg


def test_load_schedule_jobs_ac6_top_level_list_raises(tmp_path: Path) -> None:
    """Issue #9173 AC6: top-level list is not a mapping."""
    path = tmp_path / "schedule.yaml"
    path.write_text("- a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="top level must be a mapping"):
        load_schedule_jobs(path)


def test_load_schedule_jobs_ac7_missing_file_warns_and_returns_empty(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #9173 AC7: missing schedule path logs one WARNING and returns []."""
    missing = tmp_path / "schedule.yaml"
    with caplog.at_level(logging.WARNING, logger=_LOADER_LOGGER):
        assert load_schedule_jobs(missing) == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert str(missing) in warnings[0].message


def test_load_schedule_jobs_rejects_unknown_top_level_keys(tmp_path: Path) -> None:
    """Issue #9173: unknown top-level keys fail at load time."""
    path = tmp_path / "schedule.yaml"
    _write_schedule(path, {"job": [], "jobs": []})
    with pytest.raises(ValueError, match="job") as exc_info:
        load_schedule_jobs(path)
    msg = str(exc_info.value)
    assert "jobs" in msg


def test_load_schedule_jobs_accepts_empty_jobs_list(tmp_path: Path) -> None:
    """Issue #9173: jobs: [] is a valid explicit empty schedule."""
    path = tmp_path / "schedule.yaml"
    _write_schedule(path, {"jobs": []})
    assert load_schedule_jobs(path) == []


def test_load_schedule_jobs_missing_jobs_key_returns_empty(tmp_path: Path) -> None:
    """Issue #9173: empty mapping without jobs key yields no jobs."""
    path = tmp_path / "schedule.yaml"
    _write_schedule(path, {})
    assert load_schedule_jobs(path) == []


def test_load_schedule_jobs_null_jobs_returns_empty(tmp_path: Path) -> None:
    """Issue #9173: jobs: (null) keeps loading as an empty schedule."""
    path = tmp_path / "schedule.yaml"
    path.write_text("jobs:\n", encoding="utf-8")
    assert load_schedule_jobs(path) == []

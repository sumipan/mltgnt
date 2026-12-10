"""Tests for schedule YAML loading (Issue #9173)."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from mltgnt.exceptions import ConfigError
from mltgnt.scheduler.loader import load_schedule_jobs


def _write_schedule(path: Path, document: object) -> None:
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def test_load_schedule_jobs_rejects_missing_file(tmp_path: Path) -> None:
    """Issue #9173: a configured schedule path must exist."""
    missing = tmp_path / "schedule.yaml"
    with pytest.raises(ConfigError, match="not found") as exc_info:
        load_schedule_jobs(missing)
    assert exc_info.value.code == "SCHEDULE_FILE_NOT_FOUND"


def test_load_schedule_jobs_requires_jobs_key(tmp_path: Path) -> None:
    """Issue #9173: an existing schedule file must declare top-level jobs."""
    path = tmp_path / "schedule.yaml"
    _write_schedule(path, {})
    with pytest.raises(ConfigError, match="jobs") as exc_info:
        load_schedule_jobs(path)
    assert exc_info.value.code == "SCHEDULE_UNKNOWN_KEY"
    assert "jobs" in (exc_info.value.hint or "")


def test_load_schedule_jobs_rejects_unknown_top_level_keys(tmp_path: Path) -> None:
    """Issue #9173: unknown top-level keys fail at load time."""
    path = tmp_path / "schedule.yaml"
    _write_schedule(path, {"job": [], "jobs": []})
    with pytest.raises(ConfigError, match="job") as exc_info:
        load_schedule_jobs(path)
    err = exc_info.value
    assert err.code == "SCHEDULE_UNKNOWN_KEY"
    assert err.hint == "Allowed: jobs"


def test_load_schedule_jobs_accepts_empty_jobs_list(tmp_path: Path) -> None:
    """Issue #9173: jobs: [] is a valid explicit empty schedule."""
    path = tmp_path / "schedule.yaml"
    _write_schedule(path, {"jobs": []})
    assert load_schedule_jobs(path) == []

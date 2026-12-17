from __future__ import annotations

import logging
from pathlib import Path

import yaml

from mltgnt.scheduler.models import (
    ScheduleJob,
    _DEFAULT_TIMEZONE,
    _reject_unknown_schedule_top_keys,
)

logger = logging.getLogger(__name__)


def load_schedule_jobs(
    yaml_path: Path,
    *,
    default_timezone: str = _DEFAULT_TIMEZONE,
) -> list[ScheduleJob]:
    if not yaml_path.is_file():
        logger.warning(
            "schedule file not found: %s; "
            "create the file or fix the path passed to the scheduler",
            yaml_path,
        )
        return []
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("schedule.yaml: top level must be a mapping")
    _reject_unknown_schedule_top_keys(data)
    jobs_raw = data.get("jobs") or []
    if not isinstance(jobs_raw, list):
        raise ValueError("schedule.yaml: jobs must be a list")
    jobs: list[ScheduleJob] = []
    for index, entry in enumerate(jobs_raw):
        if not isinstance(entry, dict):
            raise ValueError(
                f"schedule.yaml: jobs[{index}] must be a mapping, got {type(entry).__name__}"
            )
        jobs.append(ScheduleJob.from_dict(entry, default_timezone=default_timezone))
    return jobs

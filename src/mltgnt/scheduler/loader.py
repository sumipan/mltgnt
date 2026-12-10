from __future__ import annotations

from pathlib import Path

import yaml

from mltgnt.exceptions import ConfigError
from mltgnt.scheduler.models import (
    ScheduleJob,
    _DEFAULT_TIMEZONE,
    reject_unknown_schedule_top_keys,
)


def load_schedule_jobs(
    yaml_path: Path,
    *,
    default_timezone: str = _DEFAULT_TIMEZONE,
) -> list[ScheduleJob]:
    if not yaml_path.is_file():
        raise ConfigError(
            f"schedule file not found: {yaml_path}",
            code="SCHEDULE_FILE_NOT_FOUND",
            hint="Create the schedule file with a top-level 'jobs' list",
        )
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("schedule.yaml: root must be a mapping")
    reject_unknown_schedule_top_keys(data)
    jobs_raw = data["jobs"]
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

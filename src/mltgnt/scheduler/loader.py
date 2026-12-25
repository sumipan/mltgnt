from __future__ import annotations

import logging
from pathlib import Path

import yaml

from mltgnt.exceptions import ScheduleConfigError
from mltgnt.scheduler.models import (
    ScheduleJob,
    _reject_unknown_schedule_top_keys,
)

logger = logging.getLogger(__name__)


def load_schedule_jobs(
    yaml_path: Path,
    *,
    default_timezone: str,
) -> list[ScheduleJob]:
    if not yaml_path.is_file():
        logger.warning(
            "schedule file not found: %s; "
            "create the file or fix the path passed to the scheduler",
            yaml_path,
        )
        return []
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as e:
        raise ScheduleConfigError(
            f"schedule.yaml: file is not UTF-8 text: {yaml_path}",
            hint="save the schedule file as UTF-8",
        ) from e
    except yaml.YAMLError as e:
        raise ScheduleConfigError(
            f"schedule.yaml: invalid YAML: {e}",
            hint="fix the YAML syntax at the position shown in the message",
        ) from e
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ScheduleConfigError(
            "schedule.yaml: top level must be a mapping",
            hint="start the file with jobs:",
        )
    _reject_unknown_schedule_top_keys(data)
    jobs_raw = data.get("jobs") or []
    if not isinstance(jobs_raw, list):
        raise ScheduleConfigError(
            "schedule.yaml: jobs must be a list",
            hint='write jobs as a list with one "- id: ..." entry per job',
        )
    jobs: list[ScheduleJob] = []
    for index, entry in enumerate(jobs_raw):
        if not isinstance(entry, dict):
            raise ScheduleConfigError(
                f"schedule.yaml: jobs[{index}] must be a mapping, got {type(entry).__name__}",
                hint="write each job as a mapping with id, mode and action",
            )
        jobs.append(ScheduleJob.from_dict(entry, default_timezone=default_timezone))
    return jobs

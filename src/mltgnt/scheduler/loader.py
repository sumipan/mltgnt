from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import yaml

from mltgnt.exceptions import ScheduleConfigError
from mltgnt.scheduler.models import (
    ScheduleJob,
    _reject_unknown_schedule_top_keys,
)

logger = logging.getLogger(__name__)


class _DependencyTargetError(ScheduleConfigError):
    """A ``depends_on`` entry names an unknown or disabled job."""


def _check_dependency_targets(jobs: Sequence[ScheduleJob]) -> None:
    """Raise when an enabled job depends on an unknown or disabled job."""
    by_id = {j.id: j for j in jobs}
    problems: list[str] = []
    for job in jobs:
        if not job.enabled:
            continue
        for dep in job.depends_on:
            target = by_id.get(dep)
            if target is None:
                problems.append(
                    f"schedule: job {job.id!r} depends on {dep!r}, which is not defined"
                )
            elif not target.enabled:
                problems.append(
                    f"schedule: job {job.id!r} depends on {dep!r}, "
                    "which is disabled (enabled: false)"
                )
    if problems:
        raise _DependencyTargetError(
            "\n".join(problems),
            hint=(
                "correct the id in depends_on, enable the upstream job "
                "(enabled: true), or remove the entry from depends_on"
            ),
        )


def _load_schedule_file(
    path: Path,
    *,
    default_timezone: str,
) -> list[ScheduleJob]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as e:
        raise ScheduleConfigError(
            f"schedule.yaml: file is not UTF-8 text: {path}",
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
    jobs_raw = data.get("jobs", [])
    if not isinstance(jobs_raw, list):
        raise ScheduleConfigError(
            f"schedule.yaml: jobs must be a list, got {jobs_raw!r}",
            hint=(
                'write jobs as a list with one "- id: ..." entry per job, '
                "or jobs: [] for none"
            ),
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


def load_schedule_jobs(
    yaml_path: Path,
    *,
    default_timezone: str,
) -> list[ScheduleJob]:
    tagged: list[tuple[str, ScheduleJob]] = []
    if yaml_path.is_file():
        for job in _load_schedule_file(yaml_path, default_timezone=default_timezone):
            tagged.append((yaml_path.name, job))
    elif yaml_path.is_dir():
        files = sorted(
            (
                p
                for p in yaml_path.iterdir()
                if p.name.endswith(".yaml") and p.is_file()
            ),
            key=lambda p: p.name,
        )
        if not files:
            logger.warning(
                "schedule directory has no *.yaml files: %s; "
                "add a schedule file or fix the path passed to the scheduler",
                yaml_path,
            )
            return []
        for path in files:
            try:
                file_jobs = _load_schedule_file(path, default_timezone=default_timezone)
            except ScheduleConfigError as e:
                raise ScheduleConfigError(
                    f"{path.name}: {e}", code=e.code, hint=e.hint
                ) from e
            for job in file_jobs:
                tagged.append((path.name, job))
    else:
        logger.warning(
            "schedule file not found: %s; "
            "create the file or fix the path passed to the scheduler",
            yaml_path,
        )
        return []
    seen: dict[str, str] = {}
    for this_file, job in tagged:
        first_file = seen.get(job.id)
        if first_file is not None:
            raise ScheduleConfigError(
                f"schedule: duplicate job id {job.id!r} in {first_file} and {this_file}",
                hint=f"rename or remove one of the two jobs with id {job.id!r}; job ids must be unique because state files are named after them",
            )
        seen[job.id] = this_file
    result = [job for _, job in tagged]
    _check_dependency_targets(result)
    return result

"""
mltgnt.scheduler — job dispatch core + YAML parser.

Takes SchedulerConfig. Persona-related callbacks are injected via __init__.

Design: Issue #118 §3 (T4)
"""
from __future__ import annotations

from mltgnt.scheduler.models import (  # noqa: F401
    ActionFn,
    DAY_NAMES,
    ScheduleJob,
    _DEFAULT_TIMEZONE,
    _parse_hhmm,
    _to_minutes_since_midnight,
)
from mltgnt.skill.outcome import Outcome  # noqa: F401
from mltgnt.scheduler.loader import load_schedule_jobs
from mltgnt.scheduler.runner import PersonaScheduler
from mltgnt.scheduler.state import atomic_write_text

__all__ = [
    "Outcome",
    "ScheduleJob",
    "PersonaScheduler",
    "atomic_write_text",
    "load_schedule_jobs",
]

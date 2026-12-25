"""
mltgnt.skill — load and run Markdown-based skill files.

Design: Issue #124
Public API: discover, load, missing_requires, run, SkillMeta
"""
from __future__ import annotations

from mltgnt.skill.loader import discover, load
from mltgnt.skill.models import ExitStatus, SkillMeta  # noqa: F401
from mltgnt.skill.requires import missing_requires
from mltgnt.skill.runner import run

__all__ = [
    "SkillMeta",
    "discover",
    "load",
    "missing_requires",
    "run",
]


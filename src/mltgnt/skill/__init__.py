"""
mltgnt.skill — load and run Markdown-based skill files.

Design: Issue #124
Public API: check_fence, check_import_fence, check_portable, discover, load,
load_script, missing_requires, run, SkillMeta
"""
from __future__ import annotations

from mltgnt.skill.loader import discover, load
from mltgnt.skill.models import ExitStatus, SkillMeta  # noqa: F401
from mltgnt.skill.script_loader import load_script
from mltgnt.skill.requires import missing_requires
from mltgnt.skill.runner import run
from mltgnt.skill._fence import check_fence
from mltgnt.skill._import_fence import check_import_fence
from mltgnt.skill._portable import check_portable

__all__ = [
    "SkillMeta",
    "check_fence",
    "check_import_fence",
    "check_portable",
    "discover",
    "load",
    "load_script",
    "missing_requires",
    "run",
]


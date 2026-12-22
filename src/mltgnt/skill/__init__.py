"""
mltgnt.skill — load and run Markdown-based skill files.

Design: Issue #124
Public API: discover, load, missing_requires, run, SkillMeta
"""
from __future__ import annotations

from pathlib import Path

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


def discover_bodies(paths: list[Path]) -> list[str]:
    """discover + load body. Convenience for passing skill text to the memory layer."""
    from mltgnt.bridges.files_adapter import md_read

    path_list = [Path(p) for p in paths]
    skills = discover(path_list)
    return [
        md_read(meta.path.name, repo_root=meta.path.parent).content
        for meta in skills.values()
    ]

"""
mltgnt.skill.lint — structural validation of SKILL.md frontmatter.

Schema shape checks (#10132) plus rule-table checks (#10133).
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from mltgnt.skill.models import SkillMeta
from mltgnt.skill.rules import run_set_rules, run_skill_rules
from mltgnt.skill.schema import Finding, validate_frontmatter


def lint_skill_meta(fm: dict, path: Path) -> list[Finding]:
    """Validate frontmatter; return schema and rule findings."""
    return [*validate_frontmatter(fm), *run_skill_rules(fm, path)]


def lint_skill_set(metas: Mapping[str, SkillMeta]) -> list[tuple[Path, Finding]]:
    """Cross-skill rule checks on a loaded skill set."""
    return run_set_rules(metas)

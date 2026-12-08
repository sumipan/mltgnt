"""
mltgnt.skill.requires — SKILL.md ``requires`` frontmatter and host capability checks.

Design: Issue #9034
"""
from __future__ import annotations

from collections.abc import Collection

from mltgnt.skill.models import SkillMeta


def parse_requires_frontmatter(raw: object) -> list[str]:
    """Parse frontmatter ``requires``; ``None`` becomes ``[]``."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"requires must be a list of non-empty strings: {raw!r}")
    if raw and not all(isinstance(x, str) and x for x in raw):
        raise ValueError(f"requires must be a list of non-empty strings: {raw!r}")
    seen: set[str] = set()
    result: list[str] = []
    for item in raw:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def missing_requires(
    skills: dict[str, SkillMeta],
    *,
    provided: Collection[str],
) -> dict[str, list[str]]:
    """Return per-skill missing capability names not present in ``provided``."""
    provided_set = frozenset(provided)
    out: dict[str, list[str]] = {}
    for name, meta in skills.items():
        missing = [req for req in meta.requires if req not in provided_set]
        if missing:
            out[name] = missing
    return out

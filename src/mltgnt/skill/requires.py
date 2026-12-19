"""
mltgnt.skill.requires — SKILL.md ``requires`` frontmatter and host capability checks.

Design: Issue #9034
"""
from __future__ import annotations

import re
from collections.abc import Collection

from mltgnt.config import get_skill_config
from mltgnt.skill.models import SkillMeta

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def parse_env_passthrough_frontmatter(raw: object) -> tuple[str, ...]:
    """Parse frontmatter ``env_passthrough``; ``None`` and ``[]`` become ``()``."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(
            f"env_passthrough must be a list of environment variable names: {raw!r}"
        )
    seen: set[str] = set()
    result: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item or not _ENV_NAME_RE.match(item):
            raise ValueError(
                f"env_passthrough must be a list of environment variable names: {raw!r}"
            )
        if item not in seen:
            seen.add(item)
            result.append(item)
    return tuple(result)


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


def unmet_requires(meta: SkillMeta) -> list[str]:
    """Return ``meta.requires`` names not provided by ``SkillConfig``.

    Returns ``[]`` when no provider is configured or ``meta.requires`` is empty
    (the provider is not called in that case). Exceptions from the provider propagate.
    """
    if not meta.requires:
        return []
    provider = get_skill_config().provided_capabilities
    if provider is None:
        return []
    missing = missing_requires({meta.name: meta}, provided=provider())
    return missing.get(meta.name, [])


def requires_skip_message(skill_name: str, missing: list[str]) -> str | None:
    """Format the notification text when a scheduled skill is skipped."""
    custom = get_skill_config().requires_skip_message
    if custom is not None:
        return custom(skill_name, missing)
    joined = ", ".join(missing)
    return (
        f"Skipped skill '{skill_name}': missing required capabilities: {joined}"
    )

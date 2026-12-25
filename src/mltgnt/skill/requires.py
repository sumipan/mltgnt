"""
mltgnt.skill.requires — SKILL.md frontmatter parsing and pre-run host checks.

Parses ``requires``, ``env_passthrough``, and ``bin`` frontmatter; validates names;
compares ``requires`` to ``SkillConfig.provided_capabilities``; and before each
scheduled run checks that passthrough env vars are set and binaries are on ``PATH``.

Design: Issue #9034 (requires), Issue #10333 (env_passthrough, bin).
"""
from __future__ import annotations

import re
import shutil
from collections.abc import Collection

from mltgnt.config import get_skill_config
from mltgnt.env import env_is_set
from mltgnt.skill.models import SkillMeta

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BIN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")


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


def parse_bin_frontmatter(raw: object) -> tuple[str, ...]:
    """Parse frontmatter ``bin``; ``None`` and ``[]`` become ``()``."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(
            f"bin must be a list of executable names on PATH: {raw!r}"
        )
    seen: set[str] = set()
    result: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item or not _BIN_NAME_RE.match(item):
            raise ValueError(
                f"bin must be a list of executable names on PATH: {raw!r}"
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
    """Return declared dependencies that are not satisfied before a scheduled run.

    Order: ``requires``, then ``env_passthrough``, then ``bin``. The capability
    provider is not called when ``meta.requires`` is empty. Exceptions from the
    provider propagate.
    """
    missing: list[str] = []
    if meta.requires:
        provider = get_skill_config().provided_capabilities
        if provider is None:
            missing.extend(meta.requires)
        else:
            cap_missing = missing_requires(
                {meta.name: meta}, provided=provider()
            ).get(meta.name, [])
            missing.extend(cap_missing)
    for name in meta.env_passthrough:
        if not env_is_set(name):
            missing.append(f"env:{name}")
    for name in meta.bin:
        if shutil.which(name) is None:
            missing.append(f"bin:{name}")
    return missing


def requires_skip_message(skill_name: str, missing: list[str]) -> str | None:
    """Format the notification text when a scheduled skill is skipped."""
    config = get_skill_config()
    if not config.notify_requires_skip:
        return None
    custom = config.requires_skip_message
    if custom is not None:
        return custom(skill_name, missing)
    joined = ", ".join(missing)
    return f"Skipped skill '{skill_name}': missing: {joined}"

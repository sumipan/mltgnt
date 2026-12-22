"""
mltgnt.skill.commands — SKILL.md commands frontmatter parse and argv resolution.

Design: Issue #10078 W4 (Issue #10103)
"""
from __future__ import annotations

import re
from collections.abc import Collection, Mapping

from mltgnt.skill.declarations import parse_run_frontmatter, resolve_run_argv
from mltgnt.skill.models import SkillCommand, SkillMeta

_COMMAND_NAME_RE = re.compile(r"^[a-z][a-z0-9-]*$")
_ALLOWED_COMMAND_KEYS = frozenset({"name", "run", "subcommands"})


def parse_command_item(item: object) -> SkillCommand:
    """Parse one frontmatter commands[] entry; raises ValueError on invalid shape."""
    if not isinstance(item, dict):
        raise ValueError(f"command entry must be a mapping: {item!r}")
    unknown = set(item) - _ALLOWED_COMMAND_KEYS
    if unknown:
        raise ValueError(f"unknown command keys {sorted(unknown)!r}")

    name = item.get("name")
    if not isinstance(name, str) or not _COMMAND_NAME_RE.match(name):
        raise ValueError(
            f"command name must match ^[a-z][a-z0-9-]*$: {name!r}"
        )

    run = parse_run_frontmatter(item.get("run"))

    if "subcommands" not in item:
        subcommands: tuple[str, ...] = ()
    else:
        sub_raw = item["subcommands"]
        if not isinstance(sub_raw, list) or not sub_raw:
            raise ValueError(
                f"command subcommands must be a non-empty list of strings: "
                f"{sub_raw!r}"
            )
        if not all(isinstance(x, str) and x for x in sub_raw):
            raise ValueError(
                f"command subcommands must be a non-empty list of strings: "
                f"{sub_raw!r}"
            )
        subcommands = tuple(sub_raw)

    return SkillCommand(name=name, run=run, subcommands=subcommands)


def parse_commands_frontmatter(raw: object) -> list[SkillCommand]:
    """Parse frontmatter commands key; raises ValueError on invalid shape."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"commands field must be a list: {raw!r}")
    seen: set[str] = set()
    result: list[SkillCommand] = []
    for item in raw:
        cmd = parse_command_item(item)
        if cmd.name in seen:
            raise ValueError(f"duplicate command name in skill: {cmd.name!r}")
        seen.add(cmd.name)
        result.append(cmd)
    return result


def command_argvs(
    skills: Mapping[str, SkillMeta],
    *,
    persona_skills: Collection[str] | None = None,
) -> dict[str, tuple[tuple[str, ...], ...]]:
    """Resolve declared command argv lists for the given skill set.

    When *persona_skills* is set, only skills with those names are included.
    Path-like ``run`` elements are resolved under each skill's directory.
    Each command name maps to one or more argv tuples (one per subcommand, when set).
    """
    ordered: list[str] = []
    by_name: dict[str, list[tuple[str, ...]]] = {}

    for skill_name, meta in skills.items():
        if persona_skills is not None and skill_name not in persona_skills:
            continue
        skill_dir = meta.path.parent
        for cmd in meta.commands:
            resolved_base = tuple(resolve_run_argv(cmd.run, skill_dir))
            if cmd.subcommands:
                variants = [resolved_base + (sub,) for sub in cmd.subcommands]
            else:
                variants = [resolved_base]
            if cmd.name not in by_name:
                ordered.append(cmd.name)
                by_name[cmd.name] = variants
            else:
                by_name[cmd.name].extend(variants)

    return {name: tuple(by_name[name]) for name in ordered}

"""Assemble persona job permissions from host skills (Issue #10078 W3)."""
from __future__ import annotations

from collections.abc import Collection, Mapping

from ghdag.llm import ENGINE_SPECS, Permission, supports_capability

from mltgnt.config import get_host_roots, get_skill_config
from mltgnt.exceptions import MltgntError
from mltgnt.skill.commands import command_argvs
from mltgnt.skill.models import SkillMeta
from mltgnt.skill.requires import missing_requires

__all__ = [
    "assemble_job_permission_if_roots",
    "persona_permission",
    "uses_command_tools",
]

# Tools that are always allowed, whatever the persona's skills. The skill list is
# not a sandbox: ``find`` (``-exec``), ``git`` (aliases, hooks) and ``rm`` can run
# programs or delete files that no skill declared.
_DEFAULT_FILE_TOOLS: tuple[str, ...] = (
    "Read",
    "Edit",
    "Write",
    "Glob",
    "Grep",
    "LS",
    "Skill",
    "Bash(ls:*)",
    "Bash(cat:*)",
    "Bash(head:*)",
    "Bash(tail:*)",
    "Bash(wc:*)",
    "Bash(find:*)",
    "Bash(grep:*)",
    "Bash(date:*)",
    "Bash(mkdir:*)",
    "Bash(touch:*)",
    "Bash(cp:*)",
    "Bash(mv:*)",
    "Bash(rm:*)",
    "Bash(rmdir:*)",
    "Bash(git:*)",
)

_DISALLOWED_TOOLS: tuple[str, ...] = (
    "Task",
    "Agent",
    "WebFetch",
    "WebSearch",
    "NotebookEdit",
)


def _argv_bash_tool(argv: tuple[str, ...]) -> str:
    return f"Bash({' '.join(argv)}:*)"


def _skills_for_persona(
    skills: Mapping[str, SkillMeta],
    persona_skills: Collection[str] | None,
) -> dict[str, SkillMeta]:
    if persona_skills is None:
        return dict(skills)
    return {
        name: meta for name, meta in skills.items() if name in persona_skills
    }


def _capability_mcp_tools(
    skills: Mapping[str, SkillMeta],
    persona_skills: Collection[str] | None,
) -> tuple[str, ...]:
    cfg = get_skill_config()
    capability_tools = cfg.capability_tools
    if not capability_tools:
        return ()
    targeted = _skills_for_persona(skills, persona_skills)
    provided = frozenset(capability_tools.keys()) | frozenset(cfg.named_commands.keys())
    unmapped = missing_requires(targeted, provided=provided)
    if unmapped:
        parts = [
            f"{skill} missing {', '.join(missing)}"
            for skill, missing in unmapped.items()
        ]
        raise MltgntError(
            "persona permission capability_tools map does not cover skill requires: "
            + "; ".join(parts),
            code="PERMISSION_CAPABILITY_UNMAPPED",
        )
    seen: set[str] = set()
    ordered: list[str] = []
    for meta in targeted.values():
        for req in meta.requires:
            for tool in capability_tools.get(req, ()):
                if tool not in seen:
                    seen.add(tool)
                    ordered.append(tool)
    return tuple(ordered)


def _command_bash_tools(
    skills: Mapping[str, SkillMeta],
    persona_skills: Collection[str] | None,
) -> tuple[str, ...]:
    patterns: list[str] = []
    for _name, variants in command_argvs(skills, persona_skills=persona_skills).items():
        for argv in variants:
            patterns.append(_argv_bash_tool(argv))
    return tuple(patterns)


def _engine_supports_assembled_permission(engine: str) -> bool:
    spec = ENGINE_SPECS.get(engine)
    if spec is None:
        return False
    if "allowed_tools" in spec.ignored_permission_attrs:
        return False
    return supports_capability(engine, "allowed_tools")


def uses_command_tools(engine: str) -> bool:
    """True when assembled permissions are unsupported but the engine is known."""
    if engine not in ENGINE_SPECS:
        return False
    return not _engine_supports_assembled_permission(engine)


def persona_permission(
    engine: str,
    skills: Mapping[str, SkillMeta],
    persona_skills: Collection[str] | None,
) -> Permission:
    """Build claude-style tool allow/deny lists from skill command declarations.

    Use this when the application passes its own ``skills`` and always wants a
    permission. It does not read host roots. Raises ``MltgntError`` with code
    ``PERMISSION_ENGINE_UNSUPPORTED`` for an engine without assembled-permission
    support.

    ``persona_skills=None`` means all skills; an empty collection means no skill
    commands and no capability tools.
    """
    if not _engine_supports_assembled_permission(engine):
        raise MltgntError(
            f"engine {engine!r} does not support assembled persona permissions",
            code="PERMISSION_ENGINE_UNSUPPORTED",
        )
    command_tools = _command_bash_tools(skills, persona_skills)
    connector_tools = _capability_mcp_tools(skills, persona_skills)
    return Permission(
        permission_mode="default",
        allowed_tools=_DEFAULT_FILE_TOOLS + command_tools + connector_tools,
        disallowed_tools=_DISALLOWED_TOOLS,
    )


def assemble_job_permission_if_roots(
    engine: str,
    skills: Mapping[str, SkillMeta],
    persona_skills: Collection[str] | None,
) -> Permission | None:
    """Return assembled permission when host roots are configured; else ``None``.

    Use this for the same behavior as mltgnt's own chat turns and scheduled skill
    jobs: no permission without host roots. With host roots set, it returns
    ``persona_permission(engine, skills, persona_skills)``, so the same rules and
    the same ``PERMISSION_ENGINE_UNSUPPORTED`` error apply. ``persona_skills=None``
    means all skills; an empty collection means no skill commands and no
    capability tools.
    """
    if get_host_roots() is None:
        return None
    return persona_permission(engine, skills, persona_skills)

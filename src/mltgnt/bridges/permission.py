"""Assemble persona job permissions from host skills (Issue #10078 W3)."""
from __future__ import annotations

from collections.abc import Collection, Mapping

from ghdag.core.engine_spec import ENGINE_SPECS
from ghdag.llm import Permission, supports_capability

from mltgnt.config import get_host_roots
from mltgnt.exceptions import MltgntError
from mltgnt.skill.commands import command_argvs
from mltgnt.skill.models import SkillMeta

# wsl-host ``host/web.py`` ``_NOTES_BASE_ALLOWED_TOOLS`` (file ops only; no connectors).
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
    "Bash(office-read:*)",
    "Bash(office-write:*)",
    "Bash(browse:*)",
    "Bash(chat-log:*)",
    "Bash(task:*)",
    "Bash(tasksmith:*)",
    "Bash(memory:*)",
    "Bash(commit-note:*)",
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


def persona_permission(
    engine: str,
    skills: Mapping[str, SkillMeta],
    persona_skills: Collection[str] | None,
) -> Permission:
    """Build claude-style tool allow/deny lists from skill command declarations."""
    if not _engine_supports_assembled_permission(engine):
        raise MltgntError(
            f"engine {engine!r} does not support assembled persona permissions",
            code="PERMISSION_ENGINE_UNSUPPORTED",
        )
    command_tools = _command_bash_tools(skills, persona_skills)
    return Permission(
        permission_mode="default",
        allowed_tools=_DEFAULT_FILE_TOOLS + command_tools,
        disallowed_tools=_DISALLOWED_TOOLS,
    )


def assemble_job_permission_if_roots(
    engine: str,
    skills: Mapping[str, SkillMeta],
    persona_skills: Collection[str] | None,
) -> Permission | None:
    """Return assembled permission when host roots are configured; else ``None``."""
    if get_host_roots() is None:
        return None
    return persona_permission(engine, skills, persona_skills)

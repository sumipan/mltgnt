"""
mltgnt.skill.runner — variable substitution and prompt composition.

Design: Issue #124 §6.4
"""
from __future__ import annotations

import re
from copy import deepcopy
from typing import Protocol, cast

from mltgnt.config import get_host_roots, get_skill_config
from mltgnt.env import read_env
from mltgnt.exceptions import ConfigError
from mltgnt.interfaces.persona import PersonaProtocol
from mltgnt.interfaces.types import ChatInput, Message
from mltgnt.skill.models import SkillFile, SkillRunResult

_VAR_PATTERN = re.compile(r"\$(\d+|\w+)")

PERSONA_WEIGHT_LIGHT = "light"


class _LightFormatPersona(Protocol):
    def format_prompt(self, instruction: str, *, light_only: bool = ...) -> str: ...


def has_arguments_placeholder(body: str) -> bool:
    """Return True when *body* contains a ``$ARGUMENTS`` substitution token."""
    return any(match.group(1) == "ARGUMENTS" for match in _VAR_PATTERN.finditer(body))


def has_any_arguments_placeholder(body: str) -> bool:
    """Return True when *body* contains ``$ARGUMENTS`` or a positional ``$N`` token."""
    return any(
        match.group(1) == "ARGUMENTS" or match.group(1).isdigit()
        for match in _VAR_PATTERN.finditer(body)
    )


def _substitute(
    body: str,
    arguments: str,
    persona_name: str,
    skill_dir: str,
    passthrough_env: tuple[str, ...] = (),
) -> str:
    """Substitute variables in the skill body.

    Keys listed in ``passthrough_env`` are replaced with their environment value
    (empty when unset); built-in keys take precedence. ``$REPO_ROOT`` comes from
    ``HostRoots.host`` (empty when host roots are not set). Unknown keys are left as is.
    """
    args = arguments.split(" ") if arguments else []
    roots = get_host_roots()

    if (
        roots is None
        and any(m.group(1) == "REPO_ROOT" for m in _VAR_PATTERN.finditer(body))
        and read_env("REPO_ROOT").strip()
    ):
        raise ConfigError(
            "REPO_ROOT is no longer read",
            code="ENV_REMOVED",
            hint=(
                "call mltgnt.config.set_host_roots(HostRoots(notes=..., host=...)) "
                "at startup; $REPO_ROOT is replaced with HostRoots.host"
            ),
        )

    def replacer(m: re.Match) -> str:
        key = m.group(1)
        if key == "ARGUMENTS":
            return arguments
        if key == "PERSONA":
            return persona_name
        if key == "SKILL_DIR":
            return skill_dir
        if key == "REPO_ROOT":
            return str(roots.host) if roots is not None else ""
        if key.isdigit():
            idx = int(key)
            return args[idx] if idx < len(args) else ""
        if key in passthrough_env:
            return read_env(key)
        return m.group(0)

    return _VAR_PATTERN.sub(replacer, body)


def upstream_section(output: str, step_id: str = "") -> str:
    """Return the order section that hands an upstream output to the next skill."""
    source = f" ({step_id})" if step_id else ""
    return f"\n\n## Upstream output{source}\n\n{output}"


def arguments_section(arguments: str) -> str:
    """Return the order section that hands job arguments to a placeholder-free skill."""
    return f"\n\n## Arguments\n\n{arguments}"


def run(
    skill: SkillFile,
    persona: PersonaProtocol | None,
    arguments: str,
    chat_input: ChatInput,
    extra_context: str | None = None,
    *,
    persona_weight: str | None = None,
) -> SkillRunResult:
    """
    Substitute skill-body variables and compose with persona instructions into SkillRunResult.

    Returns:
        SkillRunResult (chat_input / expected_markers / skill_io).
        chat_input.model: prefer skill.meta.model; else inherit chat_input.model
        chat_input.messages: system prompt (persona + skill body) + original user message
    """
    skill_dir = str(skill.meta.path.parent.resolve())
    persona_name = persona.name if persona is not None else ""
    body_substituted = _substitute(
        skill.body,
        arguments,
        persona_name,
        skill_dir,
        passthrough_env=get_skill_config().passthrough_env,
    )

    if extra_context is not None:
        body_substituted = body_substituted + "\n\n## Context\n\n" + extra_context

    if persona is None:
        system_content = body_substituted
    elif persona_weight is not None and persona_weight != PERSONA_WEIGHT_LIGHT:
        raise ValueError(
            f"persona_weight must be {PERSONA_WEIGHT_LIGHT!r} or None (got {persona_weight!r})"
        )
    elif persona_weight == PERSONA_WEIGHT_LIGHT:
        system_content = cast(_LightFormatPersona, persona).format_prompt(
            body_substituted, light_only=True
        )
    else:
        system_content = persona.format_prompt(body_substituted)
    system_message: Message = {"role": "system", "content": system_content}

    # Keep only non-system messages from the original input
    user_messages = [msg for msg in chat_input.messages if msg["role"] != "system"]
    new_messages: list[Message] = [system_message] + user_messages

    new_input = deepcopy(chat_input)
    new_input.messages = new_messages
    new_input.model = skill.meta.model if skill.meta.model is not None else chat_input.model

    expected_markers = (
        list(skill.meta.produces.status_markers)
        if skill.meta.produces
        else []
    )
    return SkillRunResult(
        chat_input=new_input,
        expected_markers=expected_markers,
        skill_io=skill.meta.skill_io,
        produces=skill.meta.produces,
    )

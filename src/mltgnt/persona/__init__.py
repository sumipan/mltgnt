"""mltgnt.persona — persona management module

Public API:
    load_persona(name, *, persona_dir) -> Persona
    list_personas(persona_dir, exclude_stems=None) -> list[str]
    run_persona_prompt(persona_name, prompt, persona_dir, ..) -> str
    PersonaValidationError (exception class)
"""

from __future__ import annotations

from pathlib import Path

from mltgnt.config import PersonaConfig
from mltgnt.exceptions import MltgntError
from mltgnt.persona.loader import Persona, load
from mltgnt.persona.registry import list_personas, resolve_with_alias
from mltgnt.persona.runner import run_persona_prompt

__all__ = [
    "Persona",
    "PersonaValidationError",
    "list_personas",
    "load_persona",
    "run_persona_prompt",
]


class PersonaValidationError(MltgntError):
    """Raised when a persona definition is invalid."""

    code = "PERSONA_INVALID"


def load_persona(
    name: str,
    *,
    persona_dir: Path | None = None,
    config: PersonaConfig | None = None,
) -> Persona:
    """Load a persona by name or alias.

    Args:
        name: Persona name or alias
        persona_dir: Persona file directory (default: ./agents/)
        config: Persona load settings (defaults when omitted)

    Returns:
        Persona dataclass

    Raises:
        FileNotFoundError: Persona not found
        PersonaValidationError: Invalid frontmatter
        PersonaValidationError: Unknown frontmatter keys (code ``PERSONA_UNKNOWN_KEY``)
    """
    pdir = persona_dir if persona_dir is not None else Path("agents")
    path = resolve_with_alias(name, pdir)
    return load(path, config=config)

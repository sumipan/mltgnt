"""mltgnt.persona — persona management module

Public API:
    load_persona(name, *, persona_dir) -> Persona
    list_personas(persona_dir, exclude_stems=None) -> list[str]
    run_persona_prompt(persona_name, prompt, persona_dir, ..) -> str
    check_persona_fence(persona_dir, ledger, code_paths, *, ledger_ref=None, code_refs=None) -> list[str]
    PersonaValidationError (exception class)
"""

from __future__ import annotations

from pathlib import Path

from mltgnt.config import PersonaConfig
from mltgnt.exceptions import MltgntError
from mltgnt.persona._fence import check_persona_fence
from mltgnt.persona.loader import Persona, load
from mltgnt.persona.registry import list_personas, resolve_with_alias
from mltgnt.persona.runner import run_persona_prompt

__all__ = [
    "Persona",
    "PersonaValidationError",
    "check_persona_fence",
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
        PersonaNotFoundError: Persona not found (a FileNotFoundError subclass, code ``PERSONA_NOT_FOUND``)
        PersonaValidationError: Invalid frontmatter
        PersonaValidationError: Unknown frontmatter keys (code ``PERSONA_UNKNOWN_KEY``)
    """
    pdir = persona_dir if persona_dir is not None else Path("agents")
    path = resolve_with_alias(name, pdir)
    return load(path, config=config)

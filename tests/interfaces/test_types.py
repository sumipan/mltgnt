"""Tests for interfaces/types.py — L1 DTO Protocol conformance (issue-1106)."""
from __future__ import annotations

from mltgnt.interfaces.types import Message, PersonaFMBase


# ---------------------------------------------------------------------------
# PersonaFMBase Protocol
# ---------------------------------------------------------------------------


class _ConformsPersonaFMBase:
    """Minimal implementation of PersonaFMBase."""

    name: str = "test-persona"


class _MissingName:
    """No name attribute — does not satisfy Protocol."""

    pass


def test_persona_fm_base_conforming() -> None:
    """Objects with name: str satisfy PersonaFMBase."""
    assert isinstance(_ConformsPersonaFMBase(), PersonaFMBase)


def test_persona_fm_base_missing_name_fails() -> None:
    """Objects without name do not satisfy PersonaFMBase."""
    assert not isinstance(_MissingName(), PersonaFMBase)


def test_real_persona_fm_conforms() -> None:
    """persona.schema.PersonaFM satisfies PersonaFMBase (structural subtyping)."""
    from mltgnt.persona.schema import PersonaFM

    fm = PersonaFM(name="real-persona")
    assert isinstance(fm, PersonaFMBase)


# ---------------------------------------------------------------------------
# Message TypedDict
# ---------------------------------------------------------------------------


def test_message_typed_dict_structure() -> None:
    """Message TypedDict has role / content keys."""
    msg: Message = {"role": "user", "content": "hello"}
    assert msg["role"] == "user"
    assert msg["content"] == "hello"

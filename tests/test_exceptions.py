"""tests/test_exceptions.py — exception hierarchy unit tests (Issue #1252 AC-2)."""
from __future__ import annotations

import builtins

import pytest

from mltgnt.bridges.ghdag_bridge import SkillIOTypeError
from mltgnt.exceptions import ConfigError, DependencyError, MltgntError
from mltgnt.memory.compaction import LlmCallError
from mltgnt.memory.reflection import ReflectionParseError
from mltgnt.persona import PersonaValidationError
from mltgnt.skill.declarations import DeclarationError
from mltgnt.skill.models import SkillLoadError


def test_exception_hierarchy() -> None:
    assert issubclass(ConfigError, MltgntError)
    assert issubclass(DependencyError, MltgntError)
    assert issubclass(MltgntError, Exception)


def test_mltgnt_error_code_and_hint_contract() -> None:
    """AC-1 — default code, optional overrides, and stable str(exc)."""
    exc = MltgntError("x")
    assert exc.code == "MLTGNT_ERROR"
    assert exc.hint is None
    assert str(exc) == "x"

    overridden = MltgntError("msg", code="A_B", hint="do y")
    assert overridden.code == "A_B"
    assert overridden.hint == "do y"
    assert MltgntError.code == "MLTGNT_ERROR"
    assert MltgntError("x").code == "MLTGNT_ERROR"


@pytest.mark.parametrize(
    ("cls", "legacy_base"),
    [
        (PersonaValidationError, builtins.Exception),
        (SkillLoadError, builtins.Exception),
        (DeclarationError, ValueError),
        (SkillIOTypeError, TypeError),
        (LlmCallError, RuntimeError),
        (ReflectionParseError, ValueError),
    ],
)
def test_public_errors_subclass_mltgnt_and_legacy_base(
    cls: type[BaseException],
    legacy_base: type[BaseException],
) -> None:
    """AC-2 — integrated hierarchy preserves legacy except clauses."""
    assert issubclass(cls, MltgntError)
    assert issubclass(cls, legacy_base)
    try:
        if cls is DeclarationError:
            raise cls(["reason one"])
        raise cls("probe")
    except legacy_base:
        pass
    except MltgntError:
        pytest.fail(f"{cls.__name__} was not caught as {legacy_base.__name__}")

"""Tests that VALID_ENGINES only names engines known to ghdag."""
from ghdag.llm import ENGINE_SPECS
from mltgnt.persona.schema import VALID_ENGINES


def test_valid_engines_are_known_to_ghdag() -> None:
    unknown = VALID_ENGINES - (frozenset(ENGINE_SPECS) - {"shell"})
    assert unknown == frozenset()

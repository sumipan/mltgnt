"""tests/test_skill/test_requires.py — missing_requires (Issue #9034)."""
from __future__ import annotations

from pathlib import Path

from mltgnt.skill.models import SkillMeta
from mltgnt.skill.requires import missing_requires


def _meta(name: str, requires: list[str]) -> SkillMeta:
    return SkillMeta(
        name=name,
        description="d",
        argument_hint="",
        model=None,
        path=Path(f"/fake/{name}/SKILL.md"),
        requires=requires,
    )


def test_missing_requires_returns_only_missing_in_order() -> None:
    """AC-4: report missing names per skill in requires order."""
    skills = {
        "a": _meta("a", ["slack", "gmail", "drive"]),
        "b": _meta("b", ["slack"]),
        "c": _meta("c", []),
    }
    assert missing_requires(skills, provided={"slack"}) == {
        "a": ["gmail", "drive"],
    }


def test_missing_requires_all_provided_returns_empty() -> None:
    """AC-5: no missing entries when every require is provided."""
    skills = {
        "a": _meta("a", ["slack", "gmail"]),
        "b": _meta("b", ["slack"]),
    }
    assert missing_requires(skills, provided={"slack", "gmail"}) == {}

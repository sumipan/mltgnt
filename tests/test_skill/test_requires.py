"""tests/test_skill/test_requires.py — missing_requires (Issue #9034)."""
from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.config import SkillConfig, set_skill_config
from mltgnt.skill.models import SkillMeta
from mltgnt.skill.requires import missing_requires, requires_skip_message, unmet_requires


@pytest.fixture(autouse=True)
def _reset_skill_config() -> None:
    saved = SkillConfig()
    yield
    set_skill_config(saved)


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


def test_unmet_requires_does_not_call_provider_for_empty_requires() -> None:
    provider_calls: list[int] = []

    def provider() -> frozenset[str]:
        provider_calls.append(1)
        raise AssertionError("provider must not be called when requires is empty")

    set_skill_config(SkillConfig(provided_capabilities=provider))
    meta = _meta("empty", [])
    assert unmet_requires(meta) == []
    assert provider_calls == []

    set_skill_config(SkillConfig())
    meta_needs = _meta("needs", ["cap-b"])
    assert unmet_requires(meta_needs) == []


def test_requires_skip_message_default_and_override() -> None:
    msg = requires_skip_message("skill-s", ["cap-b"])
    assert "skill-s" in msg
    assert "cap-b" in msg

    def custom(skill_name: str, missing: list[str]) -> str:
        return f"custom:{skill_name}:{missing[0]}"

    set_skill_config(SkillConfig(requires_skip_message=custom))
    assert requires_skip_message("skill-s", ["cap-b"]) == "custom:skill-s:cap-b"


def test_requires_skip_message_returns_none_from_host() -> None:
    """Issue #10302: host formatter may return None to suppress posting."""
    set_skill_config(SkillConfig(requires_skip_message=lambda _n, _m: None))
    assert requires_skip_message("skill-s", ["cap-b"]) is None

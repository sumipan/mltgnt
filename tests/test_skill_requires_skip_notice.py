from __future__ import annotations

import pytest

from mltgnt.config import SkillConfig, get_skill_config, set_skill_config
from mltgnt.skill.requires import requires_skip_message


@pytest.fixture(autouse=True)
def _restore_skill_config():
    previous = get_skill_config()
    yield
    set_skill_config(previous)


def test_default_notice_text():
    set_skill_config(SkillConfig())
    assert (
        requires_skip_message("s", ["cap", "env:X"])
        == "Skipped skill 's': missing: cap, env:X"
    )


def test_notice_off_returns_none():
    set_skill_config(SkillConfig(notify_requires_skip=False))
    assert requires_skip_message("s", ["cap"]) is None

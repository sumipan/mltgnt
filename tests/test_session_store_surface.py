"""The removed resume-check injection point must not reappear."""
from __future__ import annotations

import pytest

from mltgnt.conversation import session_store


@pytest.mark.parametrize("name", ["configure_resume_check", "_resume_check", "_ResumeCheck"])
def test_removed_names_absent(name: str) -> None:
    assert not hasattr(session_store, name)


def test_not_in_all() -> None:
    assert "configure_resume_check" not in session_store.__all__

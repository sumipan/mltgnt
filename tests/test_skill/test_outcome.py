"""Tests for Outcome validation (Issue #9705)."""
from __future__ import annotations

import pytest

from mltgnt.skill.outcome import Outcome


def test_outcome_validation_rejects_invalid_shapes() -> None:
    """Issue #9705 AC1."""
    Outcome.failed("X")
    with pytest.raises(ValueError):
        Outcome.failed("x")
    with pytest.raises(ValueError):
        Outcome(outcome="failed", code="X", body="a")
    with pytest.raises(ValueError):
        Outcome(outcome="ok", code="X")
    with pytest.raises(ValueError):
        Outcome(outcome="done")

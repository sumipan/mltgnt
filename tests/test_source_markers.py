"""Tests for mltgnt._source_markers (Issue #8825)."""
from __future__ import annotations

import logging

import pytest

from mltgnt._source_markers import strip_leading_source_marker


@pytest.mark.parametrize(
    "text,expected",
    [
        ("[[source]]\nbody", "body"),
        ("[source]\n\nbody", "body"),
        ("\n[[source-1]]\n\nbody", "body"),
    ],
)
def test_strip_leading_source_marker_removes_supported_markers(
    text: str,
    expected: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Issue #8825 AC-1: known leading markers are removed with one DEBUG log each."""
    with caplog.at_level(logging.DEBUG, logger="mltgnt._source_markers"):
        assert strip_leading_source_marker(text) == expected
    assert any("removed leading source marker" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    "text",
    [
        "[Important] body",
        "body [[source]]",
        "[[Source]] body",
        "[[source]\nbody",
        "[[[source]]]\nbody",
    ],
)
def test_strip_leading_source_marker_preserves_non_markers(text: str) -> None:
    """Issue #8825 AC-2: non-marker or invalid marker shapes are left unchanged."""
    assert strip_leading_source_marker(text) == text

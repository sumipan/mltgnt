"""Tests for mltgnt.routing.triage — extract_triage_section / prepare_profile_for_triage."""
from __future__ import annotations

import logging


from mltgnt.routing.triage import (
    TRIAGE_PROFILE_MAX_CHARS,
    extract_triage_section,
    prepare_profile_for_triage,
)

logger = logging.getLogger(__name__)


def test_extract_triage_section_v2():
    """Returns the body of the lightweight triage section (product header is Japanese)."""
    md = "## Light\ncontent"
    result = extract_triage_section(md)
    assert result == "content"


def test_extract_triage_section_v1_fallback():
    """Falls back to the v1 triage section when the v2 lightweight header is absent."""
    md = "## Triage\n\ntriage content\n\n## Other\n\ncontent"
    result = extract_triage_section(md)
    assert result is not None
    assert "triage content" in result


def test_extract_triage_section_none_when_missing():
    """Returns None when no triage section is present."""
    md = "## Basic information\ncontent only"
    assert extract_triage_section(md) is None


def test_extract_triage_section_v2_wins_over_v1():
    """v2 lightweight section wins when both v1 and v2 triage headers exist."""
    md = (
        "## Light\n\nv2content\n\n"
        "## Triage\n\nv1content"
    )
    result = extract_triage_section(md)
    assert result is not None
    assert "v2content" in result
    assert "v1content" not in result


# ---------------------------------------------------------------------------
# prepare_profile_for_triage
# ---------------------------------------------------------------------------


def test_prepare_profile_empty_string_returns_none():
    triage_logger = logging.getLogger("tests.routing_triage.empty")
    assert prepare_profile_for_triage("", triage_logger) is None


def test_prepare_profile_none_returns_none():
    triage_logger = logging.getLogger("tests.routing_triage.none")
    assert prepare_profile_for_triage(None, triage_logger) is None


def test_prepare_profile_truncates_long_text():
    """TRIAGE_PROFILE_MAX_CHARS Strings over the limit are truncated with a suffix."""
    triage_logger = logging.getLogger("tests.routing_triage.truncate")
    long_text = "a" * (TRIAGE_PROFILE_MAX_CHARS + 100)
    result = prepare_profile_for_triage(long_text, triage_logger)
    assert result is not None
    assert len(result) > TRIAGE_PROFILE_MAX_CHARS  # including truncation suffix
    assert "truncated" in result


def test_prepare_profile_short_text_not_truncated():
    """TRIAGE_PROFILE_MAX_CHARS You can check the string within the same time."""
    triage_logger = logging.getLogger("tests.routing_triage.short")
    text = "Short text"
    result = prepare_profile_for_triage(text, triage_logger)
    assert result is not None
    assert "truncated" not in result

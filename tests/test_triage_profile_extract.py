"""Tests for mltgnt.routing.triage section extraction and profile preparation."""

from __future__ import annotations

import dataclasses
import logging

from mltgnt.config.language import get_language_pack
from mltgnt.routing.triage import (
    TRIAGE_PROFILE_MAX_CHARS,
    extract_triage_section,
    prepare_profile_for_triage,
)

LOGGER_NAME = "test.triage.profile"


def _pack(aliases):
    return dataclasses.replace(get_language_pack(), persona_section_aliases=aliases)


def test_light_section_extracted_until_next_heading():
    md = "# Name\n\n## Light\n\nshort text\nline two\n\n## Heavy\nlong\n"
    assert extract_triage_section(md, pack=_pack({})) == "short text\nline two"


def test_light_section_runs_to_end_of_text():
    assert extract_triage_section("## Light\nonly\n\n", pack=_pack({})) == "only"


def test_light_preferred_over_triage():
    md = "## Triage\nold\n\n## Light\nnew\n"
    assert extract_triage_section(md, pack=_pack({})) == "new"


def test_triage_fallback():
    md = "## Other\nx\n\n## Triage\nlegacy v1\n\n## Tail\ny\n"
    assert extract_triage_section(md, pack=_pack({})) == "legacy v1"


def test_legacy_heading_via_pack():
    md = "## OldLight\nlegacy body\n\n## Next\nz\n"
    assert extract_triage_section(md, pack=_pack({"OldLight": "Light"})) == "legacy body"


def test_legacy_light_alias_preferred_over_triage_alias():
    md = "## OldTriage\nt\n\n## OldLight\nl\n"
    pack = _pack({"OldTriage": "Triage", "OldLight": "Light"})
    assert extract_triage_section(md, pack=pack) == "l"


def test_legacy_triage_alias():
    pack = _pack({"OldTriage": "Triage"})
    assert extract_triage_section("## OldTriage\nt\n", pack=pack) == "t"


def test_alias_to_other_canonical_ignored():
    pack = _pack({"OldHeavy": "Heavy"})
    assert extract_triage_section("## OldHeavy\nh\n", pack=pack) is None


def test_empty_section_returns_none():
    assert extract_triage_section("## Light\n\n\n## Heavy\nx\n", pack=_pack({})) is None
    assert extract_triage_section("## Light\n", pack=_pack({})) is None


def test_no_section_returns_none():
    assert extract_triage_section("# Title\n\n## Heavy\nx\n", pack=_pack({})) is None


def test_default_pack_used_without_pack_argument():
    assert extract_triage_section("## Light\nbody\n") == "body"


def _logger():
    return logging.getLogger(LOGGER_NAME)


def test_prepare_empty_inputs_return_none():
    assert prepare_profile_for_triage(None, _logger()) is None
    assert prepare_profile_for_triage("", _logger()) is None
    assert prepare_profile_for_triage("  \n\t ", _logger()) is None


def test_prepare_uses_triage_section(caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER_NAME)
    profile = "intro\n\n## Light\nsummary\n\n## Heavy\n" + "h" * 50
    assert prepare_profile_for_triage(profile, _logger()) == "summary"
    assert [r.levelno for r in caplog.records] == [logging.DEBUG]


def test_prepare_falls_back_to_full_profile():
    assert prepare_profile_for_triage("\n  plain profile  \n", _logger()) == "plain profile"


def test_prepare_truncates_and_warns(caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER_NAME)
    profile = "x" * (TRIAGE_PROFILE_MAX_CHARS + 100)
    out = prepare_profile_for_triage(profile, _logger())
    assert out.startswith("x" * TRIAGE_PROFILE_MAX_CHARS)
    assert len(out) < len(profile)
    assert len(out) > TRIAGE_PROFILE_MAX_CHARS
    assert [r.levelno for r in caplog.records] == [logging.WARNING]


def test_prepare_exact_limit_not_truncated(caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER_NAME)
    profile = "y" * TRIAGE_PROFILE_MAX_CHARS
    assert prepare_profile_for_triage(profile, _logger()) == profile
    assert [r.levelno for r in caplog.records] == [logging.DEBUG]

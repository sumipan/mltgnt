"""Tests for mltgnt.persona.extractor section parsing and mode extraction."""

from __future__ import annotations

import dataclasses
import logging

from mltgnt.config.language import get_language_pack
from mltgnt.persona.extractor import extract, parse_sections


def _pack(aliases):
    return dataclasses.replace(get_language_pack(), persona_section_aliases=aliases)


def test_parse_sections_empty():
    assert parse_sections("") == {}


def test_parse_sections_splits_and_strips():
    text = "## A \n\nalpha\nline\n\n##  B\nbeta\n"
    assert parse_sections(text) == {"A": "alpha\nline", "B": "beta"}


def test_parse_sections_drops_text_before_first_heading():
    text = "# Title\npreamble\n\n## A\nalpha\n"
    assert parse_sections(text) == {"A": "alpha"}


def test_parse_sections_without_h2_is_empty():
    assert parse_sections("# Title\njust text\n") == {}


def test_parse_sections_h3_stays_in_body():
    assert parse_sections("## A\n### sub\nx\n") == {"A": "### sub\nx"}


def test_light_prefers_light_over_background():
    s = {"Background": "bg", "Light": "li"}
    assert extract(s, "light", body="b", pack=_pack({})) == "li"


def test_light_background_fallback():
    assert extract({"Background": "bg"}, "light", body="b", pack=_pack({})) == "bg"


def test_light_legacy_alias_light_before_background():
    pack = _pack({"OldBg": "Background", "OldLight": "Light"})
    s = {"OldBg": "bg", "OldLight": "li"}
    assert extract(s, "light", pack=pack) == "li"


def test_light_legacy_alias_background():
    pack = _pack({"OldBg": "Background"})
    assert extract({"OldBg": "bg"}, "light", pack=pack) == "bg"


def test_light_default_body_prefix_with_warning(caplog):
    body = "z" * 600
    with caplog.at_level(logging.WARNING, logger="mltgnt.persona.extractor"):
        out = extract({"Heavy": "h"}, "light", body=body, name="tester", pack=_pack({}))
    assert out == body[:500]
    assert any(r.levelno == logging.WARNING and "tester" in r.getMessage() for r in caplog.records)


def test_heavy_prefers_heavy():
    assert extract({"Heavy": "hv", "Light": "li"}, "heavy", body="b", pack=_pack({})) == "hv"


def test_heavy_legacy_alias():
    pack = _pack({"OldHeavy": "Heavy"})
    assert extract({"OldHeavy": "hv"}, "heavy", body="b", pack=pack) == "hv"


def test_heavy_falls_back_to_body():
    assert extract({"Light": "li"}, "heavy", body="whole", pack=_pack({})) == "whole"


def test_unknown_mode_returns_heavy_when_present():
    assert extract({"Heavy": "hv", "Light": "li"}, "other", body="b", pack=_pack({})) == "hv"  # type: ignore[arg-type]


def test_unknown_mode_returns_body_otherwise():
    assert extract({"Light": "li"}, "other", body="whole", pack=_pack({})) == "whole"  # type: ignore[arg-type]


def test_extract_without_pack_uses_default():
    assert extract({"Light": "li"}, "light") == "li"

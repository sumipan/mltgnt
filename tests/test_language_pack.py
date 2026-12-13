"""LanguagePack locale keys for legacy persona headings and Phase 1 meta lines (#5040)."""

from __future__ import annotations

import dataclasses
import re
from dataclasses import replace
from pathlib import Path

import pytest

from mltgnt.config.language import EN, LanguagePack, is_approval, is_cancel_request

_DUMMY_ALIASES = {
    "LEGACY-LIGHT": "Light",
    "LEGACY-HEAVY": "Heavy",
    "LEGACY-TRIAGE": "Triage",
}


@pytest.fixture(autouse=True)
def _restore_language_pack() -> None:
    from mltgnt.config.language import get_language_pack, set_language_pack

    previous = get_language_pack()
    yield
    set_language_pack(previous)


def _install(**changes: object) -> LanguagePack:
    from mltgnt.config.language import EN, set_language_pack

    pack = dataclasses.replace(EN, **changes)
    set_language_pack(pack)
    return pack


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, re.Pattern):
        return [value.pattern]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (*_strings(k), *_strings(v))]
    if isinstance(value, (tuple, frozenset)):
        return [s for item in value for s in _strings(item)]
    return []


def test_is_cancel_request_detects_stop_running_work_at_text_start() -> None:
    """Issue #9947 AC2: stop-work requests match at normalized text start with word edges."""
    assert is_cancel_request("cancel")
    assert is_cancel_request("  STOP now")
    assert is_cancel_request("(stop) the job")
    assert not is_cancel_request("stopwatch")
    assert not is_cancel_request("please stop")
    assert not is_cancel_request("")
    pack = replace(EN, cancel_words=frozenset({"abort"}))
    assert is_cancel_request("Abort!", pack)
    assert not is_cancel_request("cancel", pack)


def test_is_approval_word_boundaries_and_cancel() -> None:
    assert is_approval("Approve, thanks")
    assert not is_approval("look at this")
    assert not is_approval("ok but cancel")
    pack = replace(EN, approval_words=frozenset({"go ahead"}))
    assert is_approval("Go  ahead.", pack)
    assert not is_approval("ok", pack)


def test_en_new_keys_are_empty() -> None:
    assert EN.persona_section_aliases == {}
    assert EN.phase1_meta_prefixes == ()
    assert EN.phase1_meta_markers == ()


def test_memory_heading_fields_default_and_replace() -> None:
    assert EN.memory_core_heading == "## Memory (core)"
    assert EN.memory_thread_tail_heading == "## Recent turns in this thread"
    assert EN.memory_recent_heading == "## Recent conversations (other threads)"
    replaced = dataclasses.replace(EN, memory_core_heading="CUSTOM CORE")
    assert replaced.memory_core_heading == "CUSTOM CORE"


def test_en_strings_are_ascii() -> None:
    for f in dataclasses.fields(EN):
        for text in _strings(getattr(EN, f.name)):
            assert text.isascii(), f"{f.name}: {text!r}"


def test_config_reads_aliases_from_current_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    from mltgnt.config import DEFAULT_WEIGHT_MAP, PersonaConfig

    _install(persona_section_aliases=dict(_DUMMY_ALIASES))

    assert DEFAULT_WEIGHT_MAP.get("LEGACY-LIGHT") == "light"
    assert PersonaConfig().section_aliases == _DUMMY_ALIASES


def test_extract_uses_pack_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    from mltgnt.persona.extractor import extract

    _install(persona_section_aliases={"LEGACY-LIGHT": "Light"})
    assert extract({"LEGACY-LIGHT": "light text"}, "light") == "light text"

    _install(persona_section_aliases={"LEGACY-HEAVY": "Heavy"})
    assert extract({"LEGACY-HEAVY": "heavy text"}, "heavy") == "heavy text"


def test_extract_triage_section_uses_pack_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    from mltgnt.routing.triage import extract_triage_section

    _install(persona_section_aliases={"LEGACY-TRIAGE": "Triage"})

    assert extract_triage_section("## LEGACY-TRIAGE\n\nbody\n\n## Other\n\nx") == "body"


def test_pack_argument_overrides_current_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    from mltgnt.persona.extractor import extract
    from mltgnt.routing.triage import extract_triage_section

    _install(persona_section_aliases={"OTHER": "Triage"})
    explicit = dataclasses.replace(EN, persona_section_aliases={"LEGACY-TRIAGE": "Triage"})

    assert extract_triage_section("## LEGACY-TRIAGE\n\nbody", pack=explicit) == "body"
    assert extract_triage_section("## LEGACY-TRIAGE\n\nbody") is None
    explicit_light = dataclasses.replace(EN, persona_section_aliases={"LEGACY-LIGHT": "Light"})
    assert extract({"LEGACY-LIGHT": "light text"}, "light", pack=explicit_light) == "light text"


def test_en_does_not_recognize_legacy_headings() -> None:
    from mltgnt.routing.triage import extract_triage_section

    assert extract_triage_section("## LEGACY-TRIAGE\n\nbody") is None
    assert extract_triage_section("## Light\n\nlight body") == "light body"
    assert extract_triage_section("## Triage\n\ntriage body") == "triage body"

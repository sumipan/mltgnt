"""Persona schema checks and ops.phrases loading."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from mltgnt.config.language import get_language_pack, set_language_pack
from mltgnt.persona import PersonaValidationError, load_persona
from mltgnt.persona import schema
from mltgnt.persona.phrases import load_persona_phrases
from mltgnt.persona.schema import REQUIRED_SECTIONS, parse_fm, unknown_keys_hint, validate_sections

FM = parse_fm({"persona": {"name": "zed"}}, file_stem="zed")


def _body(*skip: str, numbered: bool = False) -> str:
    heads = [s for s in REQUIRED_SECTIONS if s not in skip]
    return "\n".join(f"## {i + 1}. {h}\ntext\n" if numbered else f"## {h}\ntext\n" for i, h in enumerate(heads))


def test_validate_sections_complete_body_has_no_warnings() -> None:
    res = validate_sections(_body(), FM)
    assert res.ok and res.warnings == [] and res.errors == []


def test_validate_sections_names_each_missing_section() -> None:
    res = validate_sections("## Other\nx\n", FM)
    assert len(res.warnings) == len(REQUIRED_SECTIONS)
    for sec in REQUIRED_SECTIONS:
        assert any(sec in w for w in res.warnings)
    one = validate_sections(_body(REQUIRED_SECTIONS[1]), FM)
    assert len(one.warnings) == 1 and REQUIRED_SECTIONS[1] in one.warnings[0]


def test_validate_sections_accepts_numbered_headings() -> None:
    assert validate_sections(_body(numbered=True), FM).warnings == []


def test_validate_sections_accepts_alias_heading(monkeypatch: pytest.MonkeyPatch) -> None:
    original = get_language_pack()
    monkeypatch.setattr("mltgnt.config.language._current", original)
    target = REQUIRED_SECTIONS[0]
    body = _body(target) + "\n## Backstory\ntext\n"
    assert len(validate_sections(body, FM).warnings) == 1
    set_language_pack(dataclasses.replace(original, persona_section_aliases={"Backstory": target}))
    assert validate_sections(body, FM).warnings == []


def test_unknown_keys_hint_lists_only_affected_namespaces() -> None:
    hint = unknown_keys_hint(["persona.x"])
    assert hint == "Allowed: persona: " + ", ".join(sorted(schema._KNOWN_PERSONA_KEYS))
    full = unknown_keys_hint(["ops.slack.a", "zzz", "ops.b", "persona.c"])
    parts = full.split("; ")
    assert [p.split(":")[1].strip() for p in parts] == ["top-level", "persona", "ops", "ops.slack"]
    assert parts[3].endswith(", ".join(sorted(schema._KNOWN_OPS_SLACK_KEYS)))
    assert unknown_keys_hint([]) == ""


def test_load_persona_unknown_key_raises_with_hint(tmp_path: Path) -> None:
    (tmp_path / "zed.md").write_text("---\npersona:\n  name: zed\n  bogus: 1\n---\n## Tone\nx\n", encoding="utf-8")
    with pytest.raises(PersonaValidationError) as exc:
        load_persona("zed", persona_dir=tmp_path)
    assert exc.value.code == "PERSONA_UNKNOWN_KEY"
    assert exc.value.hint == unknown_keys_hint(["persona.bogus"])
    assert "persona.bogus" in str(exc.value)


def _write(tmp_path: Path, text: str, name: str = "zed") -> None:
    (tmp_path / f"{name}.md").write_text(text, encoding="utf-8")


def test_phrases_returns_string_entries_only(tmp_path: Path) -> None:
    _write(tmp_path, "---\nops:\n  phrases:\n    hi: hello\n    num: 3\n    blank: '  '\n    ok: fine\n---\nbody\n")
    assert load_persona_phrases("zed", persona_dir=tmp_path) == {"hi": "hello", "ok": "fine"}


def test_phrases_empty_for_blank_name_or_no_dir(tmp_path: Path) -> None:
    _write(tmp_path, "---\nops:\n  phrases:\n    hi: hello\n---\n")
    assert load_persona_phrases("", persona_dir=tmp_path) == {}
    assert load_persona_phrases("   ", persona_dir=tmp_path) == {}
    assert load_persona_phrases("zed", persona_dir=None) == {}
    assert load_persona_phrases("nobody", persona_dir=tmp_path) == {}


@pytest.mark.parametrize(
    "text",
    [
        "no frontmatter\n",
        "---\nops:\n  phrases:\n    a: b\n",
        "---\nops: [unclosed\n---\n",
        "---\n- a\n- b\n---\n",
        "---\nops: text\n---\n",
        "---\nops:\n  phrases: [a]\n---\n",
        "---\nops:\n  slack: {}\n---\n",
    ],
)
def test_phrases_empty_for_malformed_files(tmp_path: Path, text: str) -> None:
    _write(tmp_path, text)
    assert load_persona_phrases("zed", persona_dir=tmp_path) == {}


def test_parse_fm_non_string_top_key_is_unknown() -> None:
    from mltgnt.persona.schema import unknown_frontmatter_keys

    assert unknown_frontmatter_keys({"persona": {"name": "a"}, 1: "x"}) == ["1"]
    assert parse_fm({"persona": {"name": "a"}, 1: "x"}, file_stem="a").unknown_keys == ["1"]


def test_phrases_accepts_list_values(tmp_path: Path) -> None:
    _write(tmp_path, "---\nops:\n  phrases:\n    greeting: [Hello]\n---\nbody\n")
    assert load_persona_phrases("zed", persona_dir=tmp_path) == {"greeting": ["Hello"]}


def test_phrases_list_drops_non_string_and_blank_items(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "---\nops:\n  phrases:\n    mixed: [a, 3, '  ', b]\n    empty: [3, '']\n---\nbody\n",
    )
    assert load_persona_phrases("zed", persona_dir=tmp_path) == {"mixed": ["a", "b"]}

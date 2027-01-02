"""Persona loader: section split, H3 flattening, aliases, output-format extraction."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from mltgnt.config import PersonaConfig
from mltgnt.persona import Persona, PersonaValidationError, load_persona

FM = "---\npersona:\n  name: zed\n---\n"


def _load(tmp_path: Path, body: str, **aliases: str) -> Persona:
    (tmp_path / "zed.md").write_text(FM + body, encoding="utf-8")
    config = PersonaConfig(section_aliases=dict(aliases))
    return load_persona("zed", persona_dir=tmp_path, config=config)


def test_numbered_headings_lose_prefix_and_zero_section_dropped(tmp_path: Path) -> None:
    p = _load(tmp_path, "## 0. Meta\nhidden\n\n## 1. Background\nbg text\n\n## Values\nv text\n")
    assert p.sections == {"Background": "bg text", "Values": "v text"}


def test_bracketed_annotation_removed_with_preceding_whitespace(tmp_path: Path) -> None:
    body = "## 2. Tone  \u3010legacy note\u3011\nsoft\n\n## Plain \u3010a\u3011 \u3010b\u3011\nx\n"
    p = _load(tmp_path, body)
    assert p.sections == {"Tone": "soft", "Plain": "x"}


def test_unclosed_bracket_is_kept(tmp_path: Path) -> None:
    p = _load(tmp_path, "## Tone \u3010open\nsoft\n")
    assert list(p.sections) == ["Tone \u3010open"]


def test_h3_expansion_for_heavy_and_reference(tmp_path: Path) -> None:
    body = (
        "## Heavy\n### Alpha\na body\n### Beta\nb body\n\n"
        "## Reference\n### Gamma\ng body\n\n## Tone\nsoft\n"
    )
    p = _load(tmp_path, body)
    assert p.sections == {"Tone": "soft", "Alpha": "a body", "Beta": "b body", "Gamma": "g body"}
    assert "Heavy" not in p.sections and "Reference" not in p.sections


@pytest.mark.xfail(
    strict=True,
    reason="_expand_h3_sections keeps text before the first ### as a section keyed by its first line",
)
def test_h3_expansion_drops_text_before_first_subheading(tmp_path: Path) -> None:
    p = _load(tmp_path, "## Heavy\nintro dropped\n### Alpha\na body\n")
    assert p.sections == {"Alpha": "a body"}


def test_h3_heading_without_body_gives_empty_text(tmp_path: Path) -> None:
    p = _load(tmp_path, "## Heavy\n### Solo")
    assert p.sections == {"Solo": ""}


def test_aliases_map_h2_and_h3_headings(tmp_path: Path) -> None:
    body = "## Backstory\nbg\n\n## Heavy\n### Mood swings\nms\n"
    p = _load(tmp_path, body, **{"Backstory": "Background", "Mood swings": "Reaction patterns"})
    assert p.sections == {"Background": "bg", "Reaction patterns": "ms"}


def test_unaliased_headings_keep_their_names(tmp_path: Path) -> None:
    p = _load(tmp_path, "## Backstory\nbg\n", Other="Background")
    assert list(p.sections) == ["Backstory"]


def _fmt(tmp_path: Path, text: str) -> Persona:
    return _load(tmp_path, f"## Output format\n{text}")


FORMATS = "#### critique\n  crit text  \n\n#### summary\nsum text\n\n#### blank\n\n"


def test_extract_output_format_by_mode_and_default(tmp_path: Path) -> None:
    p = _fmt(tmp_path, FORMATS)
    assert p.extract_output_format("summary") == "sum text"
    assert p.extract_output_format() == "crit text"
    assert Persona.DEFAULT_OP_MODE == "critique"


def test_extract_output_format_none_cases(tmp_path: Path) -> None:
    p = _fmt(tmp_path, FORMATS)
    assert p.extract_output_format("missing") is None
    assert p.extract_output_format("blank") is None
    assert _load(tmp_path, "## Tone\nsoft\n").extract_output_format() is None


def test_load_persona_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_persona("nobody", persona_dir=tmp_path)


def test_load_persona_requires_persona_key(tmp_path: Path) -> None:
    (tmp_path / "zed.md").write_text("---\nops:\n  model: m\n---\n## Tone\nx\n", encoding="utf-8")
    with pytest.raises(PersonaValidationError, match="persona"):
        load_persona("zed", persona_dir=tmp_path)


def test_load_persona_invalid_yaml_raises(tmp_path: Path) -> None:
    (tmp_path / "zed.md").write_text("---\npersona: [unclosed\n---\n## Tone\nx\n", encoding="utf-8")
    with pytest.raises(PersonaValidationError, match="YAML"):
        load_persona("zed", persona_dir=tmp_path)


def _write_bytes(tmp_path: Path, name: str, data: bytes) -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"---\npersona:\n  name: zed\n\xff\xfe\n---\n", "not UTF-8 text"),
        (b"## Tone\nx\n", "no YAML frontmatter"),
        (b"---\n- a\n- b\n---\n", "not a mapping"),
        (b"---\n---\n", "not a mapping"),
        (b"---\npersona: [unclosed\n---\n", "invalid YAML"),
        (b"---\nname: zed\n---\n", "missing required key 'persona'"),
    ],
)
def test_unreadable_persona_file_errors(tmp_path: Path, data: bytes, message: str) -> None:
    p = _write_bytes(tmp_path, "zed.md", data)
    with pytest.raises(PersonaValidationError) as info:
        load_persona("zed", persona_dir=tmp_path)
    assert message in str(info.value)
    assert str(p) in str(info.value)
    assert info.value.code == "PERSONA_INVALID"
    assert info.value.hint


BROKEN_CASES = [
    (b"---\npersona: [unclosed\n---\n", "invalid YAML"),
    (b"\xff\xfe\x00bad", "not UTF-8 text"),
    (b"## Tone\nx\n", "no YAML frontmatter"),
    (b"---\n- a\n- b\n---\n", "not a mapping"),
]

ALIAS_LOGGER = "mltgnt.persona.registry"


def _write_zed(tmp_path: Path) -> None:
    (tmp_path / "zed.md").write_text(
        "---\npersona:\n  name: zed\n  aliases: [zz]\n---\n", encoding="utf-8"
    )


@pytest.mark.parametrize(("data", "reason"), BROKEN_CASES)
def test_alias_scan_skips_broken_file_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, data: bytes, reason: str
) -> None:
    bad = _write_bytes(tmp_path, "aaa.md", data)
    _write_zed(tmp_path)
    with caplog.at_level(logging.WARNING, logger=ALIAS_LOGGER):
        persona = load_persona("zz", persona_dir=tmp_path)
    assert persona.name == "zed"
    msgs = [
        r.getMessage()
        for r in caplog.records
        if r.name == ALIAS_LOGGER and r.levelno == logging.WARNING
    ]
    assert any(str(bad) in m and reason in m for m in msgs)


@pytest.mark.parametrize(("data", "reason"), BROKEN_CASES)
def test_alias_scan_unknown_name_is_not_found_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, data: bytes, reason: str
) -> None:
    from mltgnt.exceptions import PersonaNotFoundError

    bad = _write_bytes(tmp_path, "aaa.md", data)
    _write_zed(tmp_path)
    with caplog.at_level(logging.WARNING, logger=ALIAS_LOGGER):
        with pytest.raises(PersonaNotFoundError) as info:
            load_persona("nobody", persona_dir=tmp_path)
    assert info.value.code == "PERSONA_NOT_FOUND"
    assert any(
        r.name == ALIAS_LOGGER and r.levelno == logging.WARNING and str(bad) in r.getMessage()
        for r in caplog.records
    )


def test_alias_scan_skips_oserror_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = _write_bytes(tmp_path, "aaa.md", b"---\npersona:\n  name: aaa\n---\n")
    _write_zed(tmp_path)
    original = Path.read_text

    def fake_read_text(self: Path, *args: object, **kwargs: object) -> str:
        if self == bad:
            raise PermissionError("denied")
        return original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    with caplog.at_level(logging.WARNING, logger=ALIAS_LOGGER):
        persona = load_persona("zz", persona_dir=tmp_path)
    assert persona.name == "zed"
    assert any(
        r.name == ALIAS_LOGGER
        and r.levelno == logging.WARNING
        and str(bad) in r.getMessage()
        and "denied" in r.getMessage()
        for r in caplog.records
    )


def test_direct_lookup_of_broken_file_still_raises(tmp_path: Path) -> None:
    _write_bytes(tmp_path, "aaa.md", b"---\npersona: [unclosed\n---\n")
    _write_zed(tmp_path)
    with pytest.raises(PersonaValidationError) as info:
        load_persona("aaa", persona_dir=tmp_path)
    assert info.value.code == "PERSONA_INVALID"
    assert info.value.hint


def test_wrong_value_type_names_path(tmp_path: Path) -> None:
    (tmp_path / "zed.md").write_text(
        "---\npersona:\n  name: zed\nops:\n  skills: [a, 1]\n  engine: 3\n---\n", encoding="utf-8"
    )
    with pytest.raises(PersonaValidationError) as info:
        load_persona("zed", persona_dir=tmp_path)
    assert info.value.code == "PERSONA_INVALID"
    assert "ops.skills[1]" in str(info.value) and "ops.engine" in str(info.value)
    assert info.value.hint


def test_unknown_name_raises_not_found_with_available_names(tmp_path: Path) -> None:
    from mltgnt.exceptions import PersonaNotFoundError

    (tmp_path / "a.md").write_text(FM, encoding="utf-8")
    (tmp_path / "b.md").write_text(FM, encoding="utf-8")
    with pytest.raises(PersonaNotFoundError) as ei:
        load_persona("nobody", persona_dir=tmp_path)
    assert ei.value.code == "PERSONA_NOT_FOUND"
    assert ei.value.hint is not None
    assert ei.value.hint == "available personas: a, b"


def test_empty_directory_hint(tmp_path: Path) -> None:
    from mltgnt.exceptions import PersonaNotFoundError

    with pytest.raises(PersonaNotFoundError) as ei:
        load_persona("nobody", persona_dir=tmp_path)
    assert "holds no persona files" in (ei.value.hint or "")


def test_missing_directory_hint_names_directory(tmp_path: Path) -> None:
    from mltgnt.exceptions import PersonaNotFoundError

    missing = tmp_path / "nope"
    with pytest.raises(PersonaNotFoundError) as ei:
        load_persona("x", persona_dir=missing)
    assert str(missing) in (ei.value.hint or "")
    assert "persona_dir" in (ei.value.hint or "")


def test_load_missing_file_raises_not_found(tmp_path: Path) -> None:
    from mltgnt.exceptions import PersonaNotFoundError
    from mltgnt.persona.loader import load

    with pytest.raises(PersonaNotFoundError) as ei:
        load(tmp_path / "gone.md")
    assert ei.value.hint


def test_not_found_caught_as_file_not_found_and_mltgnt_error(tmp_path: Path) -> None:
    from mltgnt.exceptions import MltgntError

    caught = []
    try:
        load_persona("nobody", persona_dir=tmp_path)
    except FileNotFoundError as exc:
        caught.append("fnf")
        assert str(exc).startswith("Persona 'nobody' not found")
    try:
        load_persona("nobody", persona_dir=tmp_path)
    except MltgntError:
        caught.append("mltgnt")
    assert caught == ["fnf", "mltgnt"]


@pytest.mark.parametrize(
    ("line", "expected"),
    [("", None), ("  skills: []\n", []), ("  skills: [a, b]\n", ["a", "b"])],
)
def test_ops_skills_absent_empty_and_listed(tmp_path: Path, line: str, expected) -> None:
    (tmp_path / "zed.md").write_text(
        f"---\npersona:\n  name: zed\nops:\n  engine: claude\n{line}---\n", encoding="utf-8"
    )
    assert load_persona("zed", persona_dir=tmp_path).fm.skills == expected

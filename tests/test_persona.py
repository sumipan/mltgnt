"""Tests for mltgnt.persona module (AC1, AC2)."""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from freezegun import freeze_time

from mltgnt.persona import PersonaValidationError, load_persona
from mltgnt.persona.loader import Persona


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VALID_PERSONA_CONTENT = textwrap.dedent("""\
    ---
    persona:
      name: persona-a
      aliases:
        - tachikoma
        - tachikoma-san
    ops:
      engine: claude
    ---

    ## Basic information

    persona-a is GHS is a multi-legged tank-style AIrobot.

    ## Values

    Curious and cares about companions.

    ## Reaction patterns

    Answers questions proactively.

    ## Tone

    Friendly and cheerful.

    ## Output format

    Prefers bullet lists.
""")


@pytest.fixture
def agents_dir(tmp_path: Path) -> Path:
    d = tmp_path / "agents"
    d.mkdir()
    return d


@pytest.fixture
def tachikoma_persona_file(agents_dir: Path) -> Path:
    f = agents_dir / "persona-a.md"
    f.write_text(VALID_PERSONA_CONTENT, encoding="utf-8")
    return f


# ---------------------------------------------------------------------------
# AC1: load_persona
# ---------------------------------------------------------------------------


def test_load_persona_by_name(tachikoma_persona_file: Path, agents_dir: Path) -> None:
    """AC1 Normal: Read Persona by name."""
    persona = load_persona("persona-a", persona_dir=agents_dir)
    assert isinstance(persona, Persona)
    assert persona.fm.name == "persona-a"


def test_load_persona_by_alias(tachikoma_persona_file: Path, agents_dir: Path) -> None:
    """AC1 Normal (alias): Returns the same persona in alias."""
    persona = load_persona("tachikoma", persona_dir=agents_dir)
    assert persona.fm.name == "persona-a"


def test_load_persona_by_secondary_alias(tachikoma_persona_file: Path, agents_dir: Path) -> None:
    """AC1 Normal (alias)2): Multiple aliases2It can be solved even on the eyes."""
    persona = load_persona("tachikoma-san", persona_dir=agents_dir)
    assert persona.fm.name == "persona-a"


def test_load_persona_not_found(agents_dir: Path) -> None:
    """AC1 Abnormal: There is no persona name FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_persona("non-existent names", persona_dir=agents_dir)


def test_load_persona_invalid_frontmatter(agents_dir: Path) -> None:
    """AC1 Abnormal: Unfair frontmatter Home PersonaValidationError."""
    bad_file = agents_dir / "broken-persona.md"
    bad_file.write_text("---\n{invalid: yaml: [\n---\nbody", encoding="utf-8")
    with pytest.raises(PersonaValidationError):
        load_persona("broken-persona", persona_dir=agents_dir)


@pytest.fixture
def custom_pack():
    """Install a non-default pack for the test and restore the previous one afterwards."""
    from dataclasses import replace

    from mltgnt.config.language import EN, get_language_pack, set_language_pack

    previous = get_language_pack()
    pack = replace(
        EN,
        exclude_stems=frozenset({"template"}),
        compress_prompt_template="CUSTOM {heavy_text}",
    )
    set_language_pack(pack)
    try:
        yield pack
    finally:
        set_language_pack(previous)


def test_list_personas_explicit_exclude_stems(agents_dir: Path, custom_pack) -> None:
    """An explicit exclude_stems overrides the current pack."""
    from mltgnt.persona.registry import list_personas as registry_list_personas

    for stem in ("Alpha", "sample", "template"):
        (agents_dir / f"{stem}.md").write_text("---\n---\n", encoding="utf-8")
    only_alpha = frozenset({"Alpha"})
    assert registry_list_personas(agents_dir, exclude_stems=only_alpha) == ["sample", "template"]
    assert registry_list_personas(agents_dir, exclude_stems=frozenset()) == [
        "Alpha",
        "sample",
        "template",
    ]


def test_resolve_with_alias_skips_current_pack_exclude_stems(agents_dir: Path, custom_pack) -> None:
    """resolve_with_alias skips the current pack's exclude_stems during alias scan."""
    from mltgnt.persona.registry import resolve_with_alias

    alias_fm = "---\npersona:\n  name: x\n  aliases:\n    - shared\n---\n"
    (agents_dir / "template.md").write_text(alias_fm, encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        resolve_with_alias("shared", agents_dir)
    found = resolve_with_alias("shared", agents_dir, exclude_stems=frozenset())
    assert found.stem == "template"


def test_dedupe_persona_prefix_uses_pack_set_at_call_time(custom_pack) -> None:
    """dedupe_persona_prefix with pack=None uses the current pack's dedupe_opener_re."""
    import re
    from dataclasses import replace

    from mltgnt.config.language import set_language_pack
    from mltgnt.persona.formatter import dedupe_persona_prefix

    body = "HI first\nHI second"
    set_language_pack(replace(custom_pack, dedupe_opener_re=re.compile(r"^HI", re.MULTILINE)))
    assert dedupe_persona_prefix(body) == "HI second"
    explicit = replace(custom_pack, dedupe_opener_re=re.compile(r"^NOPE", re.MULTILINE))
    assert dedupe_persona_prefix(body, pack=explicit) == body


# ---------------------------------------------------------------------------
# AC1/AC3: format_prompt datetime insertion
# ---------------------------------------------------------------------------


@freeze_time("2026-04-23T10:00:00+09:00")
def test_format_prompt_contains_datetime(tachikoma_persona_file: Path, agents_dir: Path) -> None:
    """AC1: format_prompt output includes the current datetime label from product code."""
    persona = load_persona("persona-a", persona_dir=agents_dir)
    result = persona.format_prompt("Test instructions")
    assert "Current datetime: 2026-04-23 10:00:00 (JST)" in result


@freeze_time("2026-04-23T10:00:00+09:00")
def test_format_prompt_datetime_before_body(tachikoma_persona_file: Path, agents_dir: Path) -> None:
    """AC1: datetime is inserted before the persona body."""
    persona = load_persona("persona-a", persona_dir=agents_dir)
    result = persona.format_prompt("Test instructions")
    dt_pos = result.index("Current datetime:")
    body_pos = result.index("persona-a is GHS is a multi-legged tank-style AIrobot.")
    assert dt_pos < body_pos


@freeze_time("2026-04-23T10:00:00+09:00")
def test_format_prompt_datetime_not_in_instruction_section(tachikoma_persona_file: Path, agents_dir: Path) -> None:
    """AC1: datetime must not appear inside the user-instruction section."""
    persona = load_persona("persona-a", persona_dir=agents_dir)
    result = persona.format_prompt("Test instructions")
    separator = "--- User instruction ---"
    sep_pos = result.index(separator)
    instruction_section = result[sep_pos:]
    assert "Current datetime:" not in instruction_section


@freeze_time("2026-04-23T01:00:00Z")
def test_format_prompt_timezone_jst(tachikoma_persona_file: Path, agents_dir: Path) -> None:
    """AC3: UTC 01:00 is converted to JST 10:00."""
    persona = load_persona("persona-a", persona_dir=agents_dir)
    result = persona.format_prompt("Test instructions")
    assert "Current datetime: 2026-04-23 10:00:00 (JST)" in result

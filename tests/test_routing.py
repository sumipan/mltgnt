"""
tests/test_mltgnt_routing.py — mltgnt.routing  unit tests(AC-4)

Design: Issue #118 §7 AC-4
"""
from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.exceptions import DependencyError
from mltgnt.persona import load_persona
from mltgnt.routing import SpacePersonaEntry, load_channel_persona_map


def _persona_md(
    name: str,
    *,
    channel: str | None,
    secondary: list[str] | None = None,
    nickname: str | None = None,
) -> str:
    lines = [
        "---",
        "persona:",
        f"  name: {name}",
        "ops:",
        "  engine: claude",
    ]
    if channel is not None or secondary or nickname is not None:
        lines.append("  slack:")
        if channel is not None:
            lines.append(f"    channel: {channel}")
        if secondary:
            lines.append("    secondary_channels:")
            lines.extend(f"      - {c}" for c in secondary)
        if nickname is not None:
            lines.append(f"    nickname: {nickname}")
    lines.extend(
        [
            "---",
            "",
            "## Basic information",
            "",
            f"{name} profile.",
            "",
            "## Values",
            "",
            "Values.",
            "",
            "## Reaction patterns",
            "",
            "Patterns.",
            "",
            "## Tone",
            "",
            "Tone.",
            "",
            "## Output format",
            "",
            "Format.",
            "",
        ]
    )
    return "\n".join(lines)


def _load_persona(tmp_path: Path, name: str, **slack_kwargs: object):
    agents = tmp_path / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    (agents / f"{name}.md").write_text(
        _persona_md(name, **slack_kwargs),
        encoding="utf-8",
    )
    return load_persona(name, persona_dir=agents)


def test_channel_persona_entry_instantiation() -> None:
    """SpacePersonaEntry"""
    entry = SpacePersonaEntry(name="Test", role="primary", nickname="test")
    assert entry.name == "Test"
    assert entry.role == "primary"
    assert entry.nickname == "test"


def test_channel_persona_entry_secondary() -> None:
    """SpacePersonaEntry secondary role."""
    entry = SpacePersonaEntry(name="Other", role="secondary", nickname="other_nick")
    assert entry.role == "secondary"


def test_load_channel_persona_map_builds_map(tmp_path: Path) -> None:
    """load channel persona map builds channel maps."""
    persona_a = _load_persona(
        tmp_path,
        "PersonaA",
        channel="C_A",
        nickname="nick_a",
    )
    persona_b = _load_persona(
        tmp_path,
        "PersonaB",
        channel="C_B",
        secondary=["C_A"],
        nickname="nick_b",
    )

    def loader():
        return [persona_a, persona_b]

    result = load_channel_persona_map(loader)

    assert "C_A" in result
    assert "C_B" in result
    c_a_names_roles = {(e.name, e.role) for e in result["C_A"]}
    assert ("PersonaA", "primary") in c_a_names_roles
    assert ("PersonaB", "secondary") in c_a_names_roles


def test_load_channel_persona_map_nickname_fallback(tmp_path: Path) -> None:
    """If slack nickname=None, use persona.name as the command line."""
    persona = _load_persona(tmp_path, "PersonaA", channel="C_A", nickname=None)

    result = load_channel_persona_map(lambda: [persona])

    entry = result["C_A"][0]
    assert entry.nickname == "PersonaA"


def test_load_channel_persona_map_primary_duplicate_raises_config_error(tmp_path: Path) -> None:
    """Two primary channels → ConfigError."""
    persona_a = _load_persona(tmp_path, "PersonaA", channel="C_SAME", nickname="nick_a")
    persona_b = _load_persona(tmp_path, "PersonaB", channel="C_SAME", nickname="nick_b")

    from mltgnt.exceptions import ConfigError

    with pytest.raises(ConfigError, match="primar"):
        load_channel_persona_map(lambda: [persona_a, persona_b])


def test_load_channel_persona_map_loader_exception_raises_dependency_error() -> None:
    """If the persona loader throws an exception, send theependencyE or."""

    def failing_loader():
        raise RuntimeError("connection refused")

    with pytest.raises(DependencyError, match="connection refused"):
        load_channel_persona_map(failing_loader)


def test_load_channel_persona_map_no_channel_skipped(tmp_path: Path) -> None:
    """Persona not set by channel is not included in the map."""
    persona = _load_persona(tmp_path, "PersonaNoChannel", channel=None, nickname="nick")

    result = load_channel_persona_map(lambda: [persona])
    assert result == {}

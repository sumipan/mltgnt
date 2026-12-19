"""lint_skill_meta integration (Issue #10133)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from mltgnt.skill.lint import lint_skill_meta
from mltgnt.skill.loader import discover


def test_description_only_skill_discoverable_with_empty_lint(tmp_path: Path) -> None:
    """Issue #10133 AC1."""
    skill_dir = tmp_path / "minimal"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\ndescription: only desc\n---\n\n",
        encoding="utf-8",
    )
    findings = lint_skill_meta({"description": "only desc"}, skill_dir / "SKILL.md")
    assert findings == []
    skills = discover([tmp_path])
    assert "minimal" in skills


def test_discover_excludes_skill_with_invalid_status_markers_schema_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    skill_dir = tmp_path / "bad-markers"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: bad-markers\n"
        "description: desc\n"
        "produces:\n"
        "  status_markers:\n"
        "    - 'REJECTED:'\n"
        "---\n\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.ERROR, logger="mltgnt.skill.loader"):
        skills = discover([tmp_path])
    assert "bad-markers" not in skills
    assert any(
        "SCHEMA" in r.message and "lint failed" in r.message for r in caplog.records
    )


def test_discover_excludes_skill_with_reserved_declaration_schema_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    skill_dir = tmp_path / "bad-decl"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: bad-decl\n"
        "description: desc\n"
        "declarations:\n"
        "  - name: PIPELINE_STATUS\n"
        "    payload: text\n"
        "---\n\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.ERROR, logger="mltgnt.skill.loader"):
        skills = discover([tmp_path])
    assert "bad-decl" not in skills
    assert any(
        "SCHEMA" in r.message and "lint failed" in r.message for r in caplog.records
    )


def test_discover_excludes_skill_with_unknown_key(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #10468 AC4."""
    skill_dir = tmp_path / "extra-key"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: extra-key\ndescription: desc\nfoo: 1\n---\n\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.ERROR, logger="mltgnt.skill.loader"):
        skills = discover([tmp_path])
    assert "extra-key" not in skills
    assert any(
        "SCHEMA" in r.message and "lint failed" in r.message for r in caplog.records
    )

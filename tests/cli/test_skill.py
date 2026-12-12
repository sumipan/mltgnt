"""mltgnt skill lint / explain CLI (Issue #9757)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mltgnt.cli.main import main


def _write_skill(
    root: Path,
    name: str,
    *,
    frontmatter_extra: str = "",
    body: str = "body\n",
) -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        f"---\nname: {name}\ndescription: desc\n{frontmatter_extra}---\n\n{body}",
        encoding="utf-8",
    )
    return skill_md


def test_skill_lint_reports_invalid_status_markers_and_exits_one(
    tmp_path: Path, capsys
) -> None:
    """Issue #9757 AC5."""
    _write_skill(
        tmp_path,
        "bad-markers",
        frontmatter_extra=(
            "produces:\n"
            "  status_markers:\n"
            "    - ACCEPTED\n"
            "    - 'REJECTED:'\n"
        ),
    )
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", str(tmp_path)])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "V15:" in out
    assert "REJECTED:" in out


def test_skill_lint_skips_v13_scripts_without_readme(tmp_path: Path, capsys) -> None:
    """Issue #9757 AC6."""
    skill_dir = tmp_path / "scripted"
    skill_dir.mkdir()
    scripts = skill_dir / "scripts"
    scripts.mkdir()
    (scripts / "run.py").write_text("pass\n", encoding="utf-8")
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: scripted\n"
        "description: desc\n"
        "side_effects:\n"
        "  writes: []\n"
        "---\n\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", str(tmp_path)])
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_skill_lint_missing_description_exits_one(tmp_path: Path, capsys) -> None:
    """Issue #9757 AC7."""
    skill_dir = tmp_path / "nodesc"
    skill_dir.mkdir()
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("---\nname: nodesc\n---\n\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", str(tmp_path)])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert str(skill_md) in out or skill_md.name in out


def test_skill_explain_parses_result_json(tmp_path: Path, capsys) -> None:
    """Issue #9757 AC8."""
    _write_skill(
        tmp_path,
        "explain-me",
        frontmatter_extra=(
            "produces:\n"
            "  status_markers:\n"
            "    - ACCEPTED\n"
            "declarations:\n"
            "  - name: NOTE\n"
            "    payload: text\n"
            "    run: [echo, note]\n"
        ),
    )
    result = tmp_path / "out.md"
    result.write_text(
        "article body\nNOTE: x\nPIPELINE_STATUS: ACCEPTED\n"
        "```ghdag\nstatus: ok\ncode: IMPL_DONE\n```\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "explain",
                str(tmp_path / "explain-me"),
                "--result",
                str(result),
            ]
        )
    assert exc.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["body"] == "article body"
    assert payload["status"] == "ACCEPTED"
    assert len(payload["declarations"]) == 1
    assert payload["declarations"][0]["name"] == "NOTE"
    assert payload["declarations"][0]["payload"] == "x"
    assert payload["violations"] == []


def test_skill_explain_missing_result_exits_two(tmp_path: Path, capsys) -> None:
    """Issue #9757 AC9."""
    _write_skill(tmp_path, "s")
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "explain",
                str(tmp_path / "s"),
                "--result",
                str(tmp_path / "missing.md"),
            ]
        )
    assert exc.value.code == 2
    assert "error[" in capsys.readouterr().err


def test_skill_lint_empty_tree_exits_two(tmp_path: Path, capsys) -> None:
    """Issue #9757 AC10."""
    empty = tmp_path / "no-skills"
    empty.mkdir()
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", str(empty)])
    assert exc.value.code == 2
    assert "error[" in capsys.readouterr().err

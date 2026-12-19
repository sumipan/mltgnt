"""mltgnt skill lint / explain CLI (Issue #9757)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from mltgnt.cli.main import main
from mltgnt.skill.loader import discover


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
    """Issue #9797 AC1."""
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
    assert "error: SCHEMA:" in out
    assert "REJECTED:" in out
    assert "(warning)" not in out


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


def test_skill_lint_reports_v17_warning_and_exits_zero(tmp_path: Path, capsys) -> None:
    """Issue #10021 AC7."""
    _write_skill(
        tmp_path,
        "abs-write",
        frontmatter_extra=(
            "side_effects:\n"
            "  writes:\n"
            "    - /notes/docs/*.md\n"
        ),
    )
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", str(tmp_path)])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert ": warning: V17:" in out


def test_skill_lint_warning_does_not_mask_error_exit(tmp_path: Path, capsys) -> None:
    """Issue #10021 AC8."""
    _write_skill(
        tmp_path,
        "warn-and-error",
        frontmatter_extra=(
            "side_effects:\n"
            "  writes:\n"
            "    - /tmp/x-*\n"
            "produces:\n"
            "  status_markers:\n"
            "    - 'REJECTED:'\n"
        ),
    )
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", str(tmp_path)])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert ": warning: V17:" in out
    assert "error: SCHEMA:" in out


def test_skill_lint_help_documents_warning_exit_semantics(capsys) -> None:
    """Issue #10021 AC9."""
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", "--help"])
    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "warning:" in help_text
    assert "do not affect the exit code" in help_text
    assert "V13" in help_text
    assert "is not reported" in help_text


def test_skill_lint_reports_v18_error_and_exits_one(tmp_path: Path, capsys) -> None:
    """Issue #10030 AC4."""
    alpha_md = _write_skill(
        tmp_path,
        "alpha",
        frontmatter_extra="consumes:\n  - producer: missing\n",
    )
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", str(tmp_path)])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert (
        f"{alpha_md}: error: V18: consumes[0].producer 'missing' "
        "is not a skill in this tree"
        in out
    )


def test_skill_lint_reports_v18_when_producer_cannot_load(
    tmp_path: Path, capsys
) -> None:
    """Issue #10030 AC5."""
    broken_dir = tmp_path / "broken"
    broken_dir.mkdir()
    broken_md = broken_dir / "SKILL.md"
    broken_md.write_text("---\nname: broken\n---\n\n", encoding="utf-8")
    _write_skill(
        tmp_path,
        "downstream",
        frontmatter_extra="consumes:\n  - producer: broken\n",
    )
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", str(tmp_path)])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert f"{broken_md}: error: cannot load:" in out
    assert "error: V18: consumes[0].producer 'broken' is not a skill in this tree" in out


def test_skill_lint_help_documents_v18(capsys) -> None:
    """Issue #10030 AC6."""
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", "--help"])
    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "V18" in help_text


def test_skill_discover_loads_skill_with_missing_producer(
    tmp_path: Path,
) -> None:
    """Issue #10030 AC7."""
    _write_skill(
        tmp_path,
        "orphan-ref",
        frontmatter_extra="consumes:\n  - producer: no-such-skill\n",
    )
    skills = discover([tmp_path])
    assert "orphan-ref" in skills


def test_skill_discover_excludes_v15_and_v16_skills_and_logs_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #9797 AC4: V15 and V16 stop the load and the log lines carry no warning suffix."""
    skill_dir = tmp_path / "dual-error"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: dual-error\n"
        "description: desc\n"
        "produces:\n"
        "  status_markers:\n"
        "    - 'REJECTED:'\n"
        "declarations:\n"
        "  - name: PIPELINE_STATUS\n"
        "    payload: text\n"
        "---\n\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING, logger="mltgnt.skill.loader"):
        skills = discover([tmp_path])
    assert "dual-error" not in skills
    logged = [r.message for r in caplog.records]
    schema_failed = [m for m in logged if "SCHEMA" in m and "lint failed" in m]
    assert len(schema_failed) == 2


def test_skill_lint_missing_description_exits_one(tmp_path: Path, capsys) -> None:
    """Issue #9797 AC5."""
    skill_dir = tmp_path / "nodesc"
    skill_dir.mkdir()
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("---\nname: nodesc\n---\n\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", str(tmp_path)])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "error: cannot load:" in out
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


def test_skill_lint_unknown_key_default_silent_all_shows_schema_note(
    tmp_path: Path, capsys
) -> None:
    """Issue #10133 AC7."""
    _write_skill(tmp_path, "extra-key", frontmatter_extra="foo: 1\n")
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", str(tmp_path)])
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", "--all", str(tmp_path)])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    note_lines = [line for line in out.splitlines() if ": note: SCHEMA:" in line]
    assert len(note_lines) == 1


def test_skill_lint_json_reports_v3_error(tmp_path: Path, capsys) -> None:
    """Issue #10133 AC9."""
    skill_dir = tmp_path / "folder"
    skill_dir.mkdir()
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        "---\nname: wrong\ndescription: desc\n---\n\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", "--json", str(tmp_path)])
    assert exc.value.code == 1
    rows = json.loads(capsys.readouterr().out)
    v3 = [r for r in rows if r.get("code") == "V3"]
    assert len(v3) == 1
    assert set(v3[0].keys()) == {
        "skill",
        "code",
        "severity",
        "path",
        "message",
        "hint",
    }
    assert v3[0]["severity"] == "error"
    assert v3[0]["path"] == "name"


def test_skill_lint_empty_tree_exits_two(tmp_path: Path, capsys) -> None:
    """Issue #9757 AC10."""
    empty = tmp_path / "no-skills"
    empty.mkdir()
    with pytest.raises(SystemExit) as exc:
        main(["skill", "lint", str(empty)])
    assert exc.value.code == 2
    assert "error[" in capsys.readouterr().err

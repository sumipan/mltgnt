"""Rule table checks for skill frontmatter (Issue #10133)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.skill.lint import lint_skill_meta, lint_skill_set
from mltgnt.skill.loader import build_meta
from mltgnt.skill.rules import run_set_rules, run_skill_rules


def _touch_script(scripts_dir: Path) -> None:
    scripts_dir.mkdir(parents=True, exist_ok=True)
    (scripts_dir / "run.py").write_text("pass\n")


def _skill_md(tmp_path: Path, name: str, extra_fm: str = "") -> Path:
    skill_dir = tmp_path / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        f"---\nname: {name}\ndescription: desc\n{extra_fm}---\n\n",
        encoding="utf-8",
    )
    return skill_md


class TestSkillRulesV3:
    def test_name_mismatch_is_error_on_name_path(self, tmp_path: Path) -> None:
        skill_md = tmp_path / "bar" / "SKILL.md"
        skill_md.parent.mkdir(parents=True)
        skill_md.touch()
        findings = run_skill_rules(
            {"name": "foo", "description": "desc"},
            skill_md,
        )
        v3 = [f for f in findings if f.code == "V3"]
        assert len(v3) == 1
        assert v3[0].severity == "error"
        assert v3[0].path == "name"


class TestSkillRulesV13V14:
    def test_v14_scripts_without_side_effects(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "journal-draft"
        skill_dir.mkdir()
        _touch_script(skill_dir / "scripts")
        (skill_dir / "SKILL.md").touch()
        findings = run_skill_rules(
            {"name": "journal-draft", "description": "desc"},
            skill_dir / "SKILL.md",
        )
        v14 = [f for f in findings if f.code == "V14"]
        assert len(v14) == 1
        assert v14[0].severity == "error"

    def test_v13_scripts_without_readme_is_note(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "journal-draft"
        skill_dir.mkdir()
        _touch_script(skill_dir / "scripts")
        (skill_dir / "SKILL.md").touch()
        findings = run_skill_rules(
            {"name": "journal-draft", "description": "desc"},
            skill_dir / "SKILL.md",
        )
        v13 = [f for f in findings if f.code == "V13"]
        assert len(v13) == 1
        assert v13[0].severity == "note"


class TestSkillRulesV17:
    def test_reports_absolute_and_home_patterns(self) -> None:
        skill_md = Path("/skills/review/SKILL.md")
        findings = run_skill_rules(
            {
                "name": "review",
                "description": "desc",
                "side_effects": {
                    "writes": ["/x", "~/x", "relative/x", "${ROOT}/x"],
                },
            },
            skill_md,
        )
        v17 = [f for f in findings if f.code == "V17"]
        assert len(v17) == 2
        assert all(f.severity == "warning" for f in v17)
        assert {f.path for f in v17} == {
            "side_effects/writes/0",
            "side_effects/writes/1",
        }


def test_v17_writes_absolute_paths_warning_only(tmp_path: Path) -> None:
    """Issue #10133 AC12."""
    fm = {
        "name": "review",
        "description": "desc",
        "side_effects": {"writes": ["/a", "~/b", "c"]},
    }
    skill_md = tmp_path / "review" / "SKILL.md"
    skill_md.parent.mkdir(parents=True)
    skill_md.touch()
    findings = run_skill_rules(fm, skill_md)
    v17 = [f for f in findings if f.code == "V17"]
    assert len(v17) == 2
    assert all(f.severity == "warning" for f in v17)
    assert sorted(f.path for f in v17) == [
        "side_effects/writes/0",
        "side_effects/writes/1",
    ]


class TestSetRulesV18V19:
    def test_missing_producer(self, tmp_path: Path) -> None:
        alpha_md = _skill_md(
            tmp_path,
            "alpha",
            "consumes:\n  - producer: missing\n",
        )
        alpha = build_meta(
            {"name": "alpha", "description": "desc", "consumes": [{"producer": "missing"}]},
            alpha_md,
        )
        findings = run_set_rules({"alpha": alpha})
        assert len(findings) == 1
        _, finding = findings[0]
        assert finding.code == "V18"
        assert finding.severity == "error"
        assert finding.path == "consumes/0/producer"

    def test_duplicate_command_name_on_second_skill(self, tmp_path: Path) -> None:
        """Issue #10133 AC13."""
        alpha_md = _skill_md(
            tmp_path,
            "alpha",
            "commands:\n  - name: shared-cmd\n    run: [echo, hi]\n",
        )
        beta_md = _skill_md(
            tmp_path,
            "beta",
            "commands:\n  - name: shared-cmd\n    run: [echo, bye]\n",
        )
        alpha = build_meta(
            {
                "name": "alpha",
                "description": "desc",
                "commands": [{"name": "shared-cmd", "run": ["echo", "hi"]}],
            },
            alpha_md,
        )
        beta = build_meta(
            {
                "name": "beta",
                "description": "desc",
                "commands": [{"name": "shared-cmd", "run": ["echo", "bye"]}],
            },
            beta_md,
        )
        findings = run_set_rules({"alpha": alpha, "beta": beta})
        assert len(findings) == 1
        path, finding = findings[0]
        assert path == beta_md.resolve()
        assert finding.code == "V19"
        assert finding.severity == "error"
        assert finding.path == "commands/0/name"

    def test_missing_run_path(self, tmp_path: Path) -> None:
        skill_md = _skill_md(
            tmp_path,
            "chat-log",
            "commands:\n  - name: chat-log\n    run: [python3, scripts/missing.py]\n",
        )
        meta = build_meta(
            {
                "name": "chat-log",
                "description": "desc",
                "commands": [{"name": "chat-log", "run": ["python3", "scripts/missing.py"]}],
            },
            skill_md,
        )
        findings = run_set_rules({"chat-log": meta})
        assert len(findings) == 1
        _, finding = findings[0]
        assert finding.code == "V19"
        assert finding.path == "commands/0/run/1"

    def test_missing_frontmatter_run_path(self, tmp_path: Path) -> None:
        """Issue #10469 AC11."""
        skill_md = _skill_md(
            tmp_path,
            "chat-log",
            "run: [python3, scripts/missing.py]\n",
        )
        meta = build_meta(
            {
                "name": "chat-log",
                "description": "desc",
                "run": ["python3", "scripts/missing.py"],
            },
            skill_md,
        )
        findings = run_set_rules({"chat-log": meta})
        assert len(findings) == 1
        _, finding = findings[0]
        assert finding.code == "V19"
        assert finding.path == "run/1"

    def test_missing_declaration_run_path(self, tmp_path: Path) -> None:
        """Issue #10469 AC12."""
        skill_md = _skill_md(
            tmp_path,
            "chat-log",
            "declarations:\n  - name: D\n"
            "    run: [python3, scripts/missing.py]\n",
        )
        meta = build_meta(
            {
                "name": "chat-log",
                "description": "desc",
                "declarations": [
                    {"name": "D", "run": ["python3", "scripts/missing.py"]},
                ],
            },
            skill_md,
        )
        findings = run_set_rules({"chat-log": meta})
        assert len(findings) == 1
        _, finding = findings[0]
        assert finding.code == "V19"
        assert finding.path == "declarations/0/run/1"


def test_run_skill_rules_skips_wrong_types_returns_empty(tmp_path: Path) -> None:
    """Issue #10133 AC14."""
    skill_md = tmp_path / "x" / "SKILL.md"
    skill_md.parent.mkdir(parents=True)
    skill_md.touch()
    fm = {"name": 3, "description": "d", "side_effects": {"writes": "/abs"}}
    assert run_skill_rules(fm, skill_md) == []


def test_lint_skill_meta_schema_only_for_wrong_types(tmp_path: Path) -> None:
    """Issue #10133 AC14."""
    skill_md = tmp_path / "x" / "SKILL.md"
    skill_md.parent.mkdir(parents=True)
    skill_md.touch()
    fm = {"name": 3, "description": "d", "side_effects": {"writes": "/abs"}}
    findings = lint_skill_meta(fm, skill_md)
    assert findings
    assert all(f.code == "SCHEMA" for f in findings)


def test_lint_skill_set_reports_v18(tmp_path: Path) -> None:
    alpha_md = _skill_md(tmp_path, "alpha", "consumes:\n  - producer: missing\n")
    alpha = build_meta(
        {"name": "alpha", "description": "desc", "consumes": [{"producer": "missing"}]},
        alpha_md,
    )
    findings = lint_skill_set({"alpha": alpha})
    assert len(findings) == 1
    assert findings[0][1].code == "V18"

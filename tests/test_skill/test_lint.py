"""
tests/test_skill/test_lint.py — lint_skill_meta V1–V12, V13 unit tests (Issue #1383 U3, #1832, #1828).

Issue #9183: scripts/ presence ignores __pycache__-only and empty scripts/.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from mltgnt.skill.lint import lint_skill_meta, lint_skill_set
from mltgnt.skill.loader import build_meta, discover


def _path(name: str = "review") -> Path:
    return Path(f"/skills/{name}/SKILL.md")


def _touch_script(scripts_dir: Path) -> None:
    scripts_dir.mkdir(parents=True, exist_ok=True)
    (scripts_dir / "run.py").write_text("pass\n")


class TestLintV1V2:
    def test_v1_missing_description(self) -> None:
        errors = lint_skill_meta({"name": "review"}, _path())
        assert any(e.startswith("V1:") for e in errors)

    def test_v2_triggers_not_list(self) -> None:
        errors = lint_skill_meta(
            {"name": "review", "description": "desc", "triggers": "bad"},
            _path(),
        )
        assert any(e.startswith("V2:") for e in errors)


class TestLintV3:
    def test_v3_name_mismatch(self) -> None:
        errors = lint_skill_meta(
            {"name": "foo", "description": "desc"},
            _path("bar"),
        )
        assert any("V3:" in e and "foo" in e and "bar" in e for e in errors)

    def test_v3_name_fallback_matches_dir(self) -> None:
        errors = lint_skill_meta({"description": "desc"}, _path("summarize"))
        assert not any(e.startswith("V3:") for e in errors)


class TestLintV4:
    @pytest.mark.parametrize("bad_value", ["v2", "V1", 1])
    def test_v4_invalid_skill_io(self, bad_value: object) -> None:
        errors = lint_skill_meta(
            {"name": "review", "description": "desc", "skill_io": bad_value},
            _path(),
        )
        assert any(e.startswith("V4:") for e in errors)

    @pytest.mark.parametrize("good_value", ["legacy", "v1"])
    def test_v4_valid_skill_io(self, good_value: str) -> None:
        fm: dict = {"name": "review", "description": "desc", "skill_io": good_value}
        if good_value == "v1":
            fm["produces"] = {"artifacts": [{"path": "out.md"}]}
        errors = lint_skill_meta(fm, _path())
        assert not any(e.startswith("V4:") for e in errors)


class TestLintV5:
    def test_v5_v1_without_produces(self) -> None:
        errors = lint_skill_meta(
            {"name": "review", "description": "desc", "skill_io": "v1"},
            _path(),
        )
        assert any(e.startswith("V5:") for e in errors)


class TestLintV6:
    def test_v6_content_type_not_str(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "skill_io": "v1",
                "produces": {"content_type": 123, "artifacts": [{"path": "out.md"}]},
            },
            _path(),
        )
        assert any(e.startswith("V6:") for e in errors)


class TestLintV7:
    def test_v7_missing_path(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "skill_io": "v1",
                "produces": {"artifacts": [{"role": "primary"}]},
            },
            _path(),
        )
        assert any(e.startswith("V7:") for e in errors)

    def test_v7_path_not_str(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "skill_io": "v1",
                "produces": {"artifacts": [{"path": 42}]},
            },
            _path(),
        )
        assert any(e.startswith("V7:") for e in errors)


class TestLintV8:
    def test_v8_empty_producer(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "consumes": [{"producer": ""}],
            },
            _path(),
        )
        assert any(e.startswith("V8:") for e in errors)

    def test_v8_missing_producer(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "consumes": [{"content_type": "text/plain"}],
            },
            _path(),
        )
        assert any(e.startswith("V8:") for e in errors)


class TestLintV9:
    def test_v9_input_schema_not_dict_for_v1(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "skill_io": "v1",
                "produces": {"artifacts": [{"path": "out.md"}]},
                "input_schema": [],
            },
            _path(),
        )
        assert any(e.startswith("V9:") for e in errors)

    def test_v9_legacy_list_input_schema_allowed(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "input_schema": ["field_a", "field_b"],
            },
            _path(),
        )
        assert not any(e.startswith("V9:") for e in errors)


class TestLintV10V12:
    def test_v10_writes_not_list(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "side_effects": {"writes": "not-a-list"},
            },
            _path(),
        )
        assert any(
            e == "V10: side_effects.writes must be a list of strings"
            for e in errors
        )

    def test_v10_writes_valid(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "side_effects": {"writes": ["valid"]},
            },
            _path(),
        )
        assert not any(e.startswith("V10:") for e in errors)

    def test_v11_network_not_list(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "side_effects": {"network": 123},
            },
            _path(),
        )
        assert any(
            e == "V11: side_effects.network must be a list of strings"
            for e in errors
        )

    def test_v12_mutates_valid(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "side_effects": {"mutates": ["git", "github"]},
            },
            _path(),
        )
        assert not any(e.startswith("V12:") for e in errors)

    def test_v12_mutates_invalid(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "side_effects": {"mutates": ["invalid_value"]},
            },
            _path(),
        )
        assert any(
            e
            == "V12: side_effects.mutates values must be from "
            "{config, env, git, github, process}"
            for e in errors
        )

    def test_no_side_effects_key_skips_v10_v12(self) -> None:
        errors = lint_skill_meta(
            {"name": "review", "description": "desc"},
            _path(),
        )
        assert not any(e.startswith(("V10:", "V11:", "V12:")) for e in errors)

    def test_side_effects_not_mapping(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "side_effects": "bad",
            },
            _path(),
        )
        assert any(e == "V10: side_effects must be a mapping" for e in errors)


class TestLintV14:
    def test_v14_scripts_without_side_effects(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "journal-draft"
        skill_dir.mkdir()
        _touch_script(skill_dir / "scripts")
        (skill_dir / "SKILL.md").touch()
        errors = lint_skill_meta(
            {"name": "journal-draft", "description": "desc"},
            skill_dir / "SKILL.md",
        )
        assert any(
            e == "V14: skills with scripts/ must declare side_effects" for e in errors
        )

    def test_v14_scripts_with_side_effects(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "journal-draft"
        skill_dir.mkdir()
        _touch_script(skill_dir / "scripts")
        (skill_dir / "SKILL.md").touch()
        errors = lint_skill_meta(
            {
                "name": "journal-draft",
                "description": "desc",
                "side_effects": {"writes": ["out.md"]},
            },
            skill_dir / "SKILL.md",
        )
        assert not any(e.startswith("V14:") for e in errors)

    def test_v14_no_scripts_dir(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "simple-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").touch()
        errors = lint_skill_meta(
            {"name": "simple-skill", "description": "desc"},
            skill_dir / "SKILL.md",
        )
        assert not any(e.startswith("V14:") for e in errors)

    def test_empty_scripts_dir_no_v13_v14(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "empty-scripts-skill"
        skill_dir.mkdir()
        (skill_dir / "scripts").mkdir()
        (skill_dir / "SKILL.md").touch()
        errors = lint_skill_meta(
            {"name": "empty-scripts-skill", "description": "desc"},
            skill_dir / "SKILL.md",
        )
        assert not any(e.startswith(("V13:", "V14:")) for e in errors)

    def test_scripts_with_only_pycache_no_v13_v14(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "pycache-only-skill"
        skill_dir.mkdir()
        pycache = skill_dir / "scripts" / "__pycache__"
        pycache.mkdir(parents=True)
        (pycache / "mod.pyc").write_bytes(b"\x00")
        (skill_dir / "SKILL.md").touch()
        errors = lint_skill_meta(
            {"name": "pycache-only-skill", "description": "desc"},
            skill_dir / "SKILL.md",
        )
        assert not any(e.startswith(("V13:", "V14:")) for e in errors)


class TestLintV13:
    def test_v13_scripts_without_readme(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "journal-draft"
        skill_dir.mkdir()
        _touch_script(skill_dir / "scripts")
        (skill_dir / "SKILL.md").touch()
        errors = lint_skill_meta(
            {"name": "journal-draft", "description": "desc"},
            skill_dir / "SKILL.md",
        )
        assert any(e.startswith("V13:") and "(warning)" in e for e in errors)

    def test_v13_scripts_with_readme(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "journal-draft"
        skill_dir.mkdir()
        _touch_script(skill_dir / "scripts")
        (skill_dir / "README.md").write_text("# NAME\n")
        (skill_dir / "SKILL.md").touch()
        errors = lint_skill_meta(
            {"name": "journal-draft", "description": "desc"},
            skill_dir / "SKILL.md",
        )
        assert not any(e.startswith("V13:") for e in errors)

    def test_v13_no_scripts_dir(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "simple-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").touch()
        errors = lint_skill_meta(
            {"name": "simple-skill", "description": "desc"},
            skill_dir / "SKILL.md",
        )
        assert not any(e.startswith("V13:") for e in errors)


class TestV17AbsoluteWrites:
    def test_reports_each_absolute_or_home_pattern_as_warning(self) -> None:
        """Issue #10021 AC5."""
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "side_effects": {
                    "writes": ["/x", "~/x", "relative/x", "${ROOT}/x"],
                },
            },
            _path(),
        )
        v17 = [e for e in errors if e.startswith("V17:")]
        assert len(v17) == 2
        assert all(e.endswith("(warning)") for e in v17)
        assert any("'/x'" in e for e in v17)
        assert any("'~/x'" in e for e in v17)
        assert not any("relative/x" in e for e in v17)
        assert not any("${ROOT}/x" in e for e in v17)


class TestLintPass:
    def test_legacy_frontmatter_passes(self) -> None:
        errors = lint_skill_meta(
            {"name": "review", "description": "desc", "triggers": ["a"]},
            _path(),
        )
        assert errors == []


class TestLintV15V16:
    def test_v15_invalid_status_marker_words_one_error_line(self) -> None:
        """Issue #9757 AC1."""
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "produces": {
                    "status_markers": ["ACCEPTED", "REJECTED:", "ACCEPTED:X"],
                },
            },
            _path(),
        )
        v15 = [e for e in errors if e.startswith("V15:")]
        assert len(v15) == 1
        assert not v15[0].endswith("(warning)")
        assert "REJECTED:" in v15[0]
        assert "ACCEPTED:X" in v15[0]

    def test_v16_reserved_pipeline_status_declaration(self) -> None:
        """Issue #9757 AC2."""
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "produces": {"status_markers": ["DONE"]},
                "declarations": [{"name": "PIPELINE_STATUS", "payload": "text"}],
            },
            _path(),
        )
        v16 = [e for e in errors if e.startswith("V16:")]
        assert len(v16) == 1
        assert not v16[0].endswith("(warning)")
        assert (
            v16[0]
            == "V16: declarations must not use reserved name PIPELINE_STATUS"
        )

    def test_v15_silent_when_status_markers_absent(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "produces": {"content_type": "text/markdown"},
            },
            _path(),
        )
        assert not [e for e in errors if e.startswith("V15:")]

    def test_v15_non_list_status_markers_is_error(self) -> None:
        errors = lint_skill_meta(
            {
                "name": "review",
                "description": "desc",
                "produces": {"status_markers": "ACCEPTED"},
            },
            _path(),
        )
        v15 = [e for e in errors if e.startswith("V15:")]
        assert len(v15) == 1
        assert not v15[0].endswith("(warning)")

    def test_discover_excludes_skill_with_invalid_status_markers(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """AC4: V15 is an error; the skill is not discovered and the log names V15."""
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
        with caplog.at_level(logging.WARNING, logger="mltgnt.skill.loader"):
            skills = discover([tmp_path])
        assert "bad-markers" not in skills
        assert any("V15:" in r.message for r in caplog.records)

    def test_discover_excludes_skill_with_reserved_declaration_name(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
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
        with caplog.at_level(logging.WARNING, logger="mltgnt.skill.loader"):
            skills = discover([tmp_path])
        assert "bad-decl" not in skills
        assert any("V16:" in r.message for r in caplog.records)


def _skill_md(tmp_path: Path, name: str, extra_fm: str = "") -> Path:
    skill_dir = tmp_path / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        f"---\nname: {name}\ndescription: desc\n{extra_fm}---\n\n",
        encoding="utf-8",
    )
    return skill_md


def test_lint_skill_set_reports_v18_for_missing_producer(tmp_path: Path) -> None:
    """Issue #10030 AC1."""
    alpha_md = _skill_md(
        tmp_path,
        "alpha",
        "consumes:\n  - producer: missing\n",
    )
    alpha = build_meta(
        {"name": "alpha", "description": "desc", "consumes": [{"producer": "missing"}]},
        alpha_md,
    )
    findings = lint_skill_set({"alpha": alpha})
    assert findings == [
        (
            alpha_md.resolve(),
            "V18: consumes[0].producer 'missing' is not a skill in this tree",
        )
    ]


def test_lint_skill_set_accepts_existing_producer(tmp_path: Path) -> None:
    """Issue #10030 AC2."""
    alpha_md = _skill_md(
        tmp_path,
        "alpha",
        "consumes:\n  - producer: beta\n",
    )
    beta_md = _skill_md(tmp_path, "beta")
    alpha = build_meta(
        {"name": "alpha", "description": "desc", "consumes": [{"producer": "beta"}]},
        alpha_md,
    )
    beta = build_meta({"name": "beta", "description": "desc"}, beta_md)
    assert lint_skill_set({"alpha": alpha, "beta": beta}) == []


def test_lint_skill_set_reports_v19_for_missing_run_path(tmp_path: Path) -> None:
    """Issue #10103 AC11."""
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
    findings = lint_skill_set({"chat-log": meta})
    assert len(findings) == 1
    assert findings[0][0] == skill_md.resolve()
    assert findings[0][1].startswith("V19: commands[0].run path 'scripts/missing.py'")


def test_lint_skill_set_reports_v19_for_duplicate_command_name(
    tmp_path: Path,
) -> None:
    """Issue #10103 AC11."""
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
    findings = lint_skill_set({"alpha": alpha, "beta": beta})
    assert findings == [
        (
            beta_md.resolve(),
            "V19: commands[0].name 'shared-cmd' "
            "duplicates command declared in skill 'alpha'",
        )
    ]


def test_lint_skill_set_skips_empty_producer(tmp_path: Path) -> None:
    """Issue #10030 AC3."""
    alpha_md = _skill_md(
        tmp_path,
        "alpha",
        "consumes:\n  - producer: ''\n",
    )
    alpha = build_meta(
        {"name": "alpha", "description": "desc", "consumes": [{"producer": ""}]},
        alpha_md,
    )
    assert lint_skill_set({"alpha": alpha}) == []


class TestLintV7TypeOnly:
    """Issue #3179: V7 is type-check only (does not require files to exist)."""

    def _v1_fm(self, path_value: object) -> dict:
        return {
            "name": "review",
            "description": "desc",
            "skill_io": "v1",
            "produces": {"artifacts": [{"path": path_value, "role": "primary"}]},
        }

    def test_nikki_root_path_no_v7(self, tmp_path: Path) -> None:
        """AC-2: str path in ${NIKKI_ROOT}/... form passes type check"""
        skill_dir = tmp_path / "review"
        skill_dir.mkdir()
        skill_md = skill_dir / "SKILL.md"
        errors = lint_skill_meta(
            self._v1_fm("${NIKKI_ROOT}/tasks.md"), skill_md
        )
        assert not any(e.startswith("V7:") for e in errors)

    def test_missing_file_no_v7(self, tmp_path: Path) -> None:
        """AC-2: not-yet-created output paths do not fail V7 (no existence check)"""
        skill_dir = tmp_path / "review"
        skill_dir.mkdir()
        skill_md = skill_dir / "SKILL.md"
        errors = lint_skill_meta(self._v1_fm("missing.md"), skill_md)
        assert not any(e.startswith("V7:") for e in errors)

    def test_path_not_str_still_v7(self, tmp_path: Path) -> None:
        """AC-2: path: 42 (non-str) still fails V7 as before"""
        skill_dir = tmp_path / "review"
        skill_dir.mkdir()
        skill_md = skill_dir / "SKILL.md"
        errors = lint_skill_meta(self._v1_fm(42), skill_md)
        assert any(e.startswith("V7:") for e in errors)

"""mltgnt skill import-fence CLI."""

from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.cli.main import main


def _write_skill(tmp_path: Path, name: str) -> None:
    skill_dir = tmp_path / "skills" / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: desc\n---\n\n",
        encoding="utf-8",
    )


def _write_tools(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "tools.txt"
    path.write_text(content, encoding="utf-8")
    return path


def _write_ledger(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "ledger.txt"
    path.write_text(content, encoding="utf-8")
    return path


def _import_fence_args() -> list[str]:
    return [
        "skill",
        "import-fence",
        "skills",
        "--tools",
        "tools.txt",
        "--ledger",
        "ledger.txt",
        "--package",
        "hostpkg",
    ]


def test_unlisted_import_is_reported(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10174 AC1."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    scripts = tmp_path / "skills" / "alpha-skill" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "run.py").write_text("import hostpkg.secret\n", encoding="utf-8")
    _write_tools(tmp_path, "")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(_import_fence_args())
    assert exc.value.code == 1
    assert capsys.readouterr().out == (
        "ledger.txt: unlisted: alpha-skill hostpkg.secret\n"
    )


@pytest.mark.parametrize(
    ("source", "expected_lines"),
    [
        ("import hostpkg.mod.sub\n", ["ledger.txt: unlisted: alpha-skill hostpkg.mod\n"]),
        ("import hostpkg\n", ["ledger.txt: unlisted: alpha-skill hostpkg\n"]),
        (
            "from hostpkg.mod.sub import thing\n",
            ["ledger.txt: unlisted: alpha-skill hostpkg.mod\n"],
        ),
        (
            "from hostpkg import one, two\n",
            [
                "ledger.txt: unlisted: alpha-skill hostpkg.one\n",
                "ledger.txt: unlisted: alpha-skill hostpkg.two\n",
            ],
        ),
        ("from hostpkg import *\n", ["ledger.txt: unlisted: alpha-skill hostpkg\n"]),
        (
            "from . import sibling\nfrom .mod import x\n",
            [],
        ),
    ],
)
def test_import_forms_are_recorded(
    tmp_path: Path,
    monkeypatch,
    capsys,
    source: str,
    expected_lines: list[str],
) -> None:
    """Issue #10174 AC2."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    scripts = tmp_path / "skills" / "alpha-skill" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "run.py").write_text(source, encoding="utf-8")
    _write_tools(tmp_path, "")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(_import_fence_args())
    out = capsys.readouterr().out
    if expected_lines:
        assert exc.value.code == 1
        assert out == "".join(expected_lines)
    else:
        assert exc.value.code == 0
        assert out == ""


def test_tool_module_import_is_allowed(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10174 AC3."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    scripts = tmp_path / "skills" / "alpha-skill" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "run.py").write_text(
        "from toolslib import helper\nimport hostpkg.ok\n",
        encoding="utf-8",
    )
    _write_tools(tmp_path, "toolslib.helper\nhostpkg.ok\n")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "import-fence",
                "skills",
                "--tools",
                "tools.txt",
                "--ledger",
                "ledger.txt",
                "--package",
                "hostpkg",
                "--package",
                "toolslib",
            ]
        )
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_nested_script_and_python_shebang_are_read(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10174 AC4."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    scripts = tmp_path / "skills" / "alpha-skill" / "scripts"
    nested = scripts / "deep" / "nested"
    nested.mkdir(parents=True)
    (nested / "leaf.py").write_text("import hostpkg.nested\n", encoding="utf-8")
    (scripts / "runner").write_text(
        "#!/usr/bin/env python3\nimport hostpkg.runner\n",
        encoding="utf-8",
    )
    _write_tools(tmp_path, "")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(_import_fence_args())
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out == (
        "ledger.txt: unlisted: alpha-skill hostpkg.nested\n"
        "ledger.txt: unlisted: alpha-skill hostpkg.runner\n"
    )


def test_other_packages_are_ignored(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10174 AC5."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    scripts = tmp_path / "skills" / "alpha-skill" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "run.py").write_text(
        "import json\nimport mltgnt\nimport hostpkg.tracked\n",
        encoding="utf-8",
    )
    _write_tools(tmp_path, "")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(_import_fence_args())
    assert exc.value.code == 1
    assert capsys.readouterr().out == (
        "ledger.txt: unlisted: alpha-skill hostpkg.tracked\n"
    )


def test_all_listed_exits_zero(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10174 AC6."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    _write_skill(tmp_path, "beta-skill")
    scripts_a = tmp_path / "skills" / "alpha-skill" / "scripts"
    scripts_b = tmp_path / "skills" / "beta-skill" / "scripts"
    scripts_a.mkdir(parents=True)
    scripts_b.mkdir(parents=True)
    (scripts_a / "a.py").write_text("import hostpkg.one\n", encoding="utf-8")
    (scripts_b / "b.py").write_text("from hostpkg import two\n", encoding="utf-8")
    _write_tools(tmp_path, "hostpkg.one\n")
    _write_ledger(tmp_path, "beta-skill\thostpkg.two # trailing note\n")

    with pytest.raises(SystemExit) as exc:
        main(_import_fence_args())
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_stale_rows_are_reported(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10174 AC7."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    scripts = tmp_path / "skills" / "alpha-skill" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "run.py").write_text("import hostpkg.live\n", encoding="utf-8")
    _write_tools(tmp_path, "hostpkg.live\nhostpkg.gone-tool\n")
    _write_ledger(
        tmp_path,
        "beta-skill hostpkg.ghost\nalpha-skill hostpkg.live\n",
    )

    with pytest.raises(SystemExit) as exc:
        main(_import_fence_args())
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out == (
        "tools.txt:2: stale: hostpkg.gone-tool\n"
        "ledger.txt:1: stale: beta-skill hostpkg.ghost\n"
        "ledger.txt:2: stale: alpha-skill hostpkg.live\n"
    )


def test_malformed_and_duplicate_rows(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10174 AC8."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    scripts = tmp_path / "skills" / "alpha-skill" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "run.py").write_text(
        "import hostpkg.ok\nimport hostpkg.dup\n",
        encoding="utf-8",
    )
    _write_tools(
        tmp_path,
        "bad tools line\nhostpkg.dup\nhostpkg.dup\nhostpkg.unused\n",
    )
    _write_ledger(
        tmp_path,
        "only-one-token\nalpha-skill hostpkg.ok\nalpha-skill hostpkg.ok\n",
    )

    with pytest.raises(SystemExit) as exc:
        main(_import_fence_args())
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out == (
        "tools.txt:1: malformed: bad tools line\n"
        "tools.txt:3: duplicate: hostpkg.dup\n"
        "tools.txt:4: stale: hostpkg.unused\n"
        "ledger.txt:1: malformed: only-one-token\n"
        "ledger.txt:3: duplicate: alpha-skill hostpkg.ok\n"
    )


def test_unparsable_script_is_reported(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10174 AC9."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    scripts = tmp_path / "skills" / "alpha-skill" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "broken.py").write_text("def (\n", encoding="utf-8")
    _write_tools(tmp_path, "")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(_import_fence_args())
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out.startswith("skills/alpha-skill/scripts/broken.py: error: cannot parse: ")
    assert out.endswith("\n")


@pytest.mark.parametrize(
    "scenario",
    [
        "missing_skills_dir",
        "missing_tools",
        "missing_ledger",
        "no_skills",
    ],
)
def test_missing_input_or_empty_skill_tree_exits_two(
    tmp_path: Path, monkeypatch, scenario: str
) -> None:
    """Issue #10174 AC10."""
    monkeypatch.chdir(tmp_path)
    _write_tools(tmp_path, "")
    _write_ledger(tmp_path, "")
    if scenario == "missing_skills_dir":
        args = [
            "skill",
            "import-fence",
            "missing-skills",
            "--tools",
            "tools.txt",
            "--ledger",
            "ledger.txt",
            "--package",
            "hostpkg",
        ]
    elif scenario == "missing_tools":
        _write_skill(tmp_path, "alpha-skill")
        args = [
            "skill",
            "import-fence",
            "skills",
            "--tools",
            "missing-tools.txt",
            "--ledger",
            "ledger.txt",
            "--package",
            "hostpkg",
        ]
    elif scenario == "missing_ledger":
        _write_skill(tmp_path, "alpha-skill")
        args = [
            "skill",
            "import-fence",
            "skills",
            "--tools",
            "tools.txt",
            "--ledger",
            "missing-ledger.txt",
            "--package",
            "hostpkg",
        ]
    else:
        (tmp_path / "skills").mkdir()
        args = _import_fence_args()

    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_output_order_is_fixed(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10174 AC11."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    _write_skill(tmp_path, "beta-skill")
    scripts_a = tmp_path / "skills" / "alpha-skill" / "scripts"
    scripts_b = tmp_path / "skills" / "beta-skill" / "scripts"
    scripts_a.mkdir(parents=True)
    scripts_b.mkdir(parents=True)
    (scripts_a / "bad.py").write_text("def (\n", encoding="utf-8")
    (scripts_b / "run.py").write_text("import hostpkg.zeta\n", encoding="utf-8")
    _write_tools(tmp_path, "bad tool line\nhostpkg.stale-tool\n")
    _write_ledger(
        tmp_path,
        "bad-ledger\nalpha-skill hostpkg.stale-row\n",
    )

    with pytest.raises(SystemExit) as exc:
        main(_import_fence_args())
    assert exc.value.code == 1
    lines = capsys.readouterr().out.strip().split("\n")
    assert lines[0].startswith("skills/alpha-skill/scripts/bad.py: error: cannot parse:")
    assert lines[1] == "tools.txt:1: malformed: bad tool line"
    assert lines[2] == "tools.txt:2: stale: hostpkg.stale-tool"
    assert lines[3] == "ledger.txt:1: malformed: bad-ledger"
    assert lines[4] == "ledger.txt:2: stale: alpha-skill hostpkg.stale-row"
    assert lines[5] == "ledger.txt: unlisted: beta-skill hostpkg.zeta"

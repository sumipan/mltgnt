"""CLI tests for ``mltgnt skill import-fence``: ledgers, import forms, errors."""

from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.cli.main import main


def _run(capsys, *argv) -> tuple[int, str, str]:
    with pytest.raises(SystemExit) as exc:
        main([str(a) for a in argv])
    out = capsys.readouterr()
    return int(exc.value.code or 0), out.out, out.err


def _skills(tmp_path: Path, *names: str) -> Path:
    root = tmp_path / "skills"
    for name in names or ("alpha",):
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d\n---\nbody\n", encoding="utf-8"
        )
    return root


def _script(skills: Path, skill: str, rel: str, text: str) -> None:
    path = skills / skill / "scripts" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _lines(tmp_path: Path, name: str, *lines: str) -> Path:
    path = tmp_path / name
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def _fence(capsys, tmp_path, skills, *, tools=(), ledger=()):
    tools_path = _lines(tmp_path, "tools.txt", *tools)
    ledger_path = _lines(tmp_path, "ledger.txt", *ledger)
    status, out, err = _run(
        capsys,
        "skill",
        "import-fence",
        skills,
        "--tools",
        tools_path,
        "--ledger",
        ledger_path,
        "--package",
        "hostpkg",
    )
    return status, out.splitlines(), err, tools_path, ledger_path


# --- unlisted and accepted ----------------------------------------------------


def test_unlisted_host_import_is_reported(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import hostpkg.core\n")
    status, out, _, _, ledger = _fence(capsys, tmp_path, skills)
    assert status == 1
    assert out == [f"{ledger}: unlisted: alpha hostpkg.core"]


def test_no_host_imports_is_clean(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import json\nfrom os import path\n")
    status, out, _, _, _ = _fence(capsys, tmp_path, skills)
    assert status == 0 and out == []


def test_pair_in_violation_ledger_is_accepted(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import hostpkg.core\n")
    status, out, _, _, _ = _fence(
        capsys, tmp_path, skills, ledger=["alpha hostpkg.core"]
    )
    assert status == 0 and out == []


def test_module_in_tools_ledger_is_accepted(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import hostpkg.core\n")
    status, out, _, _, _ = _fence(capsys, tmp_path, skills, tools=["hostpkg.core"])
    assert status == 0 and out == []


def test_violation_ledger_pair_is_scoped_to_its_skill(tmp_path, capsys):
    skills = _skills(tmp_path, "alpha", "beta")
    _script(skills, "alpha", "x.py", "import hostpkg.core\n")
    _script(skills, "beta", "x.py", "import hostpkg.core\n")
    status, out, _, _, ledger = _fence(
        capsys, tmp_path, skills, ledger=["alpha hostpkg.core"]
    )
    assert status == 1
    assert out == [f"{ledger}: unlisted: beta hostpkg.core"]


def test_comments_and_blank_lines_are_ignored(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import hostpkg.core\n")
    status, out, _, _, _ = _fence(
        capsys,
        tmp_path,
        skills,
        ledger=["# note", "", "alpha hostpkg.core  # why"],
    )
    assert status == 0 and out == []


# --- stale lines --------------------------------------------------------------


def test_unused_tools_module_is_stale(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "print(1)\n")
    status, out, _, tools, _ = _fence(
        capsys, tmp_path, skills, tools=["# c", "hostpkg.gone"]
    )
    assert status == 1
    assert out == [f"{tools}:2: stale: hostpkg.gone"]


def test_unused_violation_pair_is_stale(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "print(1)\n")
    status, out, _, _, ledger = _fence(
        capsys, tmp_path, skills, ledger=["alpha hostpkg.gone"]
    )
    assert status == 1
    assert out == [f"{ledger}:1: stale: alpha hostpkg.gone"]


def test_violation_pair_also_in_tools_ledger_is_stale(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import hostpkg.core\n")
    status, out, _, _, ledger = _fence(
        capsys, tmp_path, skills, tools=["hostpkg.core"], ledger=["alpha hostpkg.core"]
    )
    assert status == 1
    assert out == [f"{ledger}:1: stale: alpha hostpkg.core"]


# --- import forms -------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "modules"),
    [
        ("import hostpkg.a.b as x\n", ["hostpkg.a"]),
        ("import hostpkg\n", ["hostpkg"]),
        ("from hostpkg.a.b import c\n", ["hostpkg.a"]),
        ("from hostpkg import a, b\n", ["hostpkg.a", "hostpkg.b"]),
        ("from hostpkg import *\n", ["hostpkg"]),
        ("from hostpkg.a import *\n", ["hostpkg"]),
        ("import hostpkg.a, json\n", ["hostpkg.a"]),
    ],
)
def test_import_forms_map_to_module_keys(tmp_path, capsys, code, modules):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", code)
    status, out, _, _, ledger = _fence(capsys, tmp_path, skills)
    assert status == 1
    assert out == [f"{ledger}: unlisted: alpha {m}" for m in modules]


def test_relative_and_foreign_imports_are_ignored(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(
        skills,
        "alpha",
        "x.py",
        "from . import hostpkg\nfrom .hostpkg import a\nimport otherpkg.a\n",
    )
    status, out, _, _, _ = _fence(capsys, tmp_path, skills)
    assert status == 0 and out == []


def test_non_python_files_are_skipped(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "run.sh", "import hostpkg.core\n")
    status, out, _, _, _ = _fence(capsys, tmp_path, skills)
    assert status == 0 and out == []


def test_aliased_and_from_imports_share_one_pair(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import hostpkg.a as p\nfrom hostpkg.a.b import c\n")
    status, out, _, _, ledger = _fence(capsys, tmp_path, skills)
    assert out == [f"{ledger}: unlisted: alpha hostpkg.a"]


# --- malformed, duplicate, syntax ---------------------------------------------


def test_tools_line_with_extra_tokens_is_malformed(tmp_path, capsys):
    skills = _skills(tmp_path)
    status, out, _, tools, _ = _fence(
        capsys, tmp_path, skills, tools=["# c", "hostpkg.a hostpkg.b"]
    )
    assert status == 1
    assert out == [f"{tools}:2: malformed: hostpkg.a hostpkg.b"]


@pytest.mark.parametrize("line", ["alpha", "alpha hostpkg.a extra"])
def test_violation_line_without_two_tokens_is_malformed(tmp_path, capsys, line):
    skills = _skills(tmp_path)
    status, out, _, _, ledger = _fence(capsys, tmp_path, skills, ledger=["# c", line])
    assert status == 1
    assert out == [f"{ledger}:2: malformed: {line}"]


def test_repeated_tools_line_is_duplicate(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import hostpkg.a\n")
    status, out, _, tools, _ = _fence(
        capsys, tmp_path, skills, tools=["hostpkg.a", "hostpkg.a"]
    )
    assert status == 1
    assert out == [f"{tools}:2: duplicate: hostpkg.a"]


def test_repeated_violation_pair_is_duplicate(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import hostpkg.a\n")
    status, out, _, _, ledger = _fence(
        capsys, tmp_path, skills, ledger=["alpha hostpkg.a", "alpha hostpkg.a"]
    )
    assert status == 1
    assert out == [f"{ledger}:2: duplicate: alpha hostpkg.a"]


def test_syntax_error_in_script_is_reported(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "def broken(:\n")
    status, out, _, _, _ = _fence(capsys, tmp_path, skills)
    assert status == 1
    assert len(out) == 1
    assert "scripts/x.py: error: cannot parse:" in out[0]


# --- configuration errors -----------------------------------------------------


def _config_error(capsys, skills, tools, ledger):
    status, _, err = _run(
        capsys,
        "skill",
        "import-fence",
        skills,
        "--tools",
        tools,
        "--ledger",
        ledger,
        "--package",
        "hostpkg",
    )
    assert status == 2
    assert "error[" in err and "hint:" in err


def test_missing_skills_dir_exits_two_with_hint(tmp_path, capsys):
    _config_error(
        capsys,
        tmp_path / "none",
        _lines(tmp_path, "tools.txt"),
        _lines(tmp_path, "ledger.txt"),
    )


def test_missing_tools_ledger_exits_two_with_hint(tmp_path, capsys):
    _config_error(
        capsys, _skills(tmp_path), tmp_path / "nope.txt", _lines(tmp_path, "ledger.txt")
    )


def test_missing_violation_ledger_exits_two_with_hint(tmp_path, capsys):
    _config_error(
        capsys, _skills(tmp_path), _lines(tmp_path, "tools.txt"), tmp_path / "nope.txt"
    )


def test_skills_dir_without_skills_exits_two_with_hint(tmp_path, capsys):
    empty = tmp_path / "skills"
    empty.mkdir()
    _config_error(
        capsys, empty, _lines(tmp_path, "tools.txt"), _lines(tmp_path, "ledger.txt")
    )

"""CLI tests for ``mltgnt skill portable``: stages, ledger, malformed lines, errors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mltgnt.cli.main import main


def _run(capsys, *argv) -> tuple[int, str, str]:
    with pytest.raises(SystemExit) as exc:
        main([str(a) for a in argv])
    out = capsys.readouterr()
    return int(exc.value.code or 0), out.out, out.err


def _skills(tmp_path: Path, *names: str, md_extra: str = "") -> Path:
    root = tmp_path / "skills"
    for name in names or ("alpha",):
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d\n{md_extra}---\nbody\n",
            encoding="utf-8",
        )
    return root


def _script(skills: Path, skill: str, rel: str, text: str) -> None:
    path = skills / skill / "scripts" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _ledger(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "ledger.txt"
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def _portable(capsys, skills, ledger, *, extra=()):
    status, out, err = _run(
        capsys,
        "skill",
        "portable",
        skills,
        "--ledger",
        ledger,
        "--package",
        "hostpkg",
        "--root-env",
        "HOST_ROOT",
        "--json",
        *extra,
    )
    payload = json.loads(out) if out.strip() else None
    return status, payload, err


def _stage(payload, skill: str) -> dict:
    return next(row for row in payload["skills"] if row["skill"] == skill)


def _codes(payload) -> list[str]:
    return [f["code"] for f in payload["findings"]]


def _stage_of(capsys, tmp_path, script_rel, text, name="alpha") -> int:
    skills = _skills(tmp_path)
    _script(skills, name, script_rel, text)
    _, payload, _ = _portable(capsys, skills, _ledger(tmp_path, f"{name} bound"))
    return _stage(payload, name)["stage"]


# --- parent climb -------------------------------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "from pathlib import Path\nR = Path(__file__).parents[2]\n",
        "from pathlib import Path\nR = Path(__file__).resolve().parent.parent.parent\n",
        "from pathlib import Path\ni = 1\nR = Path(__file__).parents[i]\n",
        "import os\nR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))\n",
        "import os\n"
        "R = os.path.dirname(os.path.dirname(os.path.dirname("
        "os.path.abspath(__file__))))\n",
    ],
)
def test_script_climbing_above_skill_is_stage_zero(tmp_path, capsys, code):
    assert _stage_of(capsys, tmp_path, "x.py", code) == 0


def test_parent_climb_reason_names_script(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "from pathlib import Path\nPath(__file__).parents[2]\n")
    _, payload, _ = _portable(capsys, skills, _ledger(tmp_path, "alpha bound"))
    assert "scripts/x.py: parent" in _stage(payload, "alpha")["reasons"]


@pytest.mark.parametrize(
    "code",
    [
        "from pathlib import Path\nR = Path(__file__).parent.parent\n",
        "from pathlib import Path\nR = Path(__file__).parents[1]\n",
        "import os\nR = os.path.dirname(os.path.dirname(__file__))\n",
    ],
)
def test_climb_inside_skill_stays_stage_two(tmp_path, capsys, code):
    assert _stage_of(capsys, tmp_path, "x.py", code) == 2


# --- host marks and stages ----------------------------------------------------


def test_skill_without_marks_is_stage_two(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "print('hi')\n")
    status, payload, _ = _portable(capsys, skills, _ledger(tmp_path))
    assert status == 0
    assert _stage(payload, "alpha")["stage"] == 2
    assert payload["findings"] == []


def test_host_import_only_in_host_module_is_stage_one(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "_host.py", "import hostpkg.core\n")
    _script(skills, "alpha", "x.py", "print('hi')\n")
    status, payload, _ = _portable(capsys, skills, _ledger(tmp_path))
    assert status == 0
    row = _stage(payload, "alpha")
    assert row["stage"] == 1 and row["listed"] is False
    assert "scripts/_host.py: import hostpkg.core" in row["reasons"]


def test_root_env_only_in_host_module_is_stage_one(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "_host.py", "import os\nos.environ['HOST_ROOT']\n")
    status, payload, _ = _portable(capsys, skills, _ledger(tmp_path))
    assert status == 0
    row = _stage(payload, "alpha")
    assert row["stage"] == 1
    assert "scripts/_host.py: env HOST_ROOT" in row["reasons"]


def test_host_import_in_other_script_is_stage_zero(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import hostpkg.core\n")
    status, payload, _ = _portable(capsys, skills, _ledger(tmp_path))
    assert status == 1
    assert _stage(payload, "alpha")["stage"] == 0


def test_host_mark_beside_host_module_still_stage_zero(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "_host.py", "import hostpkg.core\n")
    _script(skills, "alpha", "x.py", "import hostpkg.other\n")
    _, payload, _ = _portable(capsys, skills, _ledger(tmp_path, "alpha bound"))
    assert _stage(payload, "alpha")["stage"] == 0


def test_python_root_env_constant_is_stage_zero(tmp_path, capsys):
    assert _stage_of(capsys, tmp_path, "x.py", "NAME = 'HOST_ROOT'\n") == 0


@pytest.mark.parametrize("ref", ["$HOST_ROOT/data", "${HOST_ROOT}/data"])
def test_shell_root_env_reference_is_stage_zero(tmp_path, capsys, ref):
    assert _stage_of(capsys, tmp_path, "run.sh", f"#!/bin/sh\ncat {ref}\n") == 0


def test_shell_script_without_root_env_is_stage_two(tmp_path, capsys):
    assert _stage_of(capsys, tmp_path, "run.sh", "#!/bin/sh\ncat $OTHER/data\n") == 2


def test_extensions_frontmatter_is_stage_zero(tmp_path, capsys):
    skills = _skills(tmp_path, md_extra="extensions:\n  k: v\n")
    _, payload, _ = _portable(capsys, skills, _ledger(tmp_path, "alpha bound"))
    row = _stage(payload, "alpha")
    assert row["stage"] == 0 and "SKILL.md: extensions" in row["reasons"]


def test_absolute_path_in_skill_text_is_stage_zero(tmp_path, capsys):
    skills = _skills(tmp_path)
    (skills / "alpha" / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: d\n---\nsee /opt/host/data\n", encoding="utf-8"
    )
    _, payload, _ = _portable(capsys, skills, _ledger(tmp_path, "alpha bound"))
    row = _stage(payload, "alpha")
    assert row["stage"] == 0 and "SKILL.md: abspath /opt/host/data" in row["reasons"]


def test_unparsable_script_is_stage_zero_with_finding(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "def broken(:\n")
    status, payload, _ = _portable(capsys, skills, _ledger(tmp_path, "alpha bound"))
    assert status == 1
    assert _stage(payload, "alpha")["stage"] == 0
    assert "V24" in _codes(payload)
    assert any("cannot parse" in f["message"] for f in payload["findings"])


# --- from / aliased imports ---------------------------------------------------


@pytest.mark.parametrize(
    ("code", "module"),
    [
        ("import hostpkg.a.b as x\n", "hostpkg.a"),
        ("from hostpkg.a.b import c\n", "hostpkg.a"),
        ("from hostpkg import a, b\n", "hostpkg.a"),
        ("from hostpkg import a, b\n", "hostpkg.b"),
        ("from hostpkg import *\n", "hostpkg"),
    ],
)
def test_import_forms_share_module_key(tmp_path, capsys, code, module):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", code)
    _, payload, _ = _portable(capsys, skills, _ledger(tmp_path, "alpha bound"))
    assert f"scripts/x.py: import {module}" in _stage(payload, "alpha")["reasons"]


def test_relative_and_foreign_imports_are_not_host_marks(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "from . import hostpkg\nimport json\nfrom os import path\n")
    _, payload, _ = _portable(capsys, skills, _ledger(tmp_path))
    assert _stage(payload, "alpha")["stage"] == 2


# --- ledger -------------------------------------------------------------------


def test_listed_stage_zero_skill_is_not_a_violation(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import hostpkg.core\n")
    status, payload, _ = _portable(capsys, skills, _ledger(tmp_path, "alpha reason"))
    assert status == 0
    assert payload["findings"] == []
    assert _stage(payload, "alpha")["listed"] is True


def test_unlisted_stage_zero_skill_is_reported(tmp_path, capsys):
    skills = _skills(tmp_path, "alpha", "beta")
    _script(skills, "alpha", "x.py", "import hostpkg.core\n")
    status, payload, _ = _portable(capsys, skills, _ledger(tmp_path))
    assert status == 1
    assert _codes(payload) == ["V25"]
    message = payload["findings"][0]["message"]
    assert message.startswith("unlisted: alpha stage 0:")
    assert "import hostpkg.core" in message


def test_listed_stage_two_skill_is_stale_with_line_number(tmp_path, capsys):
    skills = _skills(tmp_path)
    ledger = _ledger(tmp_path, "# header", "alpha leftover")
    status, out, _ = _run(
        capsys, "skill", "portable", skills, "--ledger", ledger, "--package", "hostpkg"
    )
    assert status == 1
    assert f"{ledger}:2" in out and "V26" in out and "stale: alpha" in out


def test_listed_skill_missing_from_tree_is_stale(tmp_path, capsys):
    skills = _skills(tmp_path)
    status, payload, _ = _portable(capsys, skills, _ledger(tmp_path, "ghost reason"))
    assert status == 1
    assert _codes(payload) == ["V26"]
    assert payload["findings"][0]["message"] == "stale: ghost"


def test_listed_stage_one_skill_is_neither_stale_nor_unlisted(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "_host.py", "import hostpkg.core\n")
    status, payload, _ = _portable(capsys, skills, _ledger(tmp_path, "alpha reason"))
    assert status == 0
    assert payload["findings"] == []


def test_comments_and_blank_lines_in_ledger_are_ignored(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import hostpkg.core\n")
    ledger = _ledger(tmp_path, "# note", "", "alpha reason  # trailing")
    status, payload, _ = _portable(capsys, skills, ledger)
    assert status == 0 and payload["findings"] == []


def test_one_token_ledger_line_is_malformed_with_line_number(tmp_path, capsys):
    skills = _skills(tmp_path)
    ledger = _ledger(tmp_path, "# c", "alpha")
    status, out, _ = _run(
        capsys, "skill", "portable", skills, "--ledger", ledger, "--package", "hostpkg"
    )
    assert status == 1
    assert f"{ledger}:2" in out and "V27" in out and "malformed: alpha" in out


def test_repeated_skill_in_ledger_is_duplicate(tmp_path, capsys):
    skills = _skills(tmp_path)
    _script(skills, "alpha", "x.py", "import hostpkg.core\n")
    ledger = _ledger(tmp_path, "alpha one", "alpha two")
    status, payload, _ = _portable(capsys, skills, ledger)
    assert status == 1
    assert _codes(payload) == ["V28"]
    assert payload["findings"][0]["message"] == "duplicate: alpha"


# --- configuration errors -----------------------------------------------------


def test_missing_skills_dir_exits_two_with_hint(tmp_path, capsys):
    status, _, err = _run(
        capsys,
        "skill",
        "portable",
        tmp_path / "none",
        "--ledger",
        _ledger(tmp_path),
        "--package",
        "hostpkg",
    )
    assert status == 2
    assert "error[" in err and "hint:" in err


def test_missing_ledger_exits_two_with_hint(tmp_path, capsys):
    status, _, err = _run(
        capsys,
        "skill",
        "portable",
        _skills(tmp_path),
        "--ledger",
        tmp_path / "missing.txt",
        "--package",
        "hostpkg",
    )
    assert status == 2
    assert "error[" in err and "hint:" in err


def test_skills_dir_without_skills_exits_two_with_hint(tmp_path, capsys):
    empty = tmp_path / "skills"
    empty.mkdir()
    status, _, err = _run(
        capsys,
        "skill",
        "portable",
        empty,
        "--ledger",
        _ledger(tmp_path),
        "--package",
        "hostpkg",
    )
    assert status == 2
    assert "error[" in err and "hint:" in err


def test_turn_context_only_skill_is_stage_two(tmp_path, capsys):
    skills = _skills(tmp_path, md_extra="turn_context:\n  run: [git, status]\n")
    _, payload, _ = _portable(capsys, skills, _ledger(tmp_path))
    row = _stage(payload, "alpha")
    assert row["stage"] == 2
    assert row["reasons"] == []

"""CLI tests for ``mltgnt skill fence``: references, ledger, errors, order, JSON."""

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


def _skills(tmp_path: Path, *names: str) -> Path:
    root = tmp_path / "skills"
    for name in names or ("alpha", "beta"):
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d\n---\nbody\n", encoding="utf-8"
        )
    return root


def _ledger(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "ledger.txt"
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def _code(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / "code" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _fence(capsys, tmp_path, ledger, *codes, skills=None, extra=()):
    skills = skills if skills is not None else _skills(tmp_path)
    args = ["skill", "fence", skills, "--ledger", ledger]
    for code in codes:
        args += ["--code", code]
    return _run(capsys, *args, *extra)


# --- behavior 1: plain references -------------------------------------------


def test_constant_equal_to_skill_name_is_unlisted(tmp_path, capsys):
    code = _code(tmp_path, "a.py", 'X = "alpha"\n')
    status, out, _ = _fence(capsys, tmp_path, _ledger(tmp_path), code)
    assert status == 1
    assert "V20" in out and f"unlisted: {code.as_posix()} alpha" in out
    assert "beta" not in out


def test_constant_containing_skills_path_is_unlisted(tmp_path, capsys):
    code = _code(tmp_path, "a.py", 'P = "docs/skills/beta/SKILL.md"\n')
    status, out, _ = _fence(capsys, tmp_path, _ledger(tmp_path), code)
    assert status == 1
    assert f"unlisted: {code.as_posix()} beta" in out


def test_unrelated_constant_is_clean(tmp_path, capsys):
    code = _code(tmp_path, "a.py", 'X = "alphabet"\nY = "skills/gamma"\n')
    status, out, _ = _fence(capsys, tmp_path, _ledger(tmp_path), code)
    assert (status, out) == (0, "")


def test_docstrings_are_not_reported(tmp_path, capsys):
    code = _code(
        tmp_path,
        "a.py",
        '"""alpha"""\n\n\ndef f():\n    "beta"\n\n\nclass C:\n    "alpha"\n',
    )
    status, out, _ = _fence(capsys, tmp_path, _ledger(tmp_path), code)
    assert (status, out) == (0, "")


def test_non_python_shebang_uses_text_rule(tmp_path, capsys):
    code = _code(
        tmp_path,
        "run.sh",
        "#!/bin/sh\ncat skills/alpha/SKILL.md\necho 'beta'\necho gamma\n",
    )
    status, out, _ = _fence(capsys, tmp_path, _ledger(tmp_path), code)
    assert status == 1
    assert f"unlisted: {code.as_posix()} alpha" in out
    assert f"unlisted: {code.as_posix()} beta" in out


def test_non_python_text_rule_ignores_lookalikes(tmp_path, capsys):
    code = _code(tmp_path, "run.sh", "#!/bin/sh\nls myskills/alpha\nls skills/alphabet\n")
    status, out, _ = _fence(capsys, tmp_path, _ledger(tmp_path), code)
    assert (status, out) == (0, "")


def test_file_without_shebang_or_py_suffix_is_ignored(tmp_path, capsys):
    code = _code(tmp_path, "notes.txt", "skills/alpha\n")
    status, out, _ = _fence(capsys, tmp_path, _ledger(tmp_path), code)
    assert (status, out) == (0, "")


def test_shebang_python_without_suffix_is_parsed(tmp_path, capsys):
    code = _code(tmp_path, "tool", '#!/usr/bin/env python3\nX = "alpha"\n')
    status, out, _ = _fence(capsys, tmp_path, _ledger(tmp_path), code)
    assert status == 1 and f"unlisted: {code.as_posix()} alpha" in out


def test_directory_walk_skips_hidden_and_pycache(tmp_path, capsys):
    _code(tmp_path, "__pycache__/x.py", 'X = "alpha"\n')
    _code(tmp_path, ".hidden/y.py", 'X = "alpha"\n')
    sub = _code(tmp_path, "pkg/z.py", 'X = "beta"\n')
    status, out, _ = _fence(capsys, tmp_path, _ledger(tmp_path), tmp_path / "code")
    assert status == 1
    assert out.count("V20") == 1
    assert f"unlisted: {sub.as_posix()} beta" in out


# --- behavior 2: ledger -------------------------------------------------------


def test_ledger_pair_suppresses_reference(tmp_path, capsys):
    code = _code(tmp_path, "a.py", 'X = "alpha"\n')
    ledger = _ledger(tmp_path, f"{code.as_posix()} alpha  # allowed")
    status, out, _ = _fence(capsys, tmp_path, ledger, code)
    assert (status, out) == (0, "")


def test_ledger_pair_for_other_skill_does_not_suppress(tmp_path, capsys):
    code = _code(tmp_path, "a.py", 'X = "alpha"\n')
    ledger = _ledger(tmp_path, f"{code.as_posix()} beta")
    status, out, _ = _fence(capsys, tmp_path, ledger, code)
    assert status == 1
    assert "V21" in out and f"stale: {code.as_posix()} beta" in out
    assert "V20" in out and "alpha" in out


def test_ledger_stale_for_unknown_skill(tmp_path, capsys):
    code = _code(tmp_path, "a.py", 'X = "alpha"\n')
    ledger = _ledger(tmp_path, f"{code.as_posix()} ghost")
    status, out, _ = _fence(capsys, tmp_path, ledger, code)
    assert status == 1 and f"stale: {code.as_posix()} ghost" in out


def test_ledger_malformed_and_duplicate(tmp_path, capsys):
    code = _code(tmp_path, "a.py", 'X = "alpha"\n')
    pair = f"{code.as_posix()} alpha"
    ledger = _ledger(tmp_path, "# comment", "", "onlyonefield", pair, pair, "a b c")
    status, out, _ = _fence(capsys, tmp_path, ledger, code)
    lines = out.splitlines()
    assert status == 1
    assert len(lines) == 3
    assert f"{ledger}:3" in lines[0] and "V22" in lines[0] and "malformed: onlyonefield" in lines[0]
    assert f"{ledger}:5" in lines[1] and "V23" in lines[1] and f"duplicate: {pair}" in lines[1]
    assert f"{ledger}:6" in lines[2] and "V22" in lines[2] and "malformed: a b c" in lines[2]


# --- behavior 5: parse errors -------------------------------------------------


def test_syntax_error_reported_and_other_files_scanned(tmp_path, capsys):
    bad = _code(tmp_path, "bad.py", "def (:\n")
    good = _code(tmp_path, "good.py", 'X = "alpha"\n')
    status, out, _ = _fence(capsys, tmp_path, _ledger(tmp_path), tmp_path / "code")
    lines = out.splitlines()
    assert status == 1
    assert "V24" in lines[0] and bad.as_posix() in lines[0] and "cannot parse" in lines[0]
    assert any("V20" in ln and good.as_posix() in ln for ln in lines)


# --- behavior 6: configuration errors -----------------------------------------


def _assert_config_error(status, err):
    assert status == 2
    assert err.startswith("error[CONFIG_INVALID]: ")
    assert "\nhint: " in err


def test_missing_skills_dir(tmp_path, capsys):
    code = _code(tmp_path, "a.py", "x = 1\n")
    status, _, err = _fence(
        capsys, tmp_path, _ledger(tmp_path), code, skills=tmp_path / "nope"
    )
    _assert_config_error(status, err)
    assert "skills directory not found" in err


def test_missing_ledger(tmp_path, capsys):
    code = _code(tmp_path, "a.py", "x = 1\n")
    status, _, err = _fence(capsys, tmp_path, tmp_path / "nope.txt", code)
    _assert_config_error(status, err)
    assert "ledger file not found" in err


def test_missing_code_path(tmp_path, capsys):
    status, _, err = _fence(capsys, tmp_path, _ledger(tmp_path), tmp_path / "nope.py")
    _assert_config_error(status, err)
    assert "code path not found" in err


def test_skills_dir_without_skill_files(tmp_path, capsys):
    empty = tmp_path / "empty"
    (empty / "x").mkdir(parents=True)
    # SKILL.md two levels down is not counted
    (empty / "x" / "deep").mkdir()
    (empty / "x" / "deep" / "SKILL.md").write_text("---\nname: d\n---\n")
    code = _code(tmp_path, "a.py", "x = 1\n")
    status, _, err = _fence(capsys, tmp_path, _ledger(tmp_path), code, skills=empty)
    _assert_config_error(status, err)
    assert "no skills under" in err


# --- behavior 7: order and output ---------------------------------------------


def test_findings_order_and_text_format(tmp_path, capsys):
    bad = _code(tmp_path, "b_bad.py", "def (:\n")
    comp = _code(tmp_path, "c_comp.py", 'def f(n):\n    return "skills/" + n + "/SKILL.md"\n')
    zed = _code(tmp_path, "z.py", 'X = "beta"\nY = "alpha"\n')
    amy = _code(tmp_path, "a.py", 'X = "beta"\n')
    ledger = _ledger(tmp_path, "oops", f"{zed.as_posix()} ghost")
    status, out, _ = _fence(capsys, tmp_path, ledger, tmp_path / "code")
    lines = out.splitlines()
    assert status == 1
    codes = [ln.split(": ")[2] for ln in lines]
    assert codes == ["V24", "V29", "V22", "V21", "V20", "V20", "V20"]
    assert lines[0].startswith(f"{bad.as_posix()}: ")
    assert lines[1].startswith(f"{comp.as_posix()}:2: ")
    assert lines[2].startswith(f"{ledger}:1: ")
    assert lines[3].startswith(f"{ledger}:2: ")
    # V20 has no line number and is sorted by (path, skill)
    assert lines[4].startswith(f"{ledger}: ") and f"{amy.as_posix()} beta" in lines[4]
    assert f"{zed.as_posix()} alpha" in lines[5]
    assert f"{zed.as_posix()} beta" in lines[6]


def test_json_output(tmp_path, capsys):
    code = _code(tmp_path, "a.py", 'X = "alpha"\n')
    ledger = _ledger(tmp_path, "bad")
    status, out, _ = _fence(capsys, tmp_path, ledger, code, extra=["--json"])
    assert status == 1
    rows = json.loads(out)
    assert isinstance(rows, list) and len(rows) == 2
    assert [r["code"] for r in rows] == ["V22", "V20"]
    assert rows[0]["path"] == "1"
    assert rows[1]["message"] == f"unlisted: {code.as_posix()} alpha"
    assert all({"code", "path", "message"} <= set(r) for r in rows)


def test_json_output_empty_when_clean(tmp_path, capsys):
    code = _code(tmp_path, "a.py", "x = 1\n")
    status, out, _ = _fence(capsys, tmp_path, _ledger(tmp_path), code, extra=["--json"])
    assert status == 0 and json.loads(out) == []

"""Tests for mltgnt.skill.load_script."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

import mltgnt.skill
from mltgnt.skill import load_script
from mltgnt.skill.models import SkillLoadError


def _skill(root: Path, name: str, value: str, scripts: dict[str, str] | None = None) -> Path:
    d = root / name / "scripts"
    d.mkdir(parents=True)
    (d / "_host.py").write_text(f"VALUE = {value!r}\n")
    (d / "main.py").write_text("import _host\nSEEN = _host.VALUE\n")
    for fname, body in (scripts or {}).items():
        (d / fname).write_text(body)
    return d


def test_two_skills_each_see_own_host(tmp_path):
    a = _skill(tmp_path, "a", "A")
    b = _skill(tmp_path, "b", "B")
    assert load_script(a / "main.py").SEEN == "A"
    assert load_script(b / "main.py").SEEN == "B"


def test_same_skill_shares_host(tmp_path):
    d = _skill(tmp_path, "a", "A", {"other.py": "import _host\n"})
    m1 = load_script(d / "main.py")
    m2 = load_script(d / "other.py")
    assert m1._host is m2._host


def test_restores_state_on_success(tmp_path):
    d = _skill(tmp_path, "a", "A")
    path = list(sys.path)
    load_script(d / "main.py")
    assert sys.path == path
    assert "_host" not in sys.modules


def test_restores_state_on_error(tmp_path):
    d = _skill(tmp_path, "a", "A", {"bad.py": "import _host\nraise RuntimeError('boom')\n"})
    path = list(sys.path)
    with pytest.raises(RuntimeError, match="boom"):
        load_script(d / "bad.py")
    assert sys.path == path
    assert "_host" not in sys.modules


def test_unrelated_host_entry_preserved(tmp_path):
    d = _skill(tmp_path, "a", "A")
    sentinel = object()
    sys.modules["_host"] = sentinel  # type: ignore[assignment]
    try:
        load_script(d / "main.py")
        assert sys.modules["_host"] is sentinel
    finally:
        del sys.modules["_host"]


def test_sibling_helper(tmp_path):
    d = _skill(
        tmp_path, "a", "A",
        {"helper.py": "X = 3\n", "uses.py": "import helper\nGOT = helper.X\n"},
    )
    assert load_script(d / "uses.py").GOT == 3


def test_missing_file(tmp_path):
    with pytest.raises(SkillLoadError) as ei:
        load_script(tmp_path / "scripts" / "nope.py")
    assert ei.value.code == "SKILL_SCRIPT_NOT_FOUND"
    assert ei.value.hint


def test_outside_scripts(tmp_path):
    f = tmp_path / "x.py"
    f.write_text("")
    with pytest.raises(SkillLoadError) as ei:
        load_script(f)
    assert ei.value.code == "SKILL_SCRIPT_OUTSIDE_SCRIPTS"
    assert ei.value.hint


def test_public_export():
    assert "load_script" in mltgnt.skill.__all__
    assert "imports that run later" in (load_script.__doc__ or "").lower().replace("\n", " ")

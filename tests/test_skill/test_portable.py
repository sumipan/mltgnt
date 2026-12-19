"""Portable skill stage checks (Issue #10469)."""

from __future__ import annotations

from pathlib import Path

from mltgnt.skill._portable import check_portable


def _skills_root(tmp_path: Path) -> Path:
    root = tmp_path / "skills"
    root.mkdir()
    return root


def _write_skill(
    skills_dir: Path,
    name: str,
    *,
    skill_md: str | None = None,
    scripts: dict[str, str] | None = None,
) -> Path:
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True)
    body = skill_md or f"---\nname: {name}\ndescription: desc\n---\n\n"
    (skill_dir / "SKILL.md").write_text(body, encoding="utf-8")
    if scripts:
        for rel, content in scripts.items():
            path = skill_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    return skill_dir


def _ledger(tmp_path: Path, content: str = "") -> Path:
    path = tmp_path / "ledger.txt"
    path.write_text(content, encoding="utf-8")
    return path


def test_parent_above_skill_depth_is_stage_zero(tmp_path: Path) -> None:
    """Issue #10469 AC4."""
    skills = _skills_root(tmp_path)
    _write_skill(
        skills,
        "alpha",
        scripts={
            "scripts/a.py": (
                "from pathlib import Path\n"
                "ROOT = Path(__file__).resolve().parents[3]\n"
            ),
        },
    )
    stages, _ = check_portable(
        skills, _ledger(tmp_path), ["hostpkg"], [], ledger_ref="ledger.txt"
    )
    assert len(stages) == 1
    assert stages[0].stage == 0
    assert "scripts/a.py: parent" in stages[0].reasons


def test_parent_at_skill_depth_is_stage_two(tmp_path: Path) -> None:
    """Issue #10469 AC5."""
    skills = _skills_root(tmp_path)
    _write_skill(
        skills,
        "alpha",
        scripts={
            "scripts/a.py": (
                "from pathlib import Path\n"
                "HERE = Path(__file__).resolve().parents[1]\n"
            ),
        },
    )
    stages, _ = check_portable(
        skills, _ledger(tmp_path), ["hostpkg"], [], ledger_ref="ledger.txt"
    )
    assert stages[0].stage == 2
    assert stages[0].reasons == ()


def test_abspath_in_skill_md_is_stage_zero(tmp_path: Path) -> None:
    """Issue #10469 AC6."""
    skills = _skills_root(tmp_path)
    _write_skill(
        skills,
        "alpha",
        skill_md=(
            "---\nname: alpha\ndescription: desc\n---\n\n"
            "See `/data/x.md` for details.\n"
        ),
    )
    stages, _ = check_portable(
        skills, _ledger(tmp_path), ["hostpkg"], [], ledger_ref="ledger.txt"
    )
    assert stages[0].stage == 0
    assert "SKILL.md: abspath /data/x.md" in stages[0].reasons


def test_non_abspath_markers_are_stage_two(tmp_path: Path) -> None:
    """Issue #10469 AC7."""
    skills = _skills_root(tmp_path)
    _write_skill(
        skills,
        "alpha",
        skill_md=(
            "---\nname: alpha\ndescription: desc\n---\n\n"
            "${NOTES_ROOT}/x.md\n"
            "https://example.com/a/b\n"
            "/brushup\n"
        ),
    )
    stages, _ = check_portable(
        skills, _ledger(tmp_path), ["hostpkg"], [], ledger_ref="ledger.txt"
    )
    assert stages[0].stage == 2


def test_extensions_frontmatter_is_stage_zero(tmp_path: Path) -> None:
    """Issue #10469 AC8."""
    skills = _skills_root(tmp_path)
    _write_skill(
        skills,
        "alpha",
        skill_md=(
            "---\nname: alpha\ndescription: desc\n"
            "extensions: {}\n"
            "---\n\n"
        ),
    )
    stages, _ = check_portable(
        skills, _ledger(tmp_path), ["hostpkg"], [], ledger_ref="ledger.txt"
    )
    assert stages[0].stage == 0
    assert "SKILL.md: extensions" in stages[0].reasons


def test_root_env_in_script_is_stage_zero(tmp_path: Path) -> None:
    """Issue #10469 AC9."""
    skills = _skills_root(tmp_path)
    _write_skill(
        skills,
        "alpha",
        scripts={
            "scripts/a.py": 'import os\nROOT = os.environ["EXAMPLE_ROOT"]\n',
        },
    )
    stages, _ = check_portable(
        skills,
        _ledger(tmp_path),
        ["hostpkg"],
        ["EXAMPLE_ROOT"],
        ledger_ref="ledger.txt",
    )
    assert stages[0].stage == 0
    assert "scripts/a.py: env EXAMPLE_ROOT" in stages[0].reasons


def test_root_env_via_environ_get_is_stage_zero(tmp_path: Path) -> None:
    skills = _skills_root(tmp_path)
    _write_skill(
        skills,
        "alpha",
        scripts={
            "scripts/a.py": 'import os\nROOT = os.environ.get("EXAMPLE_ROOT")\n',
        },
    )
    stages, _ = check_portable(
        skills,
        _ledger(tmp_path),
        ["hostpkg"],
        ["EXAMPLE_ROOT"],
        ledger_ref="ledger.txt",
    )
    assert stages[0].stage == 0
    assert "scripts/a.py: env EXAMPLE_ROOT" in stages[0].reasons


def test_root_env_via_getenv_is_stage_zero(tmp_path: Path) -> None:
    skills = _skills_root(tmp_path)
    _write_skill(
        skills,
        "alpha",
        scripts={
            "scripts/a.py": 'import os\nROOT = os.getenv("EXAMPLE_ROOT")\n',
        },
    )
    stages, _ = check_portable(
        skills,
        _ledger(tmp_path),
        ["hostpkg"],
        ["EXAMPLE_ROOT"],
        ledger_ref="ledger.txt",
    )
    assert stages[0].stage == 0
    assert "scripts/a.py: env EXAMPLE_ROOT" in stages[0].reasons


def test_unparseable_script_is_stage_zero(tmp_path: Path) -> None:
    skills = _skills_root(tmp_path)
    _write_skill(
        skills,
        "alpha",
        scripts={"scripts/a.py": "def broken(\n"},
    )
    stages, _ = check_portable(
        skills, _ledger(tmp_path), ["hostpkg"], [], ledger_ref="ledger.txt"
    )
    assert stages[0].stage == 0
    assert any(r.endswith(": cannot parse") for r in stages[0].reasons)


def test_dot_prefixed_script_file_is_not_scanned(tmp_path: Path) -> None:
    skills = _skills_root(tmp_path)
    _write_skill(
        skills,
        "alpha",
        scripts={
            "scripts/.hidden.py": 'import os\nROOT = os.environ["EXAMPLE_ROOT"]\n',
        },
    )
    stages, _ = check_portable(
        skills,
        _ledger(tmp_path),
        ["hostpkg"],
        ["EXAMPLE_ROOT"],
        ledger_ref="ledger.txt",
    )
    assert stages[0].stage == 2
    assert stages[0].reasons == ()


def test_host_shim_only_imports_is_stage_one(tmp_path: Path) -> None:
    """Issue #10469 AC10."""
    skills = _skills_root(tmp_path)
    _write_skill(
        skills,
        "alpha",
        scripts={
            "scripts/_host.py": "import hostpkg.x\n",
            "scripts/a.py": "from _host import x\n",
        },
    )
    stages, _ = check_portable(
        skills, _ledger(tmp_path), ["hostpkg"], [], ledger_ref="ledger.txt"
    )
    assert stages[0].stage == 1
    assert stages[0].reasons == ("scripts/_host.py: import hostpkg.x",)

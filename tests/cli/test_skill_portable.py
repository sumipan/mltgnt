"""mltgnt skill portable CLI (Issue #10469)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mltgnt.cli.main import main


def _write_skill(tmp_path: Path, name: str, scripts: dict[str, str] | None = None) -> None:
    skill_dir = tmp_path / "skills" / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: desc\n---\n\n",
        encoding="utf-8",
    )
    if scripts:
        for rel, content in scripts.items():
            path = skill_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")


def _write_ledger(tmp_path: Path, content: str) -> Path:
    ledger = tmp_path / "ledger.txt"
    ledger.write_text(content, encoding="utf-8")
    return ledger


def _portable_args(*, extra: list[str] | None = None) -> list[str]:
    args = [
        "skill",
        "portable",
        "skills",
        "--ledger",
        "ledger.txt",
        "--package",
        "hostpkg",
    ]
    if extra:
        args.extend(extra)
    return args


def test_unlisted_non_portable_skill_reports_v25(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10469 AC1."""
    monkeypatch.chdir(tmp_path)
    _write_skill(
        tmp_path,
        "alpha",
        scripts={"scripts/a.py": "import hostpkg.x\n"},
    )
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(_portable_args())
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "V25" in out
    assert "alpha" in out
    assert "scripts/a.py: import hostpkg.x" in out


def test_listed_skill_exits_zero(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10469 AC2."""
    monkeypatch.chdir(tmp_path)
    _write_skill(
        tmp_path,
        "alpha",
        scripts={"scripts/a.py": "import hostpkg.x\n"},
    )
    _write_ledger(tmp_path, "alpha uses host package\n")

    with pytest.raises(SystemExit) as exc:
        main(_portable_args())
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_stale_portable_skill_on_ledger_reports_v26(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10469 AC3."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "beta")
    _write_ledger(tmp_path, "beta already portable\n")

    with pytest.raises(SystemExit) as exc:
        main(_portable_args())
    assert exc.value.code == 1
    assert capsys.readouterr().out == "ledger.txt:1: error: V26: stale: beta\n"


def test_json_output_includes_stages_and_findings(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10469 AC13."""
    monkeypatch.chdir(tmp_path)
    _write_skill(
        tmp_path,
        "alpha",
        scripts={"scripts/a.py": "import hostpkg.x\n"},
    )
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit):
        main(_portable_args(extra=["--json"]))
    payload = json.loads(capsys.readouterr().out)
    assert "skills" in payload
    assert "findings" in payload
    alpha = next(row for row in payload["skills"] if row["skill"] == "alpha")
    assert alpha["stage"] == 0
    assert alpha["listed"] is False
    assert "reasons" in alpha


def test_malformed_ledger_line_reports_v27(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10469 AC14."""
    monkeypatch.chdir(tmp_path)
    _write_skill(
        tmp_path,
        "alpha",
        scripts={"scripts/a.py": "import hostpkg.x\n"},
    )
    _write_ledger(tmp_path, "alpha\n")

    with pytest.raises(SystemExit) as exc:
        main(_portable_args())
    assert exc.value.code == 1
    assert "V27: malformed: alpha" in capsys.readouterr().out


def test_duplicate_ledger_skill_reports_v28(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10469 AC15."""
    monkeypatch.chdir(tmp_path)
    _write_skill(
        tmp_path,
        "alpha",
        scripts={"scripts/a.py": "import hostpkg.x\n"},
    )
    _write_ledger(tmp_path, "alpha first reason\nalpha second reason\n")

    with pytest.raises(SystemExit) as exc:
        main(_portable_args())
    assert exc.value.code == 1
    assert capsys.readouterr().out == (
        "ledger.txt:2: error: V28: duplicate: alpha\n"
    )

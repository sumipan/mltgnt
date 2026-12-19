"""mltgnt persona fence CLI (Issue #10420)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.cli.main import main


def _write_persona(
    tmp_path: Path,
    name: str,
    *,
    aliases: list[str] | None = None,
) -> None:
    personas = tmp_path / "personas"
    personas.mkdir(exist_ok=True)
    alias_yaml = ""
    if aliases is not None:
        alias_yaml = f"  aliases: [{', '.join(aliases)}]\n"
    (personas / f"{name}.md").write_text(
        f"---\npersona:\n  name: {name}\n{alias_yaml}---\n\n",
        encoding="utf-8",
    )


def _write_ledger(tmp_path: Path, content: str) -> Path:
    ledger = tmp_path / "ledger.txt"
    ledger.write_text(content, encoding="utf-8")
    return ledger


def _run_fence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    if not (tmp_path / "personas" / "alpha.md").exists():
        _write_persona(tmp_path, "alpha", aliases=["al"])


def test_exact_name_is_unlisted(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10420 AC1."""
    _run_fence(tmp_path, monkeypatch)
    host = tmp_path / "host"
    host.mkdir()
    (host / "app.py").write_text('NAME = "alpha"\n', encoding="utf-8")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "persona",
                "fence",
                "personas",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 1
    assert capsys.readouterr().out == (
        "ledger.txt: unlisted: host/app.py alpha\n"
    )


def test_md_path_part_is_unlisted(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10420 AC2."""
    _run_fence(tmp_path, monkeypatch)
    host = tmp_path / "host"
    host.mkdir()
    (host / "a.py").write_text('P = "personas/alpha.md"\n', encoding="utf-8")
    (host / "b.py").write_text('P = "memory/alpha/log.md"\n', encoding="utf-8")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "persona",
                "fence",
                "personas",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 1
    assert capsys.readouterr().out == (
        "ledger.txt: unlisted: host/a.py alpha\n"
        "ledger.txt: unlisted: host/b.py alpha\n"
    )


def test_ledger_row_allows_reference(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10420 AC3."""
    _run_fence(tmp_path, monkeypatch)
    host = tmp_path / "host"
    host.mkdir()
    (host / "app.py").write_text('NAME = "alpha"\n', encoding="utf-8")
    _write_ledger(tmp_path, "host/app.py alpha  # reason\n")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "persona",
                "fence",
                "personas",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_unused_ledger_row_is_stale(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10420 AC4."""
    _run_fence(tmp_path, monkeypatch)
    host = tmp_path / "host"
    host.mkdir()
    (host / "app.py").write_text("X = 1\n", encoding="utf-8")
    _write_ledger(tmp_path, "host/app.py alpha\n")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "persona",
                "fence",
                "personas",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 1
    assert capsys.readouterr().out == (
        "ledger.txt:1: stale: host/app.py alpha\n"
    )


def test_aliases_are_not_matched(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10420 AC5."""
    _run_fence(tmp_path, monkeypatch)
    host = tmp_path / "host"
    host.mkdir()
    (host / "app.py").write_text('A = "al"\n', encoding="utf-8")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "persona",
                "fence",
                "personas",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_docstring_and_comment_are_skipped(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10420 AC6."""
    _run_fence(tmp_path, monkeypatch)
    host = tmp_path / "host"
    host.mkdir()
    (host / "app.py").write_text(
        '"""alpha"""\n'
        "# alpha\n"
        "def fn():\n"
        '    """alpha"""\n'
        "    pass\n",
        encoding="utf-8",
    )
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "persona",
                "fence",
                "personas",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_excluded_stem_is_not_a_name(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10420 AC7."""
    _run_fence(tmp_path, monkeypatch)
    _write_persona(tmp_path, "sample")
    host = tmp_path / "host"
    host.mkdir()
    (host / "app.py").write_text('S = "sample"\n', encoding="utf-8")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "persona",
                "fence",
                "personas",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_shell_bare_filename_md_in_prose_is_ignored(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10420 AC9 (cp2): shebang scripts match path-style .md refs only."""
    _run_fence(tmp_path, monkeypatch)
    host = tmp_path / "host"
    host.mkdir()
    (host / "x.sh").write_text(
        "#!/bin/sh\n"
        'echo "see alpha.md for details"\n',
        encoding="utf-8",
    )
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "persona",
                "fence",
                "personas",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_shell_script_reference_is_unlisted(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10420 AC8."""
    _run_fence(tmp_path, monkeypatch)
    host = tmp_path / "host"
    host.mkdir()
    (host / "run.sh").write_text(
        "#!/bin/sh\n"
        "cat personas/alpha.md\n",
        encoding="utf-8",
    )
    (host / "b.sh").write_text(
        '#!/bin/sh\n'
        'echo "alpha"\n',
        encoding="utf-8",
    )
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "persona",
                "fence",
                "personas",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 1
    assert capsys.readouterr().out == (
        "ledger.txt: unlisted: host/b.sh alpha\n"
        "ledger.txt: unlisted: host/run.sh alpha\n"
    )


@pytest.mark.parametrize(
    "setup",
    [
        "missing_persona_dir",
        "no_persona_md",
        "missing_ledger",
    ],
)
def test_bad_inputs_exit_2(
    tmp_path: Path,
    monkeypatch,
    capsys,
    setup: str,
) -> None:
    """Issue #10420 AC9."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "host").mkdir()
    ledger_arg = "ledger.txt"
    if setup == "no_persona_md":
        (tmp_path / "personas").mkdir()
        _write_ledger(tmp_path, "")
    elif setup == "missing_ledger":
        _write_persona(tmp_path, "alpha", aliases=["al"])
        ledger_arg = "missing-ledger.txt"

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "persona",
                "fence",
                "personas",
                "--ledger",
                ledger_arg,
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert any(line.startswith("error[") for line in err.splitlines())


def test_help_exits_0(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10420 AC10."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["persona", "fence", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--ledger" in out
    assert "--code" in out

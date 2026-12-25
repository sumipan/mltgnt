"""CLI tests for ``mltgnt persona fence``: scan, ledger comparison and ordering."""

from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.cli.main import main
from mltgnt.exceptions import ConfigError
from mltgnt.persona._fence import check_persona_fence


def _run(capsys, *argv) -> tuple[int, str, str]:
    with pytest.raises(SystemExit) as exc:
        main([str(a) for a in argv])
    out = capsys.readouterr()
    return int(exc.value.code or 0), out.out, out.err


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "personas").mkdir()
    for name in ("alice", "bob"):
        (tmp_path / "personas" / f"{name}.md").write_text("x\n", encoding="utf-8")
    (tmp_path / "code").mkdir()
    (tmp_path / "ledger.txt").write_text("", encoding="utf-8")
    return tmp_path


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _ledger(root: Path, *rows: str) -> None:
    (root / "ledger.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _fence(capsys, *extra_code):
    return _run(
        capsys,
        "persona",
        "fence",
        "personas",
        "--ledger",
        "ledger.txt",
        "--code",
        "code",
        *[a for p in extra_code for a in ("--code", p)],
    )


# --- python string references -------------------------------------------------


def test_python_string_references_are_unlisted(env, capsys):
    _write(
        env,
        "code/app.py",
        '"""Module doc mentioning carol."""\n'
        'A = "alice"\n'
        'B = "personas/alice.md"\n'
        'C = "personas/bob"\n'
        'D = "xalice_bot"\n',
    )
    status, out, _ = _fence(capsys)
    assert status == 1
    assert out.splitlines() == [
        "ledger.txt: unlisted: code/app.py alice",
        "ledger.txt: unlisted: code/app.py bob",
    ]


def test_docstring_names_not_reported(env, capsys):
    (env / "personas" / "carol.md").write_text("x\n", encoding="utf-8")
    _write(env, "code/app.py", '"""carol"""\n\n\ndef f():\n    """bob"""\n')
    status, out, _ = _fence(capsys)
    assert (status, out) == (0, "")


def test_listed_places_are_clean(env, capsys):
    _write(env, "code/app.py", 'A = "alice"\nB = "bob"\n')
    _ledger(env, "# comment", "", "code/app.py alice", "code/app.py bob")
    status, out, _ = _fence(capsys)
    assert (status, out) == (0, "")


# --- ledger problems ----------------------------------------------------------


def test_ledger_problems(env, capsys):
    _write(env, "code/app.py", 'A = "alice"\n')
    _ledger(
        env,
        "code/app.py alice",  # 1 ok
        "code/other.py alice",  # 2 stale: no reference
        "code/app.py ghost",  # 3 stale: not a persona
        "code/app.py alice extra",  # 4 malformed
        "code/app.py alice",  # 5 duplicate
    )
    status, out, _ = _fence(capsys)
    assert status == 1
    assert out.splitlines() == [
        "ledger.txt:2: stale: code/other.py alice",
        "ledger.txt:3: stale: code/app.py ghost",
        "ledger.txt:4: malformed: code/app.py alice extra",
        "ledger.txt:5: duplicate: code/app.py alice",
    ]


# --- output order -------------------------------------------------------------


def test_output_order(env, capsys):
    _write(env, "code/bad.py", "def (:\n")
    _write(env, "code/b.py", 'A = "bob"\nB = "alice"\n')
    _write(env, "code/a.py", 'A = "bob"\nB = "alice"\n')
    _ledger(
        env,
        "code/zzz.py bob",  # 1 stale
        "code/a.py alice",  # 2 ok
        "one two three",  # 3 malformed
        "code/a.py alice",  # 4 duplicate
        "code/gone.py alice",  # 5 stale
    )
    status, out, _ = _fence(capsys)
    lines = out.splitlines()
    assert status == 1
    assert len(lines) == 8
    assert lines[0].startswith("code/bad.py: error: cannot parse: ")
    assert lines[1:5] == [
        "ledger.txt:1: stale: code/zzz.py bob",
        "ledger.txt:3: malformed: one two three",
        "ledger.txt:4: duplicate: code/a.py alice",
        "ledger.txt:5: stale: code/gone.py alice",
    ]
    assert lines[5:] == [
        "ledger.txt: unlisted: code/a.py bob",
        "ledger.txt: unlisted: code/b.py alice",
        "ledger.txt: unlisted: code/b.py bob",
    ]


# --- configuration errors -----------------------------------------------------


def test_missing_persona_dir(env, capsys):
    status, out, _ = _run(
        capsys, "persona", "fence", "nope", "--ledger", "ledger.txt", "--code", "code"
    )
    assert status != 0
    assert out == ""


def test_persona_dir_without_md(env, capsys):
    (env / "empty").mkdir()
    status, out, _ = _run(
        capsys, "persona", "fence", "empty", "--ledger", "ledger.txt", "--code", "code"
    )
    assert status != 0
    assert out == ""


def test_missing_ledger(env, capsys):
    status, out, _ = _run(
        capsys, "persona", "fence", "personas", "--ledger", "nope.txt", "--code", "code"
    )
    assert status != 0
    assert out == ""


def test_missing_code_path(env, capsys):
    status, out, _ = _fence(capsys, "missing")
    assert status != 0
    assert out == ""


def test_code_refs_length_mismatch(env):
    with pytest.raises(ConfigError):
        check_persona_fence(
            Path("personas"),
            Path("ledger.txt"),
            [Path("code")],
            code_refs=["code", "extra"],
        )


# --- parse errors -------------------------------------------------------------


def test_parse_error_does_not_stop_scan(env, capsys):
    _write(env, "code/bad.py", 'x = "bob"\ndef (:\n')
    _write(env, "code/good.py", 'A = "alice"\n')
    status, out, _ = _fence(capsys)
    lines = out.splitlines()
    assert status == 1
    assert len(lines) == 2
    assert lines[0].startswith("code/bad.py: error: cannot parse: ")
    assert lines[1] == "ledger.txt: unlisted: code/good.py alice"


# --- files that are not Python ------------------------------------------------


def test_shebang_script_is_text_searched(env, capsys):
    _write(env, "code/run", "#!/bin/sh\necho 'alice'\ncat /x/bob.md\n")
    status, out, _ = _fence(capsys)
    assert status == 1
    assert out.splitlines() == [
        "ledger.txt: unlisted: code/run alice",
        "ledger.txt: unlisted: code/run bob",
    ]


def test_shebang_text_match_requires_boundary(env, capsys):
    _write(env, "code/run", "#!/bin/sh\ncat /x/bob.mdx\necho xalice\n")
    status, out, _ = _fence(capsys)
    assert (status, out) == (0, "")


def test_plain_file_without_shebang_is_skipped(env, capsys):
    _write(env, "code/notes.txt", '"alice"\n')
    status, out, _ = _fence(capsys)
    assert (status, out) == (0, "")


def test_pycache_and_hidden_dirs_are_skipped(env, capsys):
    _write(env, "code/__pycache__/m.py", 'A = "alice"\n')
    _write(env, "code/.hidden/m.py", 'A = "bob"\n')
    status, out, _ = _fence(capsys)
    assert (status, out) == (0, "")


def test_code_given_as_file_is_reported_as_given(env, capsys):
    _write(env, "single.py", 'A = "alice"\n')
    status, out, _ = _run(
        capsys,
        "persona",
        "fence",
        "personas",
        "--ledger",
        "ledger.txt",
        "--code",
        "single.py",
    )
    assert status == 1
    assert out.splitlines() == ["ledger.txt: unlisted: single.py alice"]

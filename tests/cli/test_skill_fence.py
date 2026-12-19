"""mltgnt skill fence CLI (Issue #10091)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mltgnt.cli.main import main
from mltgnt.skill.rules import FENCE_RULES, SET_RULES, SKILL_RULES


def _write_skill(tmp_path: Path, name: str) -> None:
    skill_dir = tmp_path / "skills" / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: desc\n---\n\n",
        encoding="utf-8",
    )


def _write_ledger(tmp_path: Path, content: str) -> Path:
    ledger = tmp_path / "ledger.txt"
    ledger.write_text(content, encoding="utf-8")
    return ledger


def test_exact_string_value_is_unlisted(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10091 AC1."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "app.py").write_text('NAME = "alpha-skill"\n', encoding="utf-8")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out == (
        "ledger.txt: error: V20: unlisted: host/app.py alpha-skill\n"
    )


def test_skills_path_in_string_value_is_unlisted(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10091 AC2."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "app.py").write_text(
        'PATH = "skills/alpha-skill/scripts"\n',
        encoding="utf-8",
    )
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 1
    assert capsys.readouterr().out == (
        "ledger.txt: error: V20: unlisted: host/app.py alpha-skill\n"
    )


def test_comment_is_ignored_in_python(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10091 AC3."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "app.py").write_text(
        "# alpha-skill\n# skills/alpha-skill/scripts\nx = 1\n",
        encoding="utf-8",
    )
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_docstrings_are_ignored(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10091 AC4."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "app.py").write_text(
        '"""alpha-skill skills/alpha-skill"""\n'
        "class C:\n"
        '    """alpha-skill"""\n'
        "    def m(self):\n"
        '        """skills/alpha-skill"""\n'
        "        pass\n"
        "async def a():\n"
        '    """alpha-skill"""\n'
        "    pass\n",
        encoding="utf-8",
    )
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_python_shebang_without_suffix_is_parsed(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10091 AC5."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    bin_dir = host / "bin"
    bin_dir.mkdir()
    tool = bin_dir / "tool"
    tool.write_text(
        "#!/usr/bin/env python3\n"
        "# alpha-skill\n"
        'X = "alpha-skill"\n',
        encoding="utf-8",
    )
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 1
    assert capsys.readouterr().out == (
        "ledger.txt: error: V20: unlisted: host/bin/tool alpha-skill\n"
    )


def test_shell_script_is_scanned_as_text(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10091 AC6."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "run.sh").write_text(
        "#!/bin/sh\n"
        "# skills/alpha-skill\n"
        'echo "alpha-skill"\n'
        "# myskills/alpha-skill\n",
        encoding="utf-8",
    )
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out == "ledger.txt: error: V20: unlisted: host/run.sh alpha-skill\n"


def test_non_script_files_are_not_read(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10091 AC7."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "config.yaml").write_text("alpha-skill\n", encoding="utf-8")
    (host / "notes.md").write_text("skills/alpha-skill\n", encoding="utf-8")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_all_findings_listed_exits_zero(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10091 AC8."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    _write_skill(tmp_path, "beta-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "a.py").write_text('X = "alpha-skill"\n', encoding="utf-8")
    (host / "b.py").write_text('Y = "beta-skill"\n', encoding="utf-8")
    (host / "c.py").write_text('Z = "beta-skill"\n', encoding="utf-8")
    _write_ledger(
        tmp_path,
        "host/a.py\talpha-skill\n"
        "host/b.py beta-skill\n"
        "host/c.py beta-skill # trailing note\n",
    )

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 0
    assert capsys.readouterr().out == ""


def test_stale_ledger_line_is_reported_with_line_number(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10091 AC9."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    (tmp_path / "host").mkdir()
    _write_ledger(tmp_path, "host/gone.py alpha-skill\n")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 1
    assert capsys.readouterr().out == (
        "ledger.txt:1: error: V21: stale: host/gone.py alpha-skill\n"
    )


def test_malformed_and_duplicate_ledger_lines(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10091 AC10."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "ok.py").write_text('X = "alpha-skill"\n', encoding="utf-8")
    _write_ledger(
        tmp_path,
        "only-one-token\n"
        "host/ok.py alpha-skill\n"
        "host/ok.py alpha-skill\n",
    )

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 1
    assert capsys.readouterr().out == (
        "ledger.txt:1: error: V22: malformed: only-one-token\n"
        "ledger.txt:3: error: V23: duplicate: host/ok.py alpha-skill\n"
    )


def test_unparsable_python_is_reported(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10091 AC11."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "broken.py").write_text("def (\n", encoding="utf-8")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert out.startswith("host/broken.py: error: V24: cannot parse: ")
    assert out.endswith("\n")


@pytest.mark.parametrize(
    ("args"),
    [
        ["skill", "fence", "missing-skills", "--ledger", "ledger.txt", "--code", "host"],
        ["skill", "fence", "skills", "--ledger", "missing-ledger.txt", "--code", "host"],
        [
            "skill",
            "fence",
            "skills",
            "--ledger",
            "ledger.txt",
            "--code",
            "missing-host",
        ],
    ],
)
def test_missing_input_exits_two(
    tmp_path: Path, monkeypatch, args: list[str]
) -> None:
    """Issue #10091 AC12."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_output_order_is_fixed(tmp_path: Path, monkeypatch, capsys) -> None:
    """Issue #10091 AC13."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    _write_skill(tmp_path, "beta-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "bad.py").write_text("def (\n", encoding="utf-8")
    (host / "a.py").write_text('X = "alpha-skill"\n', encoding="utf-8")
    (host / "z.py").write_text('Y = "beta-skill"\n', encoding="utf-8")
    _write_ledger(
        tmp_path,
        "bad-line\n"
        "host/stale.py alpha-skill\n",
    )

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
            ]
        )
    assert exc.value.code == 1
    out = capsys.readouterr().out
    lines = out.strip().split("\n")
    assert lines[0].startswith("host/bad.py: error: V24: cannot parse:")
    assert lines[1] == "ledger.txt:1: error: V22: malformed: bad-line"
    assert lines[2] == "ledger.txt:2: error: V21: stale: host/stale.py alpha-skill"
    assert lines[3] == "ledger.txt: error: V20: unlisted: host/a.py alpha-skill"
    assert lines[4] == "ledger.txt: error: V20: unlisted: host/z.py beta-skill"


def test_json_unlisted_row_has_lint_shape(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10139 AC1."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "app.py").write_text('NAME = "alpha-skill"\n', encoding="utf-8")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
                "--json",
            ]
        )
    assert exc.value.code == 1
    rows = json.loads(capsys.readouterr().out)
    assert rows == [
        {
            "skill": "ledger.txt",
            "code": "V20",
            "severity": "error",
            "path": "",
            "message": "unlisted: host/app.py alpha-skill",
            "hint": (
                'add "<code path> <skill>" to the ledger, or remove the reference'
            ),
        }
    ]


def test_json_stale_row_has_line_number_in_path(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10139 AC2."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    (tmp_path / "host").mkdir()
    _write_ledger(tmp_path, "host/gone.py alpha-skill\n")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
                "--json",
            ]
        )
    assert exc.value.code == 1
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1
    assert rows[0]["skill"] == "ledger.txt"
    assert rows[0]["code"] == "V21"
    assert rows[0]["severity"] == "error"
    assert rows[0]["path"] == "1"
    assert rows[0]["message"] == "stale: host/gone.py alpha-skill"
    assert rows[0]["hint"] == "remove the ledger line"


def test_json_no_findings_prints_empty_array(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10139 AC3."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "app.py").write_text("x = 1\n", encoding="utf-8")
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
                "--json",
            ]
        )
    assert exc.value.code == 0
    assert capsys.readouterr().out == "[]\n"


@pytest.mark.parametrize(
    ("args"),
    [
        [
            "skill",
            "fence",
            "missing-skills",
            "--ledger",
            "ledger.txt",
            "--code",
            "host",
            "--json",
        ],
        [
            "skill",
            "fence",
            "skills",
            "--ledger",
            "missing-ledger.txt",
            "--code",
            "host",
            "--json",
        ],
        [
            "skill",
            "fence",
            "skills",
            "--ledger",
            "ledger.txt",
            "--code",
            "missing-host",
            "--json",
        ],
    ],
)
def test_missing_input_exits_two_with_json(
    tmp_path: Path, monkeypatch, capsys, args: list[str]
) -> None:
    """Issue #10139 AC5."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    host = tmp_path / "host"
    host.mkdir()
    _write_ledger(tmp_path, "")

    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert capsys.readouterr().out == ""


def test_fence_codes_are_in_rules_table(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Issue #10139 AC6."""
    monkeypatch.chdir(tmp_path)
    _write_skill(tmp_path, "alpha-skill")
    _write_skill(tmp_path, "beta-skill")
    host = tmp_path / "host"
    host.mkdir()
    (host / "bad.py").write_text("def (\n", encoding="utf-8")
    (host / "a.py").write_text('X = "alpha-skill"\n', encoding="utf-8")
    (host / "z.py").write_text('Y = "beta-skill"\n', encoding="utf-8")
    _write_ledger(
        tmp_path,
        "bad-line\n"
        "host/stale.py alpha-skill\n"
        "host/stale.py alpha-skill\n",
    )

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "fence",
                "skills",
                "--ledger",
                "ledger.txt",
                "--code",
                "host",
                "--json",
            ]
        )
    assert exc.value.code == 1
    rows = json.loads(capsys.readouterr().out)
    by_code = {rule.code: rule for rule in FENCE_RULES}
    lint_codes = {rule.code for rule in SKILL_RULES} | {
        rule.code for rule in SET_RULES
    }
    fence_codes = {rule.code for rule in FENCE_RULES}
    assert fence_codes.isdisjoint(lint_codes)
    assert {row["code"] for row in rows} == fence_codes
    for row in rows:
        rule = by_code[row["code"]]
        assert row["severity"] == rule.severity
        assert row["hint"] == rule.hint

"""Tests for mltgnt._fence_common."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from mltgnt._fence_common import (
    docstring_constant_ids,
    is_python_file,
    is_shebang_script,
    read_first_line,
    read_ledger,
)


def test_is_python_file_py_suffix(tmp_path: Path) -> None:
    path = tmp_path / "a.py"
    path.write_text("x = 1\n", encoding="utf-8")
    assert is_python_file(path)


def test_is_python_file_shebang_python(tmp_path: Path) -> None:
    path = tmp_path / "run"
    path.write_text("#!/usr/bin/env python3\nprint(1)\n", encoding="utf-8")
    assert is_python_file(path)


def test_is_python_file_rejects_non_python_shebang(tmp_path: Path) -> None:
    path = tmp_path / "run.sh"
    path.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    assert not is_python_file(path)
    assert is_shebang_script(path)


def test_read_first_line_missing_file(tmp_path: Path) -> None:
    assert read_first_line(tmp_path / "nope") == ""


def test_docstring_constant_ids_skips_module_docstring() -> None:
    source = '"""module doc"""\nX = "value"\n'
    tree = ast.parse(source)
    skip = docstring_constant_ids(tree)
    const_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert len(const_nodes) == 2
    assert id(const_nodes[0]) in skip
    assert id(const_nodes[1]) not in skip


def test_read_ledger_parses_rows(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.txt"
    ledger.write_text(
        "host/a.py alpha\n# comment\nhost/b.py beta\n",
        encoding="utf-8",
    )
    issues, rows, pairs = read_ledger(ledger)
    assert not issues
    assert len(rows) == 2
    assert rows[0].name == "alpha"
    assert rows[1].path == "host/b.py"
    assert pairs == {("host/a.py", "alpha"), ("host/b.py", "beta")}


def test_read_ledger_malformed_and_duplicate(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.txt"
    ledger.write_text(
        "only-one-token\nhost/a.py alpha\nhost/a.py alpha\n",
        encoding="utf-8",
    )
    issues, rows, pairs = read_ledger(ledger)
    assert len(issues) == 2
    assert issues[0].kind == "malformed"
    assert issues[1].kind == "duplicate"
    assert len(rows) == 1
    assert pairs == {("host/a.py", "alpha")}


def test_read_ledger_missing_raises(tmp_path: Path) -> None:
    from mltgnt.exceptions import ConfigError

    with pytest.raises(ConfigError, match="cannot read ledger"):
        read_ledger(tmp_path / "missing.txt")

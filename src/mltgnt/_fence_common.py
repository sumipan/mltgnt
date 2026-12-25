"""Shared fence scan helpers (outside importlinter layers)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mltgnt.exceptions import ConfigError


@dataclass(frozen=True)
class LedgerRow:
    line_no: int
    path: str
    name: str


@dataclass(frozen=True)
class LedgerIssue:
    line_no: int
    kind: Literal["malformed", "duplicate"]
    body: str = ""
    path: str = ""
    name: str = ""


def read_first_line(path: Path) -> str:
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            return handle.readline()
    except OSError:
        return ""


def is_python_file(path: Path) -> bool:
    if path.suffix == ".py":
        return True
    first = read_first_line(path)
    return first.startswith("#!") and "python" in first


def is_shebang_script(path: Path) -> bool:
    return read_first_line(path).startswith("#!")


def docstring_constant_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        if not node.body:
            continue
        first = node.body[0]
        if not isinstance(first, ast.Expr):
            continue
        val = first.value
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            ids.add(id(val))
    return ids


def read_ledger(
    ledger: Path,
) -> tuple[list[LedgerIssue], list[LedgerRow], set[tuple[str, str]]]:
    """Parse path+name ledger lines; raise ConfigError when the file cannot be read."""
    try:
        raw = ledger.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ConfigError(
            f"cannot read ledger: {ledger}",
            hint="check that the ledger is a readable UTF-8 text file",
        ) from exc

    issues: list[LedgerIssue] = []
    rows: list[LedgerRow] = []
    pairs: set[tuple[str, str]] = set()
    seen: set[tuple[str, str]] = set()

    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        body = stripped.split("#", 1)[0].strip()
        if not body:
            continue
        parts = body.split()
        if len(parts) != 2:
            issues.append(LedgerIssue(line_no=line_no, kind="malformed", body=body))
            continue
        path_str, name = parts
        pair = (path_str, name)
        if pair in seen:
            issues.append(
                LedgerIssue(
                    line_no=line_no,
                    kind="duplicate",
                    path=path_str,
                    name=name,
                )
            )
            continue
        seen.add(pair)
        pairs.add(pair)
        rows.append(LedgerRow(line_no=line_no, path=path_str, name=name))

    return issues, rows, pairs

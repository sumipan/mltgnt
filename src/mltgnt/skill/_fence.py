"""Host skill-name fence checks (private; Issue #10091)."""

from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from mltgnt.exceptions import ConfigError
from mltgnt.skill.loader import iter_skill_files
from mltgnt.skill.rules import fence_finding
from mltgnt.skill.schema import Finding


@dataclass(frozen=True)
class _LedgerRow:
    line_no: int
    path: str
    skill: str


def check_fence(
    skills_dir: Path,
    ledger: Path,
    code_paths: list[Path],
    *,
    ledger_ref: str | None = None,
    code_refs: list[str] | None = None,
) -> list[tuple[str, Finding]]:
    """Return violations in a fixed order; raise ConfigError when inputs are missing."""
    skills_dir = Path(skills_dir)
    ledger = Path(ledger)
    ledger_label = ledger_ref if ledger_ref is not None else ledger.as_posix()
    refs = code_refs if code_refs is not None else [p.as_posix() for p in code_paths]

    if not skills_dir.is_dir():
        raise ConfigError(f"skills directory not found: {skills_dir}")
    if not ledger.is_file():
        raise ConfigError(f"ledger file not found: {ledger}")
    if len(code_paths) != len(refs):
        raise ConfigError("code_refs length must match code_paths")
    for code_path in code_paths:
        if not Path(code_path).exists():
            raise ConfigError(f"code path not found: {code_path}")

    skill_names = _collect_skill_names(skills_dir)
    if not skill_names:
        raise ConfigError(f"no skills under {skills_dir}")

    parse_findings: list[tuple[str, Finding]] = []
    findings: set[tuple[str, str]] = set()

    for code_path, code_ref in zip(code_paths, refs, strict=True):
        _scan_code_root(
            Path(code_path), code_ref, skill_names, findings, parse_findings
        )

    ledger_issues, ledger_rows, ledger_pairs = _read_ledger(ledger, ledger_label)

    stale_lines: list[tuple[int, tuple[str, Finding]]] = []
    for row in ledger_rows:
        if row.skill not in skill_names or (row.path, row.skill) not in findings:
            stale_lines.append(
                (
                    row.line_no,
                    (
                        ledger_label,
                        fence_finding(
                            "V21",
                            path=str(row.line_no),
                            message=f"stale: {row.path} {row.skill}",
                        ),
                    ),
                )
            )

    ledger_issue_rows = sorted(ledger_issues + stale_lines, key=lambda item: item[0])
    unlisted = sorted(findings - ledger_pairs)
    unlisted_rows = [
        (
            ledger_label,
            fence_finding(
                "V20",
                path="",
                message=f"unlisted: {path} {skill}",
            ),
        )
        for path, skill in unlisted
    ]

    return (
        sorted(parse_findings, key=lambda item: item[0])
        + [row for _, row in ledger_issue_rows]
        + unlisted_rows
    )


def _collect_skill_names(skills_dir: Path) -> set[str]:
    names: set[str] = set()
    for skill_file in iter_skill_files(skills_dir):
        rel = skill_file.relative_to(skills_dir)
        if len(rel.parts) != 2:
            continue
        names.add(rel.parts[0])
    return names


def _scan_code_root(
    code_path: Path,
    code_ref: str,
    skill_names: set[str],
    findings: set[tuple[str, str]],
    parse_findings: list[tuple[str, Finding]],
) -> None:
    if code_path.is_file():
        report_path = Path(code_ref).as_posix()
        _scan_file(
            code_path, report_path, skill_names, findings, parse_findings
        )
        return

    root = Path(code_ref)

    def walk(directory: Path, prefix: Path) -> None:
        for entry in sorted(directory.iterdir()):
            if entry.is_dir():
                if entry.name == "__pycache__" or entry.name.startswith("."):
                    continue
                walk(entry, prefix / entry.name)
            elif entry.is_file():
                report_path = (root / prefix / entry.name).as_posix()
                _scan_file(
                    entry, report_path, skill_names, findings, parse_findings
                )

    walk(code_path, Path())


def _scan_file(
    path: Path,
    report_path: str,
    skill_names: set[str],
    findings: set[tuple[str, str]],
    parse_findings: list[tuple[str, Finding]],
) -> None:
    if _is_python_file(path):
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=SyntaxWarning)
                tree = ast.parse(source, filename=report_path)
        except SyntaxError as exc:
            parse_findings.append(
                (
                    report_path,
                    fence_finding(
                        "V24",
                        path="",
                        message=f"cannot parse: {exc.msg}",
                    ),
                )
            )
            return
        skip_ids = _docstring_constant_ids(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant):
                continue
            if id(node) in skip_ids:
                continue
            value = node.value
            if not isinstance(value, str):
                continue
            for skill in skill_names:
                if _python_string_refs_skill(value, skill):
                    findings.add((report_path, skill))
        return

    if not _is_shebang_script(path):
        return

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    for skill in skill_names:
        if _text_refs_skill(text, skill):
            findings.add((report_path, skill))


def _docstring_constant_ids(tree: ast.AST) -> set[int]:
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


def _python_string_refs_skill(value: str, skill: str) -> bool:
    if value == skill:
        return True
    parts = value.replace("\\", "/").split("/")
    return any(
        parts[index] == "skills" and parts[index + 1] == skill
        for index in range(len(parts) - 1)
    )


def _text_refs_skill(text: str, skill: str) -> bool:
    if re.search(
        rf'(?<![A-Za-z0-9_.-])skills/{re.escape(skill)}(?![A-Za-z0-9_-])',
        text,
    ):
        return True
    return bool(re.search(rf'"{re.escape(skill)}"|\'{re.escape(skill)}\'', text))


def _is_python_file(path: Path) -> bool:
    if path.suffix == ".py":
        return True
    first = _read_first_line(path)
    return first.startswith("#!") and "python" in first


def _is_shebang_script(path: Path) -> bool:
    return _read_first_line(path).startswith("#!")


def _read_first_line(path: Path) -> str:
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            return handle.readline()
    except OSError:
        return ""


def _read_ledger(
    ledger: Path,
    ledger_label: str,
) -> tuple[
    list[tuple[int, tuple[str, Finding]]],
    list[_LedgerRow],
    set[tuple[str, str]],
]:
    try:
        raw = ledger.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ConfigError(f"cannot read ledger: {ledger}") from exc

    issues: list[tuple[int, tuple[str, Finding]]] = []
    rows: list[_LedgerRow] = []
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
            issues.append(
                (
                    line_no,
                    (
                        ledger_label,
                        fence_finding(
                            "V22",
                            path=str(line_no),
                            message=f"malformed: {body}",
                        ),
                    ),
                )
            )
            continue
        path_str, skill = parts
        pair = (path_str, skill)
        if pair in seen:
            issues.append(
                (
                    line_no,
                    (
                        ledger_label,
                        fence_finding(
                            "V23",
                            path=str(line_no),
                            message=f"duplicate: {path_str} {skill}",
                        ),
                    ),
                )
            )
            continue
        seen.add(pair)
        pairs.add(pair)
        rows.append(_LedgerRow(line_no=line_no, path=path_str, skill=skill))

    return issues, rows, pairs

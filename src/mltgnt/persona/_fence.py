"""Host persona-name fence checks (private; Issue #10420)."""

from __future__ import annotations

import ast
import re
import warnings
from pathlib import Path

from mltgnt._fence_common import (
    LedgerIssue,
    docstring_constant_ids,
    is_python_file,
    is_shebang_script,
    read_ledger,
)
from mltgnt.exceptions import ConfigError
from mltgnt.persona.registry import list_personas


def check_persona_fence(
    persona_dir: Path,
    ledger: Path,
    code_paths: list[Path],
    *,
    ledger_ref: str | None = None,
    code_refs: list[str] | None = None,
) -> list[str]:
    """Return violation lines in a fixed order; raise ConfigError when inputs are invalid."""
    persona_dir = Path(persona_dir)
    ledger = Path(ledger)
    ledger_label = ledger_ref if ledger_ref is not None else ledger.as_posix()
    refs = code_refs if code_refs is not None else [p.as_posix() for p in code_paths]

    if not persona_dir.is_dir():
        raise ConfigError(
            f"persona directory not found: {persona_dir}",
            hint="pass an existing persona directory as the first argument",
        )
    if not ledger.is_file():
        raise ConfigError(
            f"ledger file not found: {ledger}",
            hint="pass an existing ledger file with --ledger",
        )
    if len(code_paths) != len(refs):
        raise ConfigError(
            "code_refs length must match code_paths",
            hint="pass one code_refs entry for each code path",
        )
    for code_path in code_paths:
        if not Path(code_path).exists():
            raise ConfigError(
                f"code path not found: {code_path}",
                hint="pass existing files or directories with --code",
            )

    persona_names = set(list_personas(persona_dir))
    if not persona_names:
        raise ConfigError(
            f"no personas under {persona_dir}",
            hint="pass a persona directory that contains persona .md files",
        )

    parse_lines: list[str] = []
    findings: set[tuple[str, str]] = set()

    for code_path, code_ref in zip(code_paths, refs, strict=True):
        _scan_code_root(
            Path(code_path),
            code_ref,
            persona_names,
            findings,
            parse_lines,
        )

    ledger_issues_raw, ledger_rows, ledger_pairs = read_ledger(ledger)
    ledger_issues = _ledger_issues_as_lines(ledger_issues_raw, ledger_label)

    stale_lines: list[tuple[int, str]] = []
    for row in ledger_rows:
        if row.name not in persona_names or (row.path, row.name) not in findings:
            stale_lines.append(
                (
                    row.line_no,
                    f"{ledger_label}:{row.line_no}: stale: {row.path} {row.name}",
                )
            )

    ledger_issue_rows = sorted(ledger_issues + stale_lines, key=lambda item: item[0])
    ledger_issue_lines = [text for _, text in ledger_issue_rows]

    unlisted = sorted(findings - ledger_pairs)
    unlisted_lines = [
        f"{ledger_label}: unlisted: {path} {name}" for path, name in unlisted
    ]

    return sorted(parse_lines) + ledger_issue_lines + unlisted_lines


def _ledger_issues_as_lines(
    issues: list[LedgerIssue],
    ledger_label: str,
) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    for issue in issues:
        if issue.kind == "malformed":
            lines.append(
                (
                    issue.line_no,
                    f"{ledger_label}:{issue.line_no}: malformed: {issue.body}",
                )
            )
        else:
            lines.append(
                (
                    issue.line_no,
                    f"{ledger_label}:{issue.line_no}: duplicate: {issue.path} {issue.name}",
                )
            )
    return lines


def _scan_code_root(
    code_path: Path,
    code_ref: str,
    persona_names: set[str],
    findings: set[tuple[str, str]],
    parse_lines: list[str],
) -> None:
    if code_path.is_file():
        report_path = Path(code_ref).as_posix()
        _scan_file(code_path, report_path, persona_names, findings, parse_lines)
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
                _scan_file(entry, report_path, persona_names, findings, parse_lines)

    walk(code_path, Path())


def _scan_file(
    path: Path,
    report_path: str,
    persona_names: set[str],
    findings: set[tuple[str, str]],
    parse_lines: list[str],
) -> None:
    if is_python_file(path):
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=SyntaxWarning)
                tree = ast.parse(source, filename=report_path)
        except SyntaxError as exc:
            parse_lines.append(
                f"{report_path}: error: cannot parse: {exc.msg}"
            )
            return
        skip_ids = docstring_constant_ids(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant):
                continue
            if id(node) in skip_ids:
                continue
            value = node.value
            if not isinstance(value, str):
                continue
            for name in persona_names:
                if _python_string_refs_persona(value, name):
                    findings.add((report_path, name))
        return

    if not is_shebang_script(path):
        return

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    for name in persona_names:
        if _text_refs_persona(text, name):
            findings.add((report_path, name))


def _python_string_refs_persona(value: str, name: str) -> bool:
    if value == name:
        return True
    parts = value.replace("\\", "/").split("/")
    return any(part == name or part == f"{name}.md" for part in parts)


def _text_refs_persona(text: str, name: str) -> bool:
    if re.search(rf'"{re.escape(name)}"|\'{re.escape(name)}\'', text):
        return True
    return bool(
        re.search(rf"/{re.escape(name)}\.md(?![A-Za-z0-9_-])", text)
    )

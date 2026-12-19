"""Host persona-name fence checks (private; Issue #10420)."""

from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from mltgnt.exceptions import ConfigError
from mltgnt.persona.registry import list_personas
from mltgnt.skill.rules import fence_finding
from mltgnt.skill.schema import Finding


@dataclass(frozen=True)
class _LedgerRow:
    line_no: int
    path: str
    skill: str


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
        raise ConfigError(f"persona directory not found: {persona_dir}")
    if not ledger.is_file():
        raise ConfigError(f"ledger file not found: {ledger}")
    if len(code_paths) != len(refs):
        raise ConfigError("code_refs length must match code_paths")
    for code_path in code_paths:
        if not Path(code_path).exists():
            raise ConfigError(f"code path not found: {code_path}")

    persona_names = set(list_personas(persona_dir))
    if not persona_names:
        raise ConfigError(f"no personas under {persona_dir}")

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

    ledger_issues, ledger_rows, ledger_pairs = _read_ledger(ledger, ledger_label)

    stale_lines: list[tuple[int, str]] = []
    for row in ledger_rows:
        if row.skill not in persona_names or (row.path, row.skill) not in findings:
            stale_lines.append(
                (
                    row.line_no,
                    f"{ledger_label}:{row.line_no}: stale: {row.path} {row.skill}",
                )
            )

    ledger_issue_rows = sorted(
        [
            (line_no, _ledger_issue_line(ledger_label, finding))
            for line_no, (_, finding) in ledger_issues
        ]
        + stale_lines,
        key=lambda item: item[0],
    )
    ledger_issue_lines = [text for _, text in ledger_issue_rows]

    unlisted = sorted(findings - ledger_pairs)
    unlisted_lines = [
        f"{ledger_label}: unlisted: {path} {name}" for path, name in unlisted
    ]

    return sorted(parse_lines) + ledger_issue_lines + unlisted_lines


def _ledger_issue_line(ledger_label: str, finding: Finding) -> str:
    return f"{ledger_label}:{finding.path}: {finding.message}"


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
            parse_lines.append(
                f"{report_path}: error: cannot parse: {exc.msg}"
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
            for name in persona_names:
                if _python_string_refs_persona(value, name):
                    findings.add((report_path, name))
        return

    if not _is_shebang_script(path):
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

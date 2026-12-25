"""Skill script import fence checks (private)."""

from __future__ import annotations

import ast
import warnings
from dataclasses import dataclass
from pathlib import Path

from mltgnt.exceptions import ConfigError
from mltgnt._fence_common import is_python_file
from mltgnt.skill._fence import _collect_skill_names


@dataclass(frozen=True)
class _ViolationRow:
    line_no: int
    skill: str
    module: str


def check_import_fence(
    skills_dir: Path,
    tools_ledger: Path,
    ledger: Path,
    packages: list[str],
    *,
    tools_ref: str | None = None,
    ledger_ref: str | None = None,
) -> list[str]:
    """Return violation lines in a fixed order; raise ConfigError when inputs are missing."""
    skills_dir = Path(skills_dir)
    tools_ledger = Path(tools_ledger)
    ledger = Path(ledger)
    tools_label = tools_ref if tools_ref is not None else tools_ledger.as_posix()
    ledger_label = ledger_ref if ledger_ref is not None else ledger.as_posix()
    package_set = set(packages)

    if not skills_dir.is_dir():
        raise ConfigError(
            f"skills directory not found: {skills_dir}",
            hint="pass an existing skills directory as the first argument",
        )
    if not tools_ledger.is_file():
        raise ConfigError(
            f"tools ledger file not found: {tools_ledger}",
            hint="pass an existing tools ledger file with --tools",
        )
    if not ledger.is_file():
        raise ConfigError(
            f"ledger file not found: {ledger}",
            hint="pass an existing ledger file with --ledger",
        )

    skill_names = _collect_skill_names(skills_dir)
    if not skill_names:
        raise ConfigError(
            f"no skills under {skills_dir}",
            hint="pass a skills directory that contains skill subdirectories with SKILL.md",
        )

    skills_prefix = skills_dir.as_posix()
    parse_errors: list[str] = []
    findings: set[tuple[str, str]] = set()

    for skill in sorted(skill_names):
        scripts_root = skills_dir / skill / "scripts"
        if not scripts_root.is_dir():
            continue
        _walk_scripts(
            scripts_root,
            Path(skills_prefix) / skill / "scripts",
            skill,
            package_set,
            findings,
            parse_errors,
        )

    tools_issues, tools_rows, tools_modules = _read_tools_ledger(
        tools_ledger, tools_label
    )
    ledger_issues, ledger_rows, ledger_pairs = _read_violation_ledger(
        ledger, ledger_label
    )

    tools_stale: list[tuple[int, str]] = []
    imported_modules = {module for _, module in findings}
    for line_no, module in tools_rows:
        if module not in imported_modules:
            tools_stale.append(
                (line_no, f"{tools_label}:{line_no}: stale: {module}")
            )

    ledger_stale: list[tuple[int, str]] = []
    for row in ledger_rows:
        pair = (row.skill, row.module)
        if pair not in findings or row.module in tools_modules:
            ledger_stale.append(
                (
                    row.line_no,
                    (
                        f"{ledger_label}:{row.line_no}: stale:"
                        f" {row.skill} {row.module}"
                    ),
                )
            )

    tools_issue_lines = sorted(tools_issues + tools_stale, key=lambda item: item[0])
    ledger_issue_lines = sorted(ledger_issues + ledger_stale, key=lambda item: item[0])

    unlisted = sorted(
        (skill, module)
        for skill, module in findings
        if (skill, module) not in ledger_pairs and module not in tools_modules
    )
    unlisted_lines = [
        f"{ledger_label}: unlisted: {skill} {module}" for skill, module in unlisted
    ]

    return (
        sorted(parse_errors)
        + [text for _, text in tools_issue_lines]
        + [text for _, text in ledger_issue_lines]
        + unlisted_lines
    )


def _walk_scripts(
    scripts_root: Path,
    report_root: Path,
    skill: str,
    packages: set[str],
    findings: set[tuple[str, str]],
    parse_errors: list[str],
) -> None:
    def walk(directory: Path, prefix: Path) -> None:
        for entry in sorted(directory.iterdir()):
            if entry.is_dir():
                if entry.name == "__pycache__" or entry.name.startswith("."):
                    continue
                walk(entry, prefix / entry.name)
            elif entry.is_file():
                report_path = (report_root / prefix / entry.name).as_posix()
                _scan_script(entry, report_path, skill, packages, findings, parse_errors)

    walk(scripts_root, Path())


def _scan_script(
    path: Path,
    report_path: str,
    skill: str,
    packages: set[str],
    findings: set[tuple[str, str]],
    parse_errors: list[str],
) -> None:
    if not is_python_file(path):
        return
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SyntaxWarning)
            tree = ast.parse(source, filename=report_path)
    except SyntaxError as exc:
        parse_errors.append(f"{report_path}: error: cannot parse: {exc.msg}")
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            _record_import_names(node.names, skill, packages, findings)
        elif isinstance(node, ast.ImportFrom):
            _record_import_from(node, skill, packages, findings)


def _record_import_names(
    names: list[ast.alias],
    skill: str,
    packages: set[str],
    findings: set[tuple[str, str]],
) -> None:
    for alias in names:
        parts = alias.name.split(".")
        if parts[0] not in packages:
            continue
        if len(parts) == 1:
            findings.add((skill, parts[0]))
        else:
            findings.add((skill, f"{parts[0]}.{parts[1]}"))


def _record_import_from(
    node: ast.ImportFrom,
    skill: str,
    packages: set[str],
    findings: set[tuple[str, str]],
) -> None:
    if node.level > 0:
        return
    if node.module is None:
        return
    parts = node.module.split(".")
    if parts[0] not in packages:
        return
    if any(alias.name == "*" for alias in node.names):
        findings.add((skill, parts[0]))
        return
    if len(parts) == 1:
        for alias in node.names:
            findings.add((skill, f"{parts[0]}.{alias.name}"))
        return
    module_key = f"{parts[0]}.{parts[1]}"
    findings.add((skill, module_key))


def _read_tools_ledger(
    ledger: Path,
    ledger_label: str,
) -> tuple[list[tuple[int, str]], list[tuple[int, str]], set[str]]:
    try:
        raw = ledger.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ConfigError(
            f"cannot read tools ledger: {ledger}",
            hint="check that the tools ledger is a readable UTF-8 text file",
        ) from exc

    issues: list[tuple[int, str]] = []
    rows: list[tuple[int, str]] = []
    modules: set[str] = set()
    seen: set[str] = set()

    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        body = stripped.split("#", 1)[0].strip()
        if not body:
            continue
        parts = body.split()
        if len(parts) != 1:
            issues.append((line_no, f"{ledger_label}:{line_no}: malformed: {body}"))
            continue
        module = parts[0]
        if module in seen:
            issues.append(
                (line_no, f"{ledger_label}:{line_no}: duplicate: {module}")
            )
            continue
        seen.add(module)
        modules.add(module)
        rows.append((line_no, module))

    return issues, rows, modules


def _read_violation_ledger(
    ledger: Path,
    ledger_label: str,
) -> tuple[list[tuple[int, str]], list[_ViolationRow], set[tuple[str, str]]]:
    try:
        raw = ledger.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ConfigError(
            f"cannot read ledger: {ledger}",
            hint="check that the ledger is a readable UTF-8 text file",
        ) from exc

    issues: list[tuple[int, str]] = []
    rows: list[_ViolationRow] = []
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
            issues.append((line_no, f"{ledger_label}:{line_no}: malformed: {body}"))
            continue
        skill, module = parts
        pair = (skill, module)
        if pair in seen:
            issues.append(
                (
                    line_no,
                    f"{ledger_label}:{line_no}: duplicate: {skill} {module}",
                )
            )
            continue
        seen.add(pair)
        pairs.add(pair)
        rows.append(_ViolationRow(line_no=line_no, skill=skill, module=module))

    return issues, rows, pairs

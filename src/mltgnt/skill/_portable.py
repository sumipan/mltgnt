"""Portable skill stage checks (private)."""

from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from mltgnt.bridges.files_adapter import md_read
from mltgnt.exceptions import ConfigError
from mltgnt.skill._fence import _collect_skill_names, _is_python_file
from mltgnt.skill._import_fence import _record_import_from, _record_import_names
from mltgnt.skill.rules import fence_finding
from mltgnt.skill.schema import Finding


@dataclass(frozen=True)
class SkillStage:
    skill: str
    stage: int
    reasons: tuple[str, ...]
    listed: bool


@dataclass(frozen=True)
class _LedgerRow:
    line_no: int
    skill: str
    reason: str


_ABSPATH_RE = re.compile(
    r"(?:^|[\s`\"'(\[])"
    r"/(?:[A-Za-z0-9_.~-]+/)+[A-Za-z0-9_.~-]+",
    re.MULTILINE,
)

_ENV_TEXT_RE_TEMPLATE = r"\$\{?{name}\b"


def check_portable(
    skills_dir: Path,
    ledger: Path,
    packages: list[str],
    root_envs: list[str],
    *,
    ledger_ref: str | None = None,
) -> tuple[list[SkillStage], list[tuple[str, Finding]]]:
    """Return per-skill stages and ledger violations; raise ConfigError when inputs are missing."""
    skills_dir = Path(skills_dir)
    ledger = Path(ledger)
    ledger_label = ledger_ref if ledger_ref is not None else ledger.as_posix()
    package_set = set(packages)
    root_env_set = set(root_envs)

    if not skills_dir.is_dir():
        raise ConfigError(f"skills directory not found: {skills_dir}")
    if not ledger.is_file():
        raise ConfigError(f"ledger file not found: {ledger}")

    skill_names = _collect_skill_names(skills_dir)
    if not skill_names:
        raise ConfigError(f"no skills under {skills_dir}")

    parse_findings: list[tuple[str, Finding]] = []
    skill_reasons: dict[str, set[str]] = {name: set() for name in skill_names}

    for skill in sorted(skill_names):
        skill_dir = skills_dir / skill
        skill_md = skill_dir / "SKILL.md"
        fm: dict | None = None
        full_text = ""
        try:
            full_text = skill_md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            parse_findings.append(
                (
                    skill_md.as_posix(),
                    fence_finding(
                        "V24",
                        path="",
                        message="cannot parse: cannot read file",
                    ),
                )
            )
            skill_reasons[skill].add("SKILL.md: cannot parse")
        else:
            rel = skill_md.relative_to(skills_dir)
            try:
                md = md_read(str(rel), repo_root=skills_dir)
                fm = md.frontmatter
            except Exception as exc:
                parse_findings.append(
                    (
                        skill_md.as_posix(),
                        fence_finding(
                            "V24",
                            path="",
                            message=f"cannot parse: {exc}",
                        ),
                    )
                )
                skill_reasons[skill].add("SKILL.md: cannot parse")
            else:
                if "extensions" in fm:
                    skill_reasons[skill].add("SKILL.md: extensions")
                for match in _ABSPATH_RE.finditer(full_text):
                    start = match.start()
                    segment = match.group(0)
                    slash = segment.find("/")
                    path = segment[slash:]
                    if start >= 5 and full_text[start - 5 : start + 1].endswith("https:"):
                        continue
                    if start >= 4 and full_text[start - 4 : start + 1].endswith("http:"):
                        continue
                    skill_reasons[skill].add(f"SKILL.md: abspath {path}")

        scripts_root = skill_dir / "scripts"
        if scripts_root.is_dir():
            _scan_scripts(
                scripts_root,
                skill_dir,
                skill,
                package_set,
                root_env_set,
                skill_reasons[skill],
                parse_findings,
            )

    stage_by_skill = {
        skill: _stage_for_reasons(skill_reasons[skill]) for skill in skill_names
    }

    ledger_issues, ledger_rows, listed_skills = _read_ledger(ledger, ledger_label)

    stages = [
        SkillStage(
            skill=skill,
            stage=stage_by_skill[skill],
            reasons=tuple(sorted(skill_reasons[skill])),
            listed=skill in listed_skills,
        )
        for skill in sorted(skill_names)
    ]

    stale_lines: list[tuple[int, tuple[str, Finding]]] = []
    for row in ledger_rows:
        if row.skill not in skill_names or stage_by_skill.get(row.skill) == 2:
            stale_lines.append(
                (
                    row.line_no,
                    (
                        ledger_label,
                        fence_finding(
                            "V26",
                            path=str(row.line_no),
                            message=f"stale: {row.skill}",
                        ),
                    ),
                )
            )

    ledger_issue_rows = sorted(ledger_issues + stale_lines, key=lambda item: item[0])

    unlisted = sorted(
        skill
        for skill in skill_names
        if stage_by_skill.get(skill) != 2 and skill not in listed_skills
    )
    reasons_by_skill = {row.skill: row.reasons for row in stages}
    unlisted_rows: list[tuple[str, Finding]] = []
    for skill in unlisted:
        reasons = "; ".join(reasons_by_skill[skill])
        stage = stage_by_skill[skill]
        unlisted_rows.append(
            (
                ledger_label,
                fence_finding(
                    "V25",
                    path="",
                    message=f"unlisted: {skill} stage {stage}: {reasons}",
                ),
            )
        )

    findings = (
        sorted(parse_findings, key=lambda item: item[0])
        + [row for _, row in ledger_issue_rows]
        + unlisted_rows
    )
    return stages, findings


def _stage_for_reasons(reasons: set[str]) -> int:
    if not reasons:
        return 2
    skill_md_marks = any(r.startswith("SKILL.md:") for r in reasons)
    script_marks = [
        r
        for r in reasons
        if r.startswith("scripts/") and not r.startswith("scripts/_host.py:")
    ]
    host_only = all(r.startswith("scripts/_host.py:") for r in reasons)
    if skill_md_marks or script_marks:
        return 0
    if host_only:
        return 1
    return 0


def _scan_scripts(
    scripts_root: Path,
    skill_dir: Path,
    skill: str,
    packages: set[str],
    root_envs: set[str],
    reasons: set[str],
    parse_findings: list[tuple[str, Finding]],
) -> None:
    def walk(directory: Path, prefix: Path) -> None:
        for entry in sorted(directory.iterdir()):
            if entry.is_dir():
                if entry.name == "__pycache__" or entry.name.startswith("."):
                    continue
                walk(entry, prefix / entry.name)
            elif entry.is_file():
                rel = (Path("scripts") / prefix / entry.name).as_posix()
                _scan_script(
                    entry,
                    rel,
                    skill_dir,
                    skill,
                    packages,
                    root_envs,
                    reasons,
                    parse_findings,
                )

    walk(scripts_root, Path())


def _scan_script(
    path: Path,
    rel_path: str,
    skill_dir: Path,
    skill: str,
    packages: set[str],
    root_envs: set[str],
    reasons: set[str],
    parse_findings: list[tuple[str, Finding]],
) -> None:
    depth = len(Path(rel_path).parts)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return

    if _is_python_file(path):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=SyntaxWarning)
                tree = ast.parse(text, filename=rel_path)
        except SyntaxError as exc:
            parse_findings.append(
                (
                    (skill_dir / rel_path).as_posix(),
                    fence_finding(
                        "V24",
                        path="",
                        message=f"cannot parse: {exc.msg}",
                    ),
                )
            )
            reasons.add(f"{rel_path}: cannot parse")
            return
        imports: set[tuple[str, str]] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                _record_import_names(node.names, skill, packages, imports)
            elif isinstance(node, ast.ImportFrom):
                _record_import_from(node, skill, packages, imports)
        for _, module in sorted(imports):
            reasons.add(f"{rel_path}: import {module}")
        for env_name in sorted(root_envs):
            if _python_uses_env(tree, env_name):
                reasons.add(f"{rel_path}: env {env_name}")
        if _python_parent_mark(tree, depth):
            reasons.add(f"{rel_path}: parent")
        return

    for env_name in sorted(root_envs):
        pattern = re.compile(_ENV_TEXT_RE_TEMPLATE.format(name=re.escape(env_name)))
        if pattern.search(text):
            reasons.add(f"{rel_path}: env {env_name}")


def _python_uses_env(tree: ast.AST, env_name: str) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        if not isinstance(node.value, ast.Attribute):
            continue
        if node.value.attr != "environ":
            continue
        base = node.value.value
        if not (isinstance(base, ast.Name) and base.id == "os"):
            continue
        key = node.slice
        if isinstance(key, ast.Constant) and key.value == env_name:
            return True
    return False


def _python_parent_mark(tree: ast.AST, script_depth: int) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            ascent = _pathlib_parent_ascent(node)
            if ascent is None:
                continue
            levels, bad_subscript = ascent
            if bad_subscript or levels > script_depth:
                return True
        if isinstance(node, ast.Call) and _is_os_path_dirname(node.func):
            dirname_levels = _os_dirname_depth(node)
            if dirname_levels is not None and dirname_levels > script_depth:
                return True
    return False


def _pathlib_parent_ascent(end: ast.AST) -> tuple[int, bool] | None:
    levels = 0
    bad_subscript = False
    current = end

    if isinstance(current, ast.Subscript):
        if not (
            isinstance(current.value, ast.Attribute)
            and current.value.attr == "parents"
        ):
            return None
        idx = current.slice
        if isinstance(idx, ast.Constant) and isinstance(idx.value, int):
            levels += idx.value + 1
        else:
            bad_subscript = True
        current = current.value.value
    elif isinstance(current, ast.Attribute) and current.attr == "parent":
        levels += 1
        current = current.value
    else:
        return None

    while True:
        if (
            isinstance(current, ast.Call)
            and not current.args
            and not current.keywords
            and isinstance(current.func, ast.Attribute)
            and current.func.attr in {"resolve", "absolute"}
        ):
            current = current.func.value
            continue
        if isinstance(current, ast.Attribute):
            if current.attr == "parent":
                levels += 1
                current = current.value
                continue
            if current.attr in {"resolve", "absolute"}:
                current = current.value
                continue
            if current.attr == "parents":
                bad_subscript = True
                current = current.value
                continue
        if _is_path_file_ref(current):
            return levels, bad_subscript
        break
    return None


def _is_path_file_ref(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name) and func.id == "Path":
        return len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id == "__file__"
    if isinstance(func, ast.Attribute) and func.attr == "Path":
        base = func.value
        if isinstance(base, ast.Name) and base.id == "pathlib":
            return (
                len(node.args) == 1
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "__file__"
            )
    return False


def _is_os_path_dirname(func: ast.AST) -> bool:
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "dirname"
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "path"
        and isinstance(func.value.value, ast.Name)
        and func.value.value.id == "os"
    )


def _os_dirname_depth(call: ast.Call) -> int | None:
    arg = call.args[0] if call.args else None
    if arg is None:
        return None
    inner = _os_path_arg_depth(arg)
    if inner is None:
        return None
    return inner + 1


def _os_path_arg_depth(node: ast.AST) -> int | None:
    if isinstance(node, ast.Name) and node.id == "__file__":
        return 0
    if isinstance(node, ast.Call):
        func = node.func
        if _is_os_path_dirname(func):
            return _os_dirname_depth(node)
        if (
            isinstance(func, ast.Attribute)
            and func.attr in {"abspath", "realpath"}
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "path"
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "os"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "__file__"
        ):
            return 0
        if (
            isinstance(func, ast.Attribute)
            and func.attr in {"abspath", "realpath"}
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "path"
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "os"
            and node.args
        ):
            return _os_path_arg_depth(node.args[0])
    return None


def _read_ledger(
    ledger: Path,
    ledger_label: str,
) -> tuple[list[tuple[int, tuple[str, Finding]]], list[_LedgerRow], set[str]]:
    try:
        raw = ledger.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ConfigError(f"cannot read ledger: {ledger}") from exc

    issues: list[tuple[int, tuple[str, Finding]]] = []
    rows: list[_LedgerRow] = []
    listed: set[str] = set()
    seen_skills: set[str] = set()

    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        body = stripped.split("#", 1)[0].strip()
        if not body:
            continue
        parts = body.split(None, 1)
        if len(parts) < 2:
            issues.append(
                (
                    line_no,
                    (
                        ledger_label,
                        fence_finding(
                            "V27",
                            path=str(line_no),
                            message=f"malformed: {body}",
                        ),
                    ),
                )
            )
            continue
        skill, reason = parts[0], parts[1]
        if skill in seen_skills:
            issues.append(
                (
                    line_no,
                    (
                        ledger_label,
                        fence_finding(
                            "V28",
                            path=str(line_no),
                            message=f"duplicate: {skill}",
                        ),
                    ),
                )
            )
            continue
        seen_skills.add(skill)
        listed.add(skill)
        rows.append(_LedgerRow(line_no=line_no, skill=skill, reason=reason))

    return issues, rows, listed

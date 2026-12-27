"""Skill lint rules table (shape-external checks). Issue #10133."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from mltgnt.skill.declarations import is_path_like_arg
from mltgnt.skill.models import SkillMeta
from mltgnt.skill.schema import Finding


def _has_scripts(scripts_dir: Path) -> bool:
    """True when scripts_dir exists and has at least one non-cache, non-hidden file."""
    if not scripts_dir.is_dir():
        return False
    for entry in scripts_dir.rglob("*"):
        if not entry.is_file():
            continue
        rel = entry.relative_to(scripts_dir)
        if any(part == "__pycache__" or part.startswith(".") for part in rel.parts):
            continue
        return True
    return False


SkillCheck = Callable[[dict, Path], list[tuple[str, str]]]
SetCheck = Callable[[Mapping[str, SkillMeta]], list[tuple[Path, str, str]]]


@dataclass(frozen=True)
class Rule:
    code: str
    severity: str
    hint: str | None
    check: SkillCheck | SetCheck | None


def _check_v3(fm: dict, skill_md: Path) -> list[tuple[str, str]]:
    name = fm.get("name")
    if name is not None and not isinstance(name, str):
        return []
    resolved = name if isinstance(name, str) else skill_md.parent.name
    if resolved != skill_md.parent.name:
        return [
            (
                "name",
                f"name '{resolved}' does not match directory '{skill_md.parent.name}'",
            )
        ]
    return []


def _check_v13(fm: dict, skill_md: Path) -> list[tuple[str, str]]:
    scripts_dir = skill_md.parent / "scripts"
    if not _has_scripts(scripts_dir):
        return []
    if (skill_md.parent / "README.md").is_file():
        return []
    return [("", "skills with scripts/ should have README.md")]


def _check_v14(fm: dict, skill_md: Path) -> list[tuple[str, str]]:
    scripts_dir = skill_md.parent / "scripts"
    if not _has_scripts(scripts_dir):
        return []
    if "side_effects" in fm:
        return []
    return [("", "skills with scripts/ must declare side_effects")]


def _check_v17(fm: dict, skill_md: Path) -> list[tuple[str, str]]:
    del skill_md
    side_effects = fm.get("side_effects")
    if not isinstance(side_effects, dict):
        return []
    writes = side_effects.get("writes")
    if not isinstance(writes, list) or not all(isinstance(w, str) for w in writes):
        return []
    out: list[tuple[str, str]] = []
    for i, item in enumerate(writes):
        if item.startswith("/") or item.startswith("~"):
            out.append(
                (
                    f"side_effects/writes/{i}",
                    "side_effects.writes must be relative to the "
                    f"host root, got {item!r}",
                )
            )
    return out


def _check_v18(metas: Mapping[str, SkillMeta]) -> list[tuple[Path, str, str]]:
    findings: list[tuple[Path, str, str]] = []
    for meta in metas.values():
        for i, item in enumerate(meta.consumes):
            producer = item.producer
            if not isinstance(producer, str) or not producer:
                continue
            if producer not in metas:
                findings.append(
                    (
                        meta.path,
                        f"consumes/{i}/producer",
                        f"consumes[{i}].producer '{producer}' "
                        "is not a skill in this tree",
                    )
                )
    return findings


def _append_missing_run_paths(
    findings: list[tuple[Path, str, str]],
    meta: SkillMeta,
    skill_dir: Path,
    run: tuple[str, ...],
    location_prefix: str,
    message_prefix: str,
) -> None:
    for arg_index, arg in enumerate(run):
        if not is_path_like_arg(arg, index=arg_index):
            continue
        if Path(arg).is_absolute():
            continue
        resolved = skill_dir / arg
        if not resolved.is_file():
            findings.append(
                (
                    meta.path,
                    f"{location_prefix}/{arg_index}",
                    f"{message_prefix} path {arg!r} "
                    "does not exist under the skill directory",
                )
            )


def _check_v19(metas: Mapping[str, SkillMeta]) -> list[tuple[Path, str, str]]:
    findings: list[tuple[Path, str, str]] = []
    command_owners: dict[str, str] = {}
    for skill_name, meta in metas.items():
        skill_dir = meta.path.parent
        _append_missing_run_paths(
            findings,
            meta,
            skill_dir,
            meta.run,
            "run",
            "run",
        )
        if meta.turn_context is not None:
            _append_missing_run_paths(
                findings,
                meta,
                skill_dir,
                meta.turn_context.run,
                "turn_context/run",
                "turn_context.run",
            )
        for i, decl in enumerate(meta.declarations):
            _append_missing_run_paths(
                findings,
                meta,
                skill_dir,
                decl.run,
                f"declarations/{i}/run",
                f"declarations[{i}].run",
            )
        for i, cmd in enumerate(meta.commands):
            _append_missing_run_paths(
                findings,
                meta,
                skill_dir,
                cmd.run,
                f"commands/{i}/run",
                f"commands[{i}].run",
            )
            owner = command_owners.get(cmd.name)
            if owner is not None and owner != skill_name:
                findings.append(
                    (
                        meta.path,
                        f"commands/{i}/name",
                        f"commands[{i}].name '{cmd.name}' "
                        f"duplicates command declared in skill '{owner}'",
                    )
                )
            elif owner is None:
                command_owners[cmd.name] = skill_name
    return findings


SKILL_RULES: tuple[Rule, ...] = (
    Rule("V3", "error", "set name to the directory name, or rename the directory", _check_v3),
    Rule("V13", "note", "add README.md next to SKILL.md that explains the scripts", _check_v13),
    Rule("V14", "error", "add side_effects to the frontmatter and list what the scripts write", _check_v14),
    Rule("V17", "warning", "write the path relative to the host root, without a leading / or ~", _check_v17),
)

SET_RULES: tuple[Rule, ...] = (
    Rule("V18", "error", "add a skill with that name to this tree, or fix the producer name", _check_v18),
    Rule("V19", "error", "create the file under the skill directory or fix the run path; give each command a unique name", _check_v19),
)

FENCE_RULES: tuple[Rule, ...] = (
    Rule(
        "V20",
        "error",
        'add "<code path> <skill>" to the ledger, or remove the reference',
        None,
    ),
    Rule("V21", "error", "remove the ledger line", None),
    Rule("V22", "error", 'ledger lines are "<path> <skill>"', None),
    Rule("V23", "error", "remove the duplicate line", None),
    Rule("V24", "error", None, None),
    Rule(
        "V29",
        "error",
        "name the skill in a constant and list it in the ledger, "
        "or call the skill through its own entry point",
        None,
    ),
)

PORTABLE_RULES: tuple[Rule, ...] = (
    Rule(
        "V25",
        "error",
        'add "<skill> <reason>" to the ledger, or move host dependencies into scripts/_host.py',
        None,
    ),
    Rule("V26", "error", "remove the ledger line", None),
    Rule("V27", "error", 'ledger lines are "<skill> <reason>"', None),
    Rule("V28", "error", "remove the duplicate line", None),
)

_FENCE_RULE_BY_CODE: dict[str, Rule] = {
    rule.code: rule for rule in FENCE_RULES + PORTABLE_RULES
}


def fence_finding(code: str, *, path: str, message: str) -> Finding:
    rule = _FENCE_RULE_BY_CODE[code]
    return Finding(
        code=rule.code,
        severity=rule.severity,
        path=path,
        message=message,
        hint=rule.hint,
    )


def _findings_from_rule(rule: Rule, raw: list[tuple[str, str]]) -> list[Finding]:
    return [
        Finding(
            code=rule.code,
            severity=rule.severity,
            path=path,
            message=message,
            hint=rule.hint,
        )
        for path, message in raw
    ]


def run_skill_rules(fm: dict, skill_md: Path) -> list[Finding]:
    findings: list[Finding] = []
    for rule in SKILL_RULES:
        raw = cast(SkillCheck, rule.check)(fm, skill_md)
        findings.extend(_findings_from_rule(rule, raw))
    return findings


def run_set_rules(
    metas: Mapping[str, SkillMeta],
) -> list[tuple[Path, Finding]]:
    findings: list[tuple[Path, Finding]] = []
    for rule in SET_RULES:
        raw = cast(SetCheck, rule.check)(metas)
        for skill_path, path, message in raw:
            findings.append(
                (
                    skill_path,
                    Finding(
                        code=rule.code,
                        severity=rule.severity,
                        path=path,
                        message=message,
                        hint=rule.hint,
                    ),
                )
            )
    return findings

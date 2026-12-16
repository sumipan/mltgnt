"""
mltgnt.skill.lint — structural validation of SKILL.md frontmatter (V1–V19).

Design: Issue #1383 U3, Issue #1832 (V10–V12), Issue #1828 V13, Issue #2066 (V14),
Issue #9183 (scripts/ detection ignores __pycache__ and dotfiles only)
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from mltgnt.skill.declarations import is_path_like_arg
from mltgnt.skill.models import SkillMeta
from mltgnt.skill.signals import PIPELINE_STATUS, is_name_shape


_ALLOWED_MUTATES = frozenset({"config", "env", "git", "github", "process"})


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


def lint_skill_meta(fm: dict, path: Path) -> list[str]:
    """Validate a frontmatter dict with V1–V17; return error message list.

    Empty list = pass. Warnings end with ``(warning)``.
    """
    errors: list[str] = []

    # V1: description non-empty
    if not fm.get("description"):
        errors.append("V1: description is required")

    # V2: triggers is a list
    triggers = fm.get("triggers")
    if triggers is not None and not isinstance(triggers, list):
        errors.append("V2: triggers must be a list")

    # V3: name == directory name
    name = fm.get("name") or path.parent.name
    if name != path.parent.name:
        errors.append(f"V3: name '{name}' does not match directory '{path.parent.name}'")

    # V4: skill_io ∈ {legacy, v1}
    skill_io = fm.get("skill_io", "legacy")
    if skill_io not in ("legacy", "v1"):
        errors.append(f"V4: skill_io must be 'legacy' or 'v1', got {skill_io!r}")

    # V5: skill_io: v1 → produces required
    if skill_io == "v1" and not fm.get("produces"):
        errors.append("V5: skill_io=v1 requires produces field")

    # V6–V7: produces structure
    produces = fm.get("produces")
    if produces is not None and isinstance(produces, dict):
        content_type = produces.get("content_type", "text/markdown")
        if not isinstance(content_type, str):
            errors.append(
                f"V6: produces.content_type must be str, got {type(content_type).__name__}"
            )
        artifacts = produces.get("artifacts") or []
        if isinstance(artifacts, list):
            for i, artifact in enumerate(artifacts):
                if not isinstance(artifact, dict) or "path" not in artifact or not isinstance(artifact["path"], str):
                    errors.append(f"V7: produces.artifacts[{i}].path is required")
    # If produces is not a dict, skip V6/V7 here; defer to V5/V4 etc.

    # V8: consumes[*].producer non-empty str
    consumes = fm.get("consumes") or []
    if isinstance(consumes, list):
        for i, item in enumerate(consumes):
            if not isinstance(item, dict):
                errors.append(f"V8: consumes[{i}].producer must be non-empty str")
            else:
                producer = item.get("producer")
                if not isinstance(producer, str) or not producer:
                    errors.append(f"V8: consumes[{i}].producer must be non-empty str")

    # V9: input_schema is dict (v1 only; legacy allows list form)
    if skill_io == "v1":
        input_schema = fm.get("input_schema")
        if input_schema is not None and not isinstance(input_schema, dict):
            errors.append(f"V9: input_schema must be dict, got {type(input_schema).__name__}")

    # V10–V12: side_effects (validate only when the key exists)
    if "side_effects" in fm:
        side_effects = fm["side_effects"]
        if not isinstance(side_effects, dict):
            errors.append("V10: side_effects must be a mapping")
        else:
            if "writes" in side_effects:
                writes = side_effects["writes"]
                if not isinstance(writes, list) or not all(isinstance(w, str) for w in writes):
                    errors.append(
                        "V10: side_effects.writes must be a list of strings"
                    )
                elif isinstance(writes, list):
                    for item in writes:
                        if item.startswith("/") or item.startswith("~"):
                            errors.append(
                                "V17: side_effects.writes must be relative to the "
                                f"host root, got '{item}' (warning)"
                            )
            if "network" in side_effects:
                network = side_effects["network"]
                if not isinstance(network, list) or not all(isinstance(n, str) for n in network):
                    errors.append(
                        "V11: side_effects.network must be a list of strings"
                    )
            if "mutates" in side_effects:
                mutates = side_effects["mutates"]
                if isinstance(mutates, list):
                    for value in mutates:
                        if value not in _ALLOWED_MUTATES:
                            errors.append(
                                "V12: side_effects.mutates values must be from "
                                "{config, env, git, github, process}"
                            )
                            break

    scripts_dir = path.parent / "scripts"
    has_scripts = _has_scripts(scripts_dir)

    # V14: scripts/ present + side_effects undeclared → error
    if has_scripts and "side_effects" not in fm:
        errors.append("V14: skills with scripts/ must declare side_effects")

    # V13: scripts/ present + no README.md → warning
    if has_scripts and not (path.parent / "README.md").is_file():
        errors.append("V13: skills with scripts/ should have README.md (warning)")

    # V15: status marker shape (Issue #9757)
    if produces is not None and isinstance(produces, dict):
        markers = produces.get("status_markers")
        if markers is not None and not isinstance(markers, list):
            errors.append(
                f"V15: produces.status_markers must be a list, "
                f"got {type(markers).__name__}"
            )
        elif markers:
            invalid: list[str] = []
            for marker in markers:
                if not isinstance(marker, str):
                    invalid.append(repr(marker))
                elif not is_name_shape(marker):
                    invalid.append(marker)
            if invalid:
                errors.append(
                    "V15: produces.status_markers has invalid entries: "
                    + ", ".join(invalid)
                )

    # V16: reserved declaration name (Issue #9757)
    decls_raw = fm.get("declarations")
    if (
        isinstance(decls_raw, list)
        and all(isinstance(d, dict) for d in decls_raw)
        and any(item.get("name") == PIPELINE_STATUS for item in decls_raw)
    ):
        errors.append(
            f"V16: declarations must not use reserved name {PIPELINE_STATUS}"
        )

    return errors


def lint_skill_set(metas: Mapping[str, SkillMeta]) -> list[tuple[Path, str]]:
    """V18–V19: cross-skill checks on a loaded skill set."""
    findings: list[tuple[Path, str]] = []
    for meta in metas.values():
        for i, item in enumerate(meta.consumes):
            producer = item.producer
            if not isinstance(producer, str) or not producer:
                continue
            if producer not in metas:
                findings.append(
                    (
                        meta.path,
                        f"V18: consumes[{i}].producer '{producer}' "
                        "is not a skill in this tree",
                    )
                )

    command_owners: dict[str, str] = {}
    for skill_name, meta in metas.items():
        skill_dir = meta.path.parent
        for i, cmd in enumerate(meta.commands):
            for arg_index, arg in enumerate(cmd.run):
                if not is_path_like_arg(arg, index=arg_index):
                    continue
                resolved = Path(arg) if Path(arg).is_absolute() else skill_dir / arg
                if not resolved.is_file():
                    findings.append(
                        (
                            meta.path,
                            f"V19: commands[{i}].run path {arg!r} "
                            "does not exist under the skill directory",
                        )
                    )
            owner = command_owners.get(cmd.name)
            if owner is not None and owner != skill_name:
                findings.append(
                    (
                        meta.path,
                        f"V19: commands[{i}].name '{cmd.name}' "
                        f"duplicates command declared in skill '{owner}'",
                    )
                )
            elif owner is None:
                command_owners[cmd.name] = skill_name

    return findings

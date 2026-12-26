"""
mltgnt.skill.loader — glob SKILL.md and parse frontmatter.

Design: Issue #124 §6.2
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from mltgnt._atomic_write import atomic_write_text
from mltgnt.bridges.files_adapter import md_read
from mltgnt.skill.lint import lint_skill_meta
from mltgnt.skill.schema import Finding, unknown_top_level_keys
from mltgnt.skill.commands import parse_commands_frontmatter
from mltgnt.skill.turn_context import parse_turn_context_frontmatter
from mltgnt.skill.declarations import (
    parse_declarations_frontmatter,
    parse_run_frontmatter,
)
from mltgnt.skill.requires import (
    parse_bin_frontmatter,
    parse_env_passthrough_frontmatter,
    parse_requires_frontmatter,
)
from mltgnt.skill.models import (
    ArtifactSpec,
    ConsumesSpec,
    ProducesSpec,
    SideEffectsSpec,
    SkillFile,
    SkillLoadError,
    SkillMeta,
)

_log = logging.getLogger(__name__)


def _write_unresolved_diagnosis(
    diagnostics_dir: Path,
    skill_name: str,
    skill_path: Path,
    base: Path,
    error_findings: list[Finding],
) -> None:
    """Write lint-failure diagnostics JSON to `diagnostics_dir/{skill_name}.json`."""
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    errors = [
        {
            "id": finding.code,
            "message": f"{finding.code}: {finding.message}"
            + (f" (hint: {finding.hint})" if finding.hint else ""),
        }
        for finding in error_findings
    ]
    payload = {
        "skill_name": skill_name,
        "path": str(skill_path.relative_to(base)),
        "errors": errors,
    }
    atomic_write_text(
        diagnostics_dir / f"{skill_name}.json",
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )


def _clear_unresolved_diagnosis(diagnostics_dir: Path, skill_name: str) -> None:
    """Delete diagnostics JSON for a resolved skill."""
    diag = diagnostics_dir / f"{skill_name}.json"
    if diag.is_file():
        diag.unlink()


def iter_skill_files(base: Path, entry_file: str = "SKILL.md") -> list[Path]:
    """List SKILL.md paths under base, skipping directories whose names start with _."""
    base = Path(base)
    if not base.exists():
        return []
    found: list[Path] = []
    for skill_file in sorted(base.rglob(entry_file)):
        rel_parts = skill_file.relative_to(base).parts[:-1]
        if any(part.startswith("_") for part in rel_parts):
            continue
        found.append(skill_file)
    return found


def build_meta(fm: dict, path: Path) -> SkillMeta:
    """Build SkillMeta from a frontmatter dict (public API)."""
    name: str = fm.get("name") or path.parent.name
    description: str | None = fm.get("description")
    if not description:
        raise ValueError("description field is required")
    argument_hint: str = fm.get("argument_hint") or ""
    model: str | None = fm.get("model") or None
    triggers_raw = fm.get("triggers")
    if triggers_raw is None:
        triggers: list[str] = []
    elif not isinstance(triggers_raw, list):
        raise ValueError(f"triggers field must be a list: {triggers_raw!r}")
    else:
        triggers = [str(t) for t in triggers_raw]

    tools_raw = fm.get("tools")
    if tools_raw is None:
        tools: list[str] = []
    elif not isinstance(tools_raw, list):
        raise ValueError(f"tools field must be a list: {tools_raw!r}")
    else:
        tools = [str(t) for t in tools_raw]

    skill_io: str = fm.get("skill_io", "legacy")
    input_schema: dict = fm.get("input_schema") or {}

    produces_raw = fm.get("produces")
    produces: ProducesSpec | None = None
    if produces_raw is not None and isinstance(produces_raw, dict):
        artifacts_raw = produces_raw.get("artifacts") or []
        artifacts = [
            ArtifactSpec(
                path=a["path"],
                role=a.get("role", "primary"),
            )
            for a in artifacts_raw
            if isinstance(a, dict) and "path" in a
        ]
        produces = ProducesSpec(
            content_type=produces_raw.get("content_type", "text/markdown"),
            artifacts=artifacts,
            status_markers=produces_raw.get("status_markers") or [],
        )

    consumes_raw = fm.get("consumes") or []
    consumes: list[ConsumesSpec] = []
    if isinstance(consumes_raw, list):
        for c in consumes_raw:
            if isinstance(c, dict) and "producer" in c:
                consumes.append(
                    ConsumesSpec(
                        producer=c["producer"],
                        content_type=c.get("content_type", "text/markdown"),
                    )
                )

    se_raw = fm.get("side_effects")
    side_effects: SideEffectsSpec | None = None
    if isinstance(se_raw, dict):
        side_effects = SideEffectsSpec(
            writes=se_raw.get("writes") or [],
            network=se_raw.get("network") or [],
            mutates=se_raw.get("mutates") or [],
            conditional=se_raw.get("conditional") or [],
        )

    declarations = parse_declarations_frontmatter(fm.get("declarations"))
    commands = parse_commands_frontmatter(fm.get("commands"))
    skill_run = parse_run_frontmatter(fm.get("run"))
    requires = parse_requires_frontmatter(fm.get("requires"))
    turn_context = parse_turn_context_frontmatter(fm.get("turn_context"))
    if (
        "env_passthrough" in fm
        and not skill_run
        and not (turn_context is not None and turn_context.run)
    ):
        raise ValueError(
            "env_passthrough is only for skills with run or turn_context.run"
        )
    env_passthrough = parse_env_passthrough_frontmatter(
        fm.get("env_passthrough") if "env_passthrough" in fm else None
    )
    bin_names = parse_bin_frontmatter(fm.get("bin") if "bin" in fm else None)

    return SkillMeta(
        name=name,
        description=str(description).strip(),
        argument_hint=argument_hint,
        model=model,
        path=path.resolve(),
        triggers=triggers,
        tools=tools,
        skill_io=skill_io,
        input_schema=input_schema,
        produces=produces,
        consumes=consumes,
        side_effects=side_effects,
        declarations=declarations,
        commands=commands,
        turn_context=turn_context,
        run=skill_run,
        requires=requires,
        env_passthrough=env_passthrough,
        bin=bin_names,
    )


def discover(
    paths: list[Path],
    entry_file: str = "SKILL.md",
    *,
    diagnostics_dir: Path | None = None,
) -> dict[str, SkillMeta]:
    """
    Recursively find SKILL.md under the given paths; parse frontmatter only.

    Returns: {skill_name: SkillMeta}. First wins on name collision (warn on stderr).
    Skip individual parse errors after logging to stderr.

    diagnostics_dir:
        None (default): do not write diagnostics JSON.
        When set, write lint failures to ``diagnostics_dir/{name}.json``
        and delete stale JSON on pass.
    """
    result: dict[str, SkillMeta] = {}

    for base in paths:
        base = Path(base)
        if not base.exists():
            _log.debug("Path does not exist (no skills loaded from it): %s", base)
            continue

        for skill_file in iter_skill_files(base, entry_file):
            try:
                md = md_read(str(skill_file.relative_to(base)), repo_root=base)
                meta = build_meta(md.frontmatter, skill_file)
            except Exception as e:
                err_hint = getattr(e, "hint", None)
                hint_text = f" (hint: {err_hint})" if err_hint else ""
                _log.error(
                    "Parse error (skill not loaded): %s: %s%s "
                    "(fix the SKILL.md frontmatter)",
                    skill_file,
                    e,
                    hint_text,
                )
                continue

            findings = lint_skill_meta(md.frontmatter, skill_file)
            error_findings = [f for f in findings if f.severity == "error"]
            if error_findings:
                for finding in error_findings:
                    hint_text = f" (hint: {finding.hint})" if finding.hint else ""
                    _log.error(
                        "skill lint failed: %s: %s: %s%s "
                        "(fix SKILL.md; the skill is not loaded)",
                        skill_file,
                        finding.code,
                        finding.message,
                        hint_text,
                    )
                if diagnostics_dir is not None:
                    _write_unresolved_diagnosis(
                        diagnostics_dir,
                        meta.name,
                        skill_file,
                        base,
                        error_findings,
                    )
                continue

            if diagnostics_dir is not None:
                _clear_unresolved_diagnosis(diagnostics_dir, meta.name)

            for finding in findings:
                if finding.severity == "warning":
                    _log.warning(
                        "skill lint warning: %s: %s: %s (fix SKILL.md to clear it)",
                        skill_file,
                        finding.code,
                        finding.message,
                    )

            if meta.name in result:
                _log.warning(
                    "Duplicate skill name (first wins): '%s' (%s vs %s); "
                    "rename one of them",
                    meta.name,
                    result[meta.name].path,
                    meta.path,
                )
                continue

            skill_dir = skill_file.parent
            knowledge_paths: list[Path] = []
            single = skill_dir / "knowledge.md"
            if single.is_file():
                knowledge_paths.append(single)
            subdir = skill_dir / "knowledge"
            if subdir.is_dir():
                knowledge_paths.extend(sorted(subdir.glob("*.md")))
            meta.knowledge_paths = knowledge_paths

            result[meta.name] = meta

    return result


def load(meta: SkillMeta) -> SkillFile:
    """
    Read the full text from SkillMeta.path and return SkillFile.

    Raises:
        FileNotFoundError: File missing
        ValueError: Frontmatter parse failed
        SkillLoadError: Unknown top-level frontmatter key (code SKILL_UNKNOWN_KEY)
    """
    path = meta.path
    if not path.exists():
        raise FileNotFoundError(f"SKILL.md not found: {path}")

    md = md_read(path.name, repo_root=path.parent)
    unknown = unknown_top_level_keys(md.frontmatter)
    if unknown:
        keys = ", ".join(
            f.message.removeprefix("Additional property ").removesuffix(" is not allowed")
            for f in unknown
        )
        raise SkillLoadError(
            f"{path}: unknown frontmatter key(s): {keys}",
            code="SKILL_UNKNOWN_KEY",
            hint="; ".join(f.hint for f in unknown if f.hint),
        )
    loaded_meta = build_meta(md.frontmatter, path)
    return SkillFile(meta=loaded_meta, body=md.content)

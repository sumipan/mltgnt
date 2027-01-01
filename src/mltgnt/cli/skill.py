"""mltgnt.cli.skill — skill lint and explain subcommands (Issue #9757)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mltgnt.bridges.ghdag_bridge import strip_reply_block
from mltgnt.bridges.files_adapter import md_read
from mltgnt.exceptions import ConfigError
from mltgnt.skill import check_fence, check_import_fence, check_portable
from mltgnt.skill.lint import lint_skill_meta, lint_skill_set
from mltgnt.skill.models import SkillMeta
from mltgnt.skill.schema import Finding
from mltgnt.skill.catalog import build_catalog, render_markdown
from mltgnt.skill.loader import build_meta, iter_skill_files
from mltgnt.skill.signals import split_signals

_LINT_HELP = (
    "Validate SKILL.md files under a skills tree. "
    "Each issue is printed as "
    "<SKILL.md>: <severity>: <code>: <message> "
    "(severity is error, warning, or note). "
    "By default only error and warning lines are shown; use --all to include "
    "note (e.g. V13 scripts/ without README). "
    "V13 is not reported unless --all is set. "
    "exits 1 if any error line is printed; warning: lines and note lines "
    "do not affect the exit code. "
    "V18 checks the whole skill tree (consumes producer names must exist); "
    "it is an error here but does not stop skill loading (discover)."
)


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    skill_parser = subparsers.add_parser("skill", help="Skill metadata commands")
    skill_sub = skill_parser.add_subparsers(dest="skill_cmd", required=True)

    lint_parser = skill_sub.add_parser(
        "lint",
        help="Lint SKILL.md frontmatter under a directory",
        description=_LINT_HELP,
    )
    lint_parser.add_argument(
        "skills_dir",
        help="Root directory to search for SKILL.md files",
    )
    lint_parser.add_argument(
        "--all",
        action="store_true",
        help="Also print note-severity findings (unknown keys, V13, etc.)",
    )
    lint_parser.add_argument(
        "--json",
        action="store_true",
        help="Print findings as a JSON array on stdout",
    )
    lint_parser.set_defaults(handler=_lint)

    explain_parser = skill_sub.add_parser(
        "explain",
        help="Show how skill output would be parsed from a result file",
    )
    explain_parser.add_argument(
        "skill_dir",
        help="Skill directory containing SKILL.md",
    )
    explain_parser.add_argument(
        "--result",
        required=True,
        help="Path to a result file (markdown) to parse",
    )
    explain_parser.set_defaults(handler=_explain)

    fence_parser = skill_sub.add_parser(
        "fence",
        help="Check host code for unlisted skill name references",
    )
    fence_parser.add_argument(
        "skills_dir",
        help="Root directory of the skills tree",
    )
    fence_parser.add_argument(
        "--ledger",
        required=True,
        help="Ledger file listing allowed (path, skill) pairs",
    )
    fence_parser.add_argument(
        "--code",
        action="append",
        required=True,
        help="Host code file or directory to scan (repeatable)",
    )
    fence_parser.add_argument(
        "--json",
        action="store_true",
        help="Print findings as a JSON array on stdout",
    )
    fence_parser.set_defaults(handler=_fence)

    import_fence_parser = skill_sub.add_parser(
        "import-fence",
        help="Check skill scripts for unlisted host package imports",
    )
    import_fence_parser.add_argument(
        "skills_dir",
        help="Root directory of the skills tree",
    )
    import_fence_parser.add_argument(
        "--tools",
        required=True,
        help="Ledger of tool modules skill scripts may import",
    )
    import_fence_parser.add_argument(
        "--ledger",
        required=True,
        help="Ledger of allowed (skill, module) violations",
    )
    import_fence_parser.add_argument(
        "--package",
        action="append",
        required=True,
        help="Top-level host package names to track (repeatable)",
    )
    import_fence_parser.set_defaults(handler=_import_fence)

    portable_parser = skill_sub.add_parser(
        "portable",
        help="Check skills for portable vs host-coupled patterns",
    )
    portable_parser.add_argument(
        "skills_dir",
        help="Root directory of the skills tree",
    )
    portable_parser.add_argument(
        "--ledger",
        required=True,
        help="Ledger file listing skills that are bound to the host (stage 0)",
    )
    portable_parser.add_argument(
        "--package",
        action="append",
        required=True,
        help="Top-level host package names to track (repeatable)",
    )
    portable_parser.add_argument(
        "--root-env",
        action="append",
        default=[],
        help="Host root environment variable names (repeatable)",
    )
    portable_parser.add_argument(
        "--json",
        action="store_true",
        help="Print stages and findings as JSON on stdout",
    )
    portable_parser.set_defaults(handler=_portable)

    catalog_parser = skill_sub.add_parser(
        "catalog",
        help="Build a markdown table of skills from git history at a revision",
    )
    catalog_parser.add_argument(
        "skills_dir",
        help="Skills directory path relative to --repo",
    )
    catalog_parser.add_argument(
        "--repo",
        default=".",
        help="Git repository path (default: current directory)",
    )
    catalog_parser.add_argument(
        "--rev",
        default="HEAD",
        help="Revision to read (default: HEAD)",
    )
    catalog_parser.add_argument(
        "--issue-repo",
        default=None,
        help="OWNER/REPO for bare #N issue references",
    )
    catalog_parser.add_argument(
        "--titles",
        default=None,
        help="JSON file mapping OWNER/REPO#N to issue titles",
    )
    catalog_parser.add_argument(
        "--out",
        default=None,
        help="Write markdown to this file instead of stdout",
    )
    catalog_parser.set_defaults(handler=_catalog)


def execute(args: argparse.Namespace) -> int:
    return int(args.handler(args))


def _lint_line(skill_path: Path, finding: Finding) -> str:
    return f"{skill_path}: {finding.severity}: {finding.code}: {finding.message}"


def _lint_json_row(skill_path: Path, finding: Finding) -> dict[str, object]:
    return {
        "skill": str(skill_path),
        "code": finding.code,
        "severity": finding.severity,
        "path": finding.path,
        "message": finding.message,
        "hint": finding.hint,
    }


def _load_hint(exc: Exception, *, stage: str) -> str:
    if stage == "md_read":
        if isinstance(exc, UnicodeDecodeError):
            return "save SKILL.md as UTF-8"
        return "fix the YAML frontmatter between the --- lines"
    return "fix the frontmatter field named in the message; a skill needs a description"


def _lint_load_error_row(
    skill_path: Path, exc: Exception, *, hint: str
) -> dict[str, object]:
    return {
        "skill": str(skill_path),
        "code": "LOAD",
        "severity": "error",
        "path": "",
        "message": f"cannot load: {exc}",
        "hint": hint,
    }


def _lint(args: argparse.Namespace) -> int:
    base = Path(args.skills_dir)
    skill_files = iter_skill_files(base)
    if not skill_files:
        raise ConfigError(
            f"no SKILL.md files under {base}",
            hint="pass a directory that contains SKILL.md files",
        )

    show_notes = bool(args.all)
    as_json = bool(args.json)
    issues = 0
    metas: dict[str, SkillMeta] = {}
    json_rows: list[dict[str, object]] = []
    display_path: dict[Path, Path] = {}

    def emit(skill_path: Path, finding: Finding) -> None:
        nonlocal issues
        if finding.severity == "note" and not show_notes:
            return
        if as_json:
            json_rows.append(_lint_json_row(skill_path, finding))
        else:
            print(_lint_line(skill_path, finding))
        if finding.severity == "error":
            issues += 1

    for skill_file in skill_files:
        rel = skill_file.relative_to(base)
        try:
            md = md_read(str(rel), repo_root=base)
        except Exception as exc:
            if as_json:
                json_rows.append(_lint_load_error_row(
                        skill_file, exc, hint=_load_hint(exc, stage="md_read")
                    )
                )
            else:
                print(f"{skill_file}: error: cannot load: {exc}")
            issues += 1
            continue
        try:
            meta = build_meta(md.frontmatter, skill_file)
        except Exception as exc:
            if as_json:
                json_rows.append(_lint_load_error_row(
                        skill_file, exc, hint=_load_hint(exc, stage="build_meta")
                    )
                )
            else:
                print(f"{skill_file}: error: cannot load: {exc}")
            issues += 1
            continue

        if meta.name not in metas:
            metas[meta.name] = meta
            display_path[meta.path] = skill_file

        for finding in lint_skill_meta(md.frontmatter, skill_file):
            emit(skill_file, finding)

    for skill_path, finding in lint_skill_set(metas):
        emit(display_path.get(skill_path, skill_path), finding)

    if as_json:
        json.dump(json_rows, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")

    return 1 if issues else 0


def _catalog(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    titles: dict[str, str] | None = None
    if args.titles is not None:
        titles_path = Path(args.titles)
        titles_hint = (
            f"fix {titles_path}: it must be a JSON object mapping "
            "OWNER/REPO#N to issue titles"
        )
        try:
            raw = titles_path.read_text(encoding="utf-8")
            loaded = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ConfigError(
                f"cannot read titles file {titles_path}: {exc}", hint=titles_hint
            ) from exc
        if not isinstance(loaded, dict):
            raise ConfigError(
                f"titles file must be a JSON object: {titles_path}", hint=titles_hint
            )
        titles = {str(k): str(v) for k, v in loaded.items()}

    entries = build_catalog(
        repo,
        args.skills_dir,
        rev=args.rev,
        issue_repo=args.issue_repo,
    )

    markdown = render_markdown(entries, titles)
    if args.out is not None:
        Path(args.out).write_text(markdown, encoding="utf-8")
    else:
        sys.stdout.write(markdown)
    return 0


def _fence(args: argparse.Namespace) -> int:
    results = check_fence(
        Path(args.skills_dir),
        Path(args.ledger),
        [Path(p) for p in args.code],
        ledger_ref=args.ledger,
        code_refs=list(args.code),
    )
    as_json = bool(args.json)
    json_rows: list[dict[str, object]] = []
    for file, finding in results:
        if as_json:
            json_rows.append(_lint_json_row(Path(file), finding))
        else:
            location = file if not finding.path else f"{file}:{finding.path}"
            print(_lint_line(Path(location), finding))
    if as_json:
        json.dump(json_rows, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")
    return 1 if results else 0


def _import_fence(args: argparse.Namespace) -> int:
    lines = check_import_fence(
        Path(args.skills_dir),
        Path(args.tools),
        Path(args.ledger),
        list(args.package),
        tools_ref=args.tools,
        ledger_ref=args.ledger,
    )
    for line in lines:
        print(line)
    return 1 if lines else 0


def _portable(args: argparse.Namespace) -> int:
    stages, findings = check_portable(
        Path(args.skills_dir),
        Path(args.ledger),
        list(args.package),
        list(args.root_env),
        ledger_ref=args.ledger,
    )
    as_json = bool(args.json)
    if as_json:
        payload = {
            "skills": [
                {
                    "skill": row.skill,
                    "stage": row.stage,
                    "reasons": list(row.reasons),
                    "listed": row.listed,
                }
                for row in stages
            ],
            "findings": [
                _lint_json_row(Path(loc), finding) for loc, finding in findings
            ],
        }
        json.dump(payload, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")
        return 1 if findings else 0

    for file, finding in findings:
        location = file if not finding.path else f"{file}:{finding.path}"
        print(_lint_line(Path(location), finding))
    return 1 if findings else 0


def _explain(args: argparse.Namespace) -> int:
    skill_dir = Path(args.skill_dir)
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        raise ConfigError(
            f"SKILL.md not found: {skill_md}",
            hint="pass a skill directory that contains SKILL.md",
        )

    result_path = Path(args.result)
    if not result_path.is_file():
        raise ConfigError(
            f"result file not found: {result_path}",
            hint="pass an existing result file with --result",
        )

    try:
        md = md_read(skill_md.name, repo_root=skill_dir)
        meta = build_meta(md.frontmatter, skill_md)
    except Exception as exc:
        raise ConfigError(
            f"cannot load skill: {exc}",
            hint="fix the SKILL.md frontmatter, then run 'mltgnt skill lint' on the skill directory",
        ) from exc

    try:
        raw = result_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(
            f"cannot read result file {result_path}: {exc}",
            hint="pass a readable UTF-8 text file with --result",
        ) from exc

    split = split_signals(strip_reply_block(raw), meta)
    payload = {
        "body": split.body,
        "status": split.status,
        "declarations": [
            {
                "name": line.declaration.name,
                "payload": line.payload,
                "mark": line.mark,
            }
            for line in split.declarations
        ],
        "violations": list(split.violations),
    }
    json.dump(payload, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0

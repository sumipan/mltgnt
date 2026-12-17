"""mltgnt.cli.skill — skill lint and explain subcommands (Issue #9757)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mltgnt.bridges.ghdag_bridge import strip_reply_block
from mltgnt.bridges.files_adapter import md_read
from mltgnt.exceptions import ConfigError, MltgntError
from mltgnt.skill._fence import check_fence
from mltgnt.skill._import_fence import check_import_fence
from mltgnt.skill.lint import lint_skill_meta, lint_skill_set
from mltgnt.skill.models import SkillMeta
from mltgnt.skill.catalog import build_catalog, render_markdown
from mltgnt.skill.loader import build_meta, iter_skill_files
from mltgnt.skill.signals import split_signals

_LINT_HELP = (
    "Validate SKILL.md files under a skills tree. "
    "Prints one line per issue; exits 1 if any error: line is printed. "
    "Messages ending in (warning) are printed as warning: and do not affect "
    "the exit code. V13 (scripts/ without README) is not reported. "
    "V15 and V16 are errors: skills that violate them are not loaded. "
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


def _lint(args: argparse.Namespace) -> int:
    base = Path(args.skills_dir)
    skill_files = iter_skill_files(base)
    if not skill_files:
        raise ConfigError(f"no SKILL.md files under {base}")

    issues = 0
    metas: dict[str, SkillMeta] = {}
    for skill_file in skill_files:
        rel = skill_file.relative_to(base)
        try:
            md = md_read(str(rel), repo_root=base)
        except Exception as exc:
            print(f"{skill_file}: error: cannot load: {exc}")
            issues += 1
            continue
        try:
            meta = build_meta(md.frontmatter, skill_file)
        except Exception as exc:
            print(f"{skill_file}: error: cannot load: {exc}")
            issues += 1
            continue

        if meta.name not in metas:
            metas[meta.name] = meta

        for message in lint_skill_meta(md.frontmatter, skill_file):
            if message.startswith("V13:"):
                continue
            if message.endswith("(warning)"):
                print(f"{skill_file}: warning: {message}")
                continue
            print(f"{skill_file}: error: {message}")
            issues += 1

    for skill_path, message in lint_skill_set(metas):
        print(f"{skill_path}: error: {message}")
        issues += 1

    return 1 if issues else 0


def _catalog(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    titles: dict[str, str] | None = None
    if args.titles is not None:
        titles_path = Path(args.titles)
        try:
            raw = titles_path.read_text(encoding="utf-8")
            loaded = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if not isinstance(loaded, dict):
            print("titles file must be a JSON object", file=sys.stderr)
            return 1
        titles = {str(k): str(v) for k, v in loaded.items()}

    try:
        entries = build_catalog(
            repo,
            args.skills_dir,
            rev=args.rev,
            issue_repo=args.issue_repo,
        )
    except MltgntError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    markdown = render_markdown(entries, titles)
    if args.out is not None:
        Path(args.out).write_text(markdown, encoding="utf-8")
    else:
        sys.stdout.write(markdown)
    return 0


def _fence(args: argparse.Namespace) -> int:
    lines = check_fence(
        Path(args.skills_dir),
        Path(args.ledger),
        [Path(p) for p in args.code],
        ledger_ref=args.ledger,
        code_refs=list(args.code),
    )
    for line in lines:
        print(line)
    return 1 if lines else 0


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


def _explain(args: argparse.Namespace) -> int:
    skill_dir = Path(args.skill_dir)
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        raise ConfigError(f"SKILL.md not found: {skill_md}")

    result_path = Path(args.result)
    if not result_path.is_file():
        raise ConfigError(f"result file not found: {result_path}")

    try:
        md = md_read(skill_md.name, repo_root=skill_dir)
        meta = build_meta(md.frontmatter, skill_md)
    except Exception as exc:
        raise ConfigError(f"cannot load skill: {exc}") from exc

    try:
        raw = result_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read result file: {exc}") from exc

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

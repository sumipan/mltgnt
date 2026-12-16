"""Build a skills catalog from git history and SKILL.md at a fixed revision."""

from __future__ import annotations

import logging
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from mltgnt.exceptions import MltgntError

__all__ = ["CatalogEntry", "IssueRef", "build_catalog", "render_markdown"]

_log = logging.getLogger(__name__)

_SKILL_MD = "SKILL.md"

_EXPLICIT_ISSUE_RE = re.compile(
    r"\b(?:refs|closes|fixes|resolves)\s*:?\s*"
    r"(?:"
    r"(?P<owner_repo>[\w.-]+/[\w.-]+)#(?P<num_owner>\d+)"
    r"|#(?P<num_plain>\d+)"
    r")",
    re.IGNORECASE,
)
_SUBJECT_PAREN_RE = re.compile(r"\(#(\d+)\)")
_SUBJECT_ISSUE_RE = re.compile(r"issue\s+#(\d+)", re.IGNORECASE)
_MERGE_PR_RE = re.compile(
    r"^Merge pull request #\d+ from \S+/(.+)$",
    re.IGNORECASE,
)
_BRANCH_ISSUE_RE = re.compile(r"issue-(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class IssueRef:
    repo: str | None
    number: int


@dataclass(frozen=True)
class CatalogEntry:
    name: str
    description: str
    issue: IssueRef | None
    updated: str
    path: str


def _split_yaml_frontmatter(text: str) -> tuple[dict[str, Any] | None, str]:
    stripped = text.lstrip("\ufeff")
    if not stripped.startswith("---"):
        return {}, text
    lines = stripped.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end: int | None = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, text
    yaml_text = "\n".join(lines[1:end])
    body = "\n".join(lines[end + 1 :])
    try:
        meta = yaml.safe_load(yaml_text)
    except yaml.YAMLError:
        return None, body
    if not isinstance(meta, dict):
        return None, body
    return meta, body


def _git(repo: Path, *args: str) -> str:
    cmd = ["git", "-C", str(repo), "-c", "core.quotepath=off", *args]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        message = (exc.stderr or exc.stdout or str(exc)).strip().splitlines()
        raise MltgntError(message[0] if message else "git command failed") from exc
    return result.stdout


def _skill_folder_from_path(skills_dir: str, path: str) -> str | None:
    prefix = skills_dir.rstrip("/") + "/"
    if not path.startswith(prefix):
        return None
    rest = path[len(prefix) :]
    if not rest:
        return None
    folder = rest.split("/", 1)[0]
    if not folder or folder.startswith("_"):
        return None
    return folder


def _first_sentence(description: str) -> str:
    collapsed = " ".join(description.split())
    if not collapsed:
        return ""
    ends = [idx + 1 for idx in (collapsed.find("\u3002"), collapsed.find(". ")) if idx != -1]
    if ends:
        return collapsed[: min(ends)].strip()
    return collapsed.strip()


def _escape_table_cell(value: str) -> str:
    return value.replace("|", "\\|")


def _parse_issue_from_message(
    subject: str,
    body: str,
    *,
    issue_repo: str | None,
) -> IssueRef | None:
    full = f"{subject}\n{body}"

    m = _EXPLICIT_ISSUE_RE.search(full)
    if m:
        if m.group("num_owner"):
            return IssueRef(
                repo=m.group("owner_repo"),
                number=int(m.group("num_owner")),
            )
        return IssueRef(
            repo=issue_repo,
            number=int(m.group("num_plain")),
        )

    m = _SUBJECT_PAREN_RE.search(subject)
    if m:
        return IssueRef(repo=issue_repo, number=int(m.group(1)))

    m = _SUBJECT_ISSUE_RE.search(subject)
    if m:
        return IssueRef(repo=issue_repo, number=int(m.group(1)))

    return None


def _parse_issue_from_merge(subject: str, *, issue_repo: str | None) -> IssueRef | None:
    m = _MERGE_PR_RE.match(subject.strip())
    if not m:
        return None
    branch = m.group(1)
    bm = _BRANCH_ISSUE_RE.search(branch)
    if not bm:
        return None
    return IssueRef(repo=issue_repo, number=int(bm.group(1)))


def _first_parent_commits(repo: Path, rev: str) -> set[str]:
    out = _git(repo, "rev-list", "--first-parent", rev)
    return {line for line in out.splitlines() if line}


def _introducing_merge(repo: Path, rev: str, commit: str) -> str | None:
    out = _git(
        repo,
        "rev-list",
        "--first-parent",
        "--merges",
        "--ancestry-path",
        f"{commit}..{rev}",
    )
    lines = [line for line in out.splitlines() if line]
    if not lines:
        return None
    return lines[-1]


def _first_added_commits(
    repo: Path,
    rev: str,
    skills_dir: str,
    folders: set[str],
) -> dict[str, tuple[str, str, str]]:
    prefix = skills_dir.rstrip("/") + "/"
    out = _git(
        repo,
        "log",
        rev,
        "--reverse",
        "--diff-filter=A",
        "--format=%x1e%H%x1f%s%x1f%B%x1f",
        "--name-only",
        "--",
        prefix,
    )
    found: dict[str, tuple[str, str, str]] = {}
    for chunk in out.split("\x1e"):
        parts = chunk.split("\x1f")
        if len(parts) != 4:
            continue
        commit_hash, subject, body, names = parts
        for line in names.splitlines():
            folder = _skill_folder_from_path(skills_dir, line.strip())
            if folder is None or folder not in folders or folder in found:
                continue
            found[folder] = (commit_hash.strip(), subject, body)
    return found
    for chunk in out.split(">>>"):
        chunk = chunk.strip()
        if not chunk:
            continue
        lines = chunk.splitlines()
        if len(lines) < 2:
            continue
        commit_hash, subject = lines[0], lines[1]
        body_lines: list[str] = []
        file_lines: list[str] = []
        for line in lines[2:]:
            stripped = line.strip()
            if not stripped:
                if not file_lines:
                    body_lines.append(line)
                continue
            if _skill_folder_from_path(skills_dir, stripped):
                file_lines.append(stripped)
            elif not file_lines:
                body_lines.append(line)
        body = "\n".join(body_lines)
        for path in file_lines:
            path = path.strip()
            if not path:
                continue
            folder = _skill_folder_from_path(skills_dir, path)
            if folder is None or folder not in folders or folder in found:
                continue
            found[folder] = (commit_hash, subject, body)
    return found


def _last_updated_dates(
    repo: Path,
    rev: str,
    skills_dir: str,
    folders: set[str],
) -> dict[str, str]:
    prefix = skills_dir.rstrip("/") + "/"
    cmd = [
        "git",
        "-C",
        str(repo),
        "-c",
        "core.quotepath=off",
        "log",
        rev,
        "--format=%cs",
        "--name-only",
        "--",
        prefix,
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    needed = set(folders)
    dates: dict[str, str] = {}
    current_date = ""
    _date_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    try:
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\n")
            if not line:
                continue
            if _date_re.match(line):
                current_date = line
                continue
            folder = _skill_folder_from_path(skills_dir, line)
            if folder is None or folder not in needed or folder in dates:
                continue
            dates[folder] = current_date
            needed.discard(folder)
            if not needed:
                proc.terminate()
                break
    finally:
        proc.stdout.close()
        proc.wait()
    return dates


def _list_skill_folders(repo: Path, rev: str, skills_dir: str) -> dict[str, str]:
    skills_dir = skills_dir.strip("/")
    try:
        _git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}")
    except MltgntError as exc:
        raise MltgntError(str(exc)) from exc

    tree_ref = f"{rev}:{skills_dir}"
    try:
        tree_out = _git(repo, "ls-tree", tree_ref)
    except MltgntError as exc:
        raise MltgntError(f"path not found at {rev}: {skills_dir}") from exc

    if not tree_out.strip():
        raise MltgntError(f"path not found at {rev}: {skills_dir}")

    folders: dict[str, str] = {}
    for line in tree_out.splitlines():
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        meta, name = parts
        meta_parts = meta.split()
        if len(meta_parts) < 2 or meta_parts[1] != "tree":
            continue
        if name.startswith("_"):
            continue
        skill_md = f"{skills_dir}/{name}/{_SKILL_MD}"
        try:
            _git(repo, "cat-file", "-e", f"{rev}:{skill_md}")
        except MltgntError:
            continue
        folders[name] = skill_md
    return folders


def build_catalog(
    repo: Path,
    skills_dir: str,
    rev: str = "HEAD",
    *,
    issue_repo: str | None = None,
) -> list[CatalogEntry]:
    repo = Path(repo)
    skills_dir = skills_dir.strip("/")
    try:
        _git(repo, "rev-parse", "--is-inside-work-tree")
    except MltgntError as exc:
        raise MltgntError(str(exc)) from exc

    folder_to_md = _list_skill_folders(repo, rev, skills_dir)
    if not folder_to_md:
        return []

    first_parents = _first_parent_commits(repo, rev)
    first_adds = _first_added_commits(
        repo, rev, skills_dir, set(folder_to_md.keys())
    )
    updated_dates = _last_updated_dates(
        repo, rev, skills_dir, set(folder_to_md.keys())
    )

    entries: list[CatalogEntry] = []
    for folder in sorted(folder_to_md):
        skill_md_path = folder_to_md[folder]
        rel_path = f"{skills_dir}/{folder}"
        try:
            content = _git(repo, "show", f"{rev}:{skill_md_path}")
        except MltgntError as exc:
            _log.warning("skip %s: cannot read SKILL.md: %s", rel_path, exc)
            continue
        meta, _body = _split_yaml_frontmatter(content)
        if meta is None:
            _log.warning("skip %s: invalid SKILL.md frontmatter", rel_path)
            continue
        raw_name = meta.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            _log.warning("skip %s: missing name in frontmatter", rel_path)
            continue
        raw_desc = meta.get("description")
        description = (
            _first_sentence(str(raw_desc))
            if isinstance(raw_desc, str)
            else ""
        )

        issue: IssueRef | None = None
        add_info = first_adds.get(folder)
        if add_info is not None:
            commit_hash, subject, body = add_info
            issue = _parse_issue_from_message(
                subject, body, issue_repo=issue_repo
            )
            if issue is None and commit_hash not in first_parents:
                merge_hash = _introducing_merge(repo, rev, commit_hash)
                if merge_hash is not None:
                    merge_subject = _git(
                        repo, "show", "-s", "--format=%s", merge_hash
                    ).strip()
                    issue = _parse_issue_from_merge(
                        merge_subject, issue_repo=issue_repo
                    )

        updated = updated_dates.get(folder, "1970-01-01")
        entries.append(
            CatalogEntry(
                name=raw_name.strip(),
                description=_escape_table_cell(description),
                issue=issue,
                updated=updated,
                path=rel_path,
            )
        )
    return entries


def _reason_cell(entry: CatalogEntry, titles: Mapping[str, str] | None) -> str:
    if entry.issue is None:
        return "unknown"
    issue = entry.issue
    if issue.repo:
        url = f"https://github.com/{issue.repo}/issues/{issue.number}"
        key = f"{issue.repo}#{issue.number}"
        if titles and key in titles:
            label = f"#{issue.number} {titles[key]}"
        else:
            label = f"#{issue.number}"
        label = label.replace("|", "\\|").replace("[", "\\[").replace("]", "\\]")
        return f"[{label}]({url})"
    return f"#{issue.number}"


def render_markdown(
    entries: Sequence[CatalogEntry],
    titles: Mapping[str, str] | None = None,
) -> str:
    lines = [
        "| Skill | Description | Reason | Updated |",
        "|---|---|---|---|",
    ]
    for entry in sorted(entries, key=lambda e: e.path.rsplit("/", 1)[-1]):
        reason = _reason_cell(entry, titles)
        lines.append(
            f"| {entry.name} | {entry.description} | {reason} | {entry.updated} |"
        )
    return "\n".join(lines) + "\n"

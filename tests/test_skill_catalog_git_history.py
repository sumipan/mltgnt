"""Tests for mltgnt.skill.catalog against real git repositories under tmp_path."""

from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path

import pytest

from mltgnt.exceptions import DependencyError, MltgntError
from mltgnt.skill.catalog import (
    CatalogEntry,
    IssueRef,
    build_catalog,
    render_markdown,
)

DEFAULT_DATE = "2024-01-01T12:00:00+0000"


class GitRepo:
    """A throwaway repository driven through the git CLI."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self.git("init", "-q")
        self.git("checkout", "-q", "-b", "main")
        self.git("config", "user.name", "Tester")
        self.git("config", "user.email", "tester@example.com")
        self.git("config", "commit.gpgsign", "false")

    def git(self, *args: str, date: str = DEFAULT_DATE) -> str:
        env = dict(os.environ)
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
        result = subprocess.run(
            ["git", *args],
            cwd=self.path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()

    def write(self, rel: str, content: str) -> None:
        target = self.path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def skill(
        self,
        folder: str,
        *,
        name: str | None = None,
        description: str = "Does one thing.",
        extra: str = "",
    ) -> None:
        name = folder if name is None else name
        self.write(
            f"skills/{folder}/SKILL.md",
            f"---\nname: {name}\ndescription: {description}\n---\n{extra}\n",
        )

    def commit(
        self, subject: str, body: str | None = None, date: str = DEFAULT_DATE
    ) -> str:
        self.git("add", "-A")
        args = ["commit", "-q", "-m", subject]
        if body is not None:
            args += ["-m", body]
        self.git(*args, date=date)
        return self.git("rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> GitRepo:
    return GitRepo(tmp_path / "repo")


def _by_path(entries: list[CatalogEntry]) -> dict[str, CatalogEntry]:
    return {e.path.rsplit("/", 1)[-1]: e for e in entries}


# 1. Folder selection ---------------------------------------------------------


def test_rev_limits_listed_folders(repo: GitRepo) -> None:
    repo.skill("alpha")
    rev_a = repo.commit("add alpha")
    repo.skill("beta")
    repo.commit("add beta")

    at_a = build_catalog(repo.path, "skills", rev=rev_a)
    at_head = build_catalog(repo.path, "skills")

    assert [e.path for e in at_a] == ["skills/alpha"]
    assert [e.path for e in at_head] == ["skills/alpha", "skills/beta"]


def test_folders_without_skill_md_or_underscore_are_ignored(repo: GitRepo) -> None:
    repo.skill("real")
    repo.write("skills/notes_only/notes.md", "just notes\n")
    repo.skill("_shared")
    repo.commit("add folders")

    entries = build_catalog(repo.path, "skills")

    assert [e.path for e in entries] == ["skills/real"]


# 2. Dates and first-add issue ------------------------------------------------


def test_updated_is_last_touch_per_folder_and_issue_from_first_add(
    repo: GitRepo,
) -> None:
    repo.skill("edited")
    repo.commit("add edited", "Refs #10", date="2024-01-02T12:00:00+0000")
    repo.skill("untouched")
    repo.commit("add untouched", "Refs #11", date="2024-02-02T12:00:00+0000")
    repo.skill("edited", extra="more text")
    repo.commit("edit edited", "Refs #20", date="2024-03-04T12:00:00+0000")

    entries = _by_path(build_catalog(repo.path, "skills", issue_repo="me/proj"))

    assert entries["edited"].updated == "2024-03-04"
    assert entries["edited"].issue == IssueRef(repo="me/proj", number=10)
    assert entries["untouched"].updated == "2024-02-02"
    assert entries["untouched"].issue == IssueRef(repo="me/proj", number=11)


# 3. Issue references ---------------------------------------------------------


@pytest.fixture
def issue_repo_built(repo: GitRepo) -> GitRepo:
    repo.skill("closes")
    repo.commit("Add skill", "Closes #11")
    repo.skill("paren")
    repo.commit("Add skill (#12)")
    repo.skill("subject")
    repo.commit("Add skill for issue #13")
    repo.skill("foreign")
    repo.commit("Add skill", "Refs other/repo#14")
    repo.skill("plain")
    repo.commit("Add skill", "Refs #15")

    # Merge-introduced commit with no reference of its own.
    repo.git("checkout", "-q", "-b", "side")
    repo.skill("merged")
    repo.commit("Add merged skill")
    repo.git("checkout", "-q", "main")
    repo.write("unrelated.txt", "x\n")
    repo.commit("unrelated change")
    repo.git(
        "merge",
        "--no-ff",
        "-q",
        "-m",
        "Merge pull request #5 from someone/issue-42-add-skill",
        "side",
    )

    repo.skill("direct")
    repo.commit("Add skill directly")
    return repo


def test_issue_reference_forms(issue_repo_built: GitRepo) -> None:
    entries = _by_path(
        build_catalog(issue_repo_built.path, "skills", issue_repo="me/proj")
    )

    assert entries["closes"].issue == IssueRef("me/proj", 11)
    assert entries["paren"].issue == IssueRef("me/proj", 12)
    assert entries["subject"].issue == IssueRef("me/proj", 13)
    assert entries["foreign"].issue == IssueRef("other/repo", 14)
    assert entries["plain"].issue == IssueRef("me/proj", 15)


def test_plain_number_without_issue_repo_has_no_repo(issue_repo_built: GitRepo) -> None:
    entries = _by_path(build_catalog(issue_repo_built.path, "skills"))

    assert entries["plain"].issue == IssueRef(None, 15)
    assert entries["foreign"].issue == IssueRef("other/repo", 14)


def test_merge_branch_name_supplies_issue(issue_repo_built: GitRepo) -> None:
    entries = _by_path(
        build_catalog(issue_repo_built.path, "skills", issue_repo="me/proj")
    )

    assert entries["merged"].issue == IssueRef("me/proj", 42)


def test_direct_commit_without_reference_has_no_issue(
    issue_repo_built: GitRepo,
) -> None:
    entries = _by_path(build_catalog(issue_repo_built.path, "skills"))

    assert entries["direct"].issue is None


# 4. Frontmatter --------------------------------------------------------------


def test_name_is_stripped_and_description_is_first_sentence(repo: GitRepo) -> None:
    repo.write(
        "skills/padded/SKILL.md",
        '---\nname: "  Padded Name  "\n'
        'description: "Does one thing. Then more."\n---\nbody\n',
    )
    repo.commit("add padded")

    (entry,) = build_catalog(repo.path, "skills")

    assert entry.name == "Padded Name"
    assert entry.description == "Does one thing."
    assert entry.path == "skills/padded"


@pytest.mark.parametrize(
    ("folder", "content"),
    [
        ("broken", "---\nname: [unclosed\ndescription: x\n---\nbody\n"),
        ("noname", "---\ndescription: no name here\n---\nbody\n"),
        ("nofm", "# Just a heading\n\nNo frontmatter.\n"),
    ],
)
def test_invalid_frontmatter_is_skipped_with_warning(
    repo: GitRepo,
    caplog: pytest.LogCaptureFixture,
    folder: str,
    content: str,
) -> None:
    repo.skill("good")
    repo.write(f"skills/{folder}/SKILL.md", content)
    repo.commit("add skills")

    with caplog.at_level(logging.WARNING, logger="mltgnt.skill.catalog"):
        entries = build_catalog(repo.path, "skills")

    assert [e.path for e in entries] == ["skills/good"]
    messages = [r.getMessage() for r in caplog.records]
    assert any(f"skills/{folder}" in m for m in messages)


# 5. render_markdown ----------------------------------------------------------


def _cells(row: str) -> list[str]:
    parts = re.split(r"(?<!\\)\|", row)
    assert parts[0] == "" and parts[-1] == ""
    return [p.strip() for p in parts[1:-1]]


def test_render_header_separator_and_sorted_rows() -> None:
    entries = [
        CatalogEntry("Zed", "Last.", None, "2024-01-01", "skills/zed"),
        CatalogEntry("Ann", "First.", None, "2024-02-02", "skills/ann"),
    ]

    lines = render_markdown(entries).splitlines()

    assert lines[0] == "| Skill | Description | Reason | Updated |"
    assert lines[1] == "|---|---|---|---|"
    assert len(lines) == 4
    assert _cells(lines[2])[0] == "Ann"
    assert _cells(lines[3])[0] == "Zed"


def test_render_reason_with_title_link_and_unknown() -> None:
    entries = [
        CatalogEntry("A", "d.", IssueRef("me/proj", 10), "2024-01-01", "skills/a"),
        CatalogEntry("B", "d.", None, "2024-01-01", "skills/b"),
        CatalogEntry("C", "d.", IssueRef(None, 7), "2024-01-01", "skills/c"),
    ]

    lines = render_markdown(entries, titles={"me/proj#10": "Add the thing"}).splitlines()

    reason_a = _cells(lines[2])[2]
    assert "#10 Add the thing" in reason_a
    assert "https://github.com/me/proj/issues/10" in reason_a
    assert _cells(lines[3])[2] == "unknown"
    assert _cells(lines[4])[2] == "#7"


def test_render_without_title_shows_bare_number() -> None:
    entry = CatalogEntry("A", "d.", IssueRef("me/proj", 10), "2024-01-01", "skills/a")

    row = render_markdown([entry]).splitlines()[2]

    assert "[#10](https://github.com/me/proj/issues/10)" in row


def test_pipes_in_description_and_title_are_escaped(repo: GitRepo) -> None:
    repo.write(
        "skills/piped/SKILL.md",
        '---\nname: piped\ndescription: "Use a|b here. Second."\n---\nbody\n',
    )
    repo.commit("add piped", "Refs #10")

    entries = build_catalog(repo.path, "skills", issue_repo="me/proj")
    md = render_markdown(entries, titles={"me/proj#10": "Fix a|b"})

    row = md.splitlines()[2]
    assert "a\\|b here." in row
    assert "Fix a\\|b" in row
    assert len(_cells(row)) == 4


# 6. Directory errors ---------------------------------------------------------


def test_missing_skills_dir_raises(repo: GitRepo) -> None:
    repo.skill("alpha")
    repo.commit("add alpha")

    with pytest.raises(DependencyError) as info:
        build_catalog(repo.path, "missing")
    exc = info.value
    assert isinstance(exc, MltgntError)
    assert exc.code == "DEPENDENCY_FAILED"
    assert exc.hint == "pass a skills directory that exists at --rev, relative to --repo"
    assert str(exc).startswith("path not found at")


def test_skills_dir_without_valid_folders_returns_empty(repo: GitRepo) -> None:
    repo.write("skills/no_md/notes.md", "notes\n")
    repo.skill("_private")
    repo.commit("add folders")

    assert build_catalog(repo.path, "skills") == []


def test_unknown_revision_raises(repo: GitRepo) -> None:
    repo.skill("alpha")
    repo.commit("add alpha")

    with pytest.raises(DependencyError) as info:
        build_catalog(repo.path, "skills", rev="no-such-rev")
    exc = info.value
    assert isinstance(exc, MltgntError)
    assert exc.code == "DEPENDENCY_FAILED"
    assert exc.hint == "pass an existing revision with --rev (for example HEAD or a branch name)"


def test_non_git_directory_raises(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()

    with pytest.raises(DependencyError) as info:
        build_catalog(plain, "skills")
    exc = info.value
    assert isinstance(exc, MltgntError)
    assert exc.code == "DEPENDENCY_FAILED"
    assert exc.hint == "pass a git work tree with --repo"

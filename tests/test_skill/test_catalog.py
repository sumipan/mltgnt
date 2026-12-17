"""Skill catalog from git history (Issue #10120)."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

import pytest

from mltgnt.skill.catalog import CatalogEntry, IssueRef, build_catalog, render_markdown


def _git_env(
    *,
    author_date: str = "2020-01-01T12:00:00",
    committer_date: str | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_AUTHOR_NAME"] = "test"
    env["GIT_AUTHOR_EMAIL"] = "test@example.com"
    env["GIT_COMMITTER_NAME"] = env["GIT_AUTHOR_NAME"]
    env["GIT_COMMITTER_EMAIL"] = env["GIT_AUTHOR_EMAIL"]
    env["GIT_AUTHOR_DATE"] = author_date
    env["GIT_COMMITTER_DATE"] = committer_date or author_date
    return env


def _run_git(repo: Path, env: dict[str, str], *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )


def _init_repo(tmp_path: Path, env: dict[str, str]) -> Path:
    repo = tmp_path
    _run_git(repo, env, "init")
    _run_git(repo, env, "checkout", "-b", "main")
    return repo


def _write_skill(
    repo: Path,
    rel: str,
    *,
    skill_name: str,
    description: str = "desc",
) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\nname: {skill_name}\ndescription: {description}\n---\n\n",
        encoding="utf-8",
    )


def _commit_all(repo: Path, env: dict[str, str], message: str) -> None:
    _run_git(repo, env, "add", "-A")
    _run_git(repo, env, "commit", "-m", message)


def _entry_issue(
    entries: list[CatalogEntry], folder: str
) -> IssueRef | None:
    for entry in entries:
        if entry.path.endswith(f"/{folder}"):
            return entry.issue
    raise AssertionError(f"no entry for folder {folder}")


def test_refs_colon_in_body_uses_issue_repo(tmp_path: Path) -> None:
    """Issue #10120 AC1."""
    env = _git_env()
    repo = _init_repo(tmp_path, env)
    _write_skill(repo, "skills/a/SKILL.md", skill_name="skill-a")
    _commit_all(repo, env, "add skill\n\nRefs: #12\n")
    entries = build_catalog(repo, "skills", issue_repo="o/r")
    assert _entry_issue(entries, "a") == IssueRef(repo="o/r", number=12)


def test_refs_with_owner_repo(tmp_path: Path) -> None:
    """Issue #10120 AC2."""
    env = _git_env()
    repo = _init_repo(tmp_path, env)
    _write_skill(repo, "skills/x/SKILL.md", skill_name="skill-x")
    _commit_all(repo, env, "track skill\n\nRefs sumipan/other#5\n")
    entries = build_catalog(repo, "skills", issue_repo="o/r")
    assert _entry_issue(entries, "x") == IssueRef(
        repo="sumipan/other", number=5
    )


def test_paren_number_in_subject(tmp_path: Path) -> None:
    """Issue #10120 AC3."""
    env = _git_env()
    repo = _init_repo(tmp_path, env)
    _write_skill(repo, "skills/b/SKILL.md", skill_name="skill-b")
    _commit_all(repo, env, "feat: add b (#34)")
    entries = build_catalog(repo, "skills")
    issue = _entry_issue(entries, "b")
    assert issue is not None
    assert issue.number == 34


def test_merge_branch_issue_number_not_pr_number(tmp_path: Path) -> None:
    """Issue #10120 AC4."""
    env = _git_env()
    repo = _init_repo(tmp_path, env)
    (repo / "README.md").write_text("root\n", encoding="utf-8")
    _commit_all(repo, env, "initial commit")
    _run_git(repo, env, "checkout", "-b", "feat/issue-56-abc")
    _write_skill(repo, "skills/m/SKILL.md", skill_name="skill-m")
    _commit_all(repo, env, "add skill without refs")
    _run_git(repo, env, "checkout", "main")
    _run_git(
        repo,
        env,
        "merge",
        "--no-ff",
        "-m",
        "Merge pull request #99 from me/feat/issue-56-abc",
        "feat/issue-56-abc",
    )
    entries = build_catalog(repo, "skills", issue_repo="o/r")
    issue = _entry_issue(entries, "m")
    assert issue is not None
    assert issue.number == 56
    assert issue.repo == "o/r"


def test_no_reference_is_unknown(tmp_path: Path) -> None:
    """Issue #10120 AC5."""
    env = _git_env()
    repo = _init_repo(tmp_path, env)
    _write_skill(repo, "skills/n/SKILL.md", skill_name="skill-n")
    _commit_all(repo, env, "plain commit on main")
    entries = build_catalog(repo, "skills")
    assert _entry_issue(entries, "n") is None
    md = render_markdown(entries)
    assert "| skill-n | desc | unknown |" in md


def test_updated_is_last_commit_in_skill_dir(tmp_path: Path) -> None:
    """Issue #10120 AC6."""
    env_first = _git_env(
        author_date="2020-06-01T12:00:00",
        committer_date="2020-06-01T12:00:00",
    )
    repo = _init_repo(tmp_path, env_first)
    _write_skill(repo, "skills/u/SKILL.md", skill_name="skill-u")
    _commit_all(repo, env_first, "add u (#1)")
    env_second = _git_env(
        author_date="2021-03-10T12:00:00",
        committer_date="2021-03-10T12:00:00",
    )
    (repo / "skills/u/note.txt").write_text("n\n", encoding="utf-8")
    _commit_all(repo, env_second, "extend u")
    env_readme = _git_env(
        author_date="2022-12-25T12:00:00",
        committer_date="2022-12-25T12:00:00",
    )
    (repo / "skills/README.md").write_text("# skills\n", encoding="utf-8")
    _commit_all(repo, env_readme, "skills readme")
    entries = build_catalog(repo, "skills")
    updated = next(e.updated for e in entries if e.path.endswith("/u"))
    assert updated == "2021-03-10"


def test_uncommitted_and_underscore_dirs_excluded(tmp_path: Path) -> None:
    """Issue #10120 AC7."""
    env = _git_env()
    repo = _init_repo(tmp_path, env)
    _write_skill(repo, "skills/vis/SKILL.md", skill_name="skill-vis")
    _commit_all(repo, env, "add visible")
    _write_skill(repo, "skills/_hidden/SKILL.md", skill_name="hidden")
    _commit_all(repo, env, "add hidden underscore dir")
    _write_skill(repo, "skills/wip/SKILL.md", skill_name="wip")
    entries = build_catalog(repo, "skills")
    paths = {e.path for e in entries}
    assert any(p.endswith("/vis") for p in paths)
    assert not any("/_hidden" in p for p in paths)
    assert not any(p.endswith("/wip") for p in paths)


def test_reason_link_with_and_without_title() -> None:
    """Issue #10120 AC8."""
    entries = [
        CatalogEntry(
            name="s",
            description="d",
            issue=IssueRef(repo="o/r", number=12),
            updated="2020-01-01",
            path="skills/s",
        )
    ]
    with_title = render_markdown(
        entries, titles={"o/r#12": "Title | x [y]"}
    )
    assert (
        "[#12 Title \\| x \\[y\\]](https://github.com/o/r/issues/12)"
        in with_title
    )
    without = render_markdown(entries)
    assert "[#12](https://github.com/o/r/issues/12)" in without


def test_sorted_and_deterministic(tmp_path: Path) -> None:
    """Issue #10120 AC9."""
    env = _git_env()
    repo = _init_repo(tmp_path, env)
    _write_skill(repo, "skills/b/SKILL.md", skill_name="skill-b")
    _commit_all(repo, env, "add b (#1)")
    _write_skill(repo, "skills/a/SKILL.md", skill_name="skill-a")
    _commit_all(repo, env, "add a (#2)")
    first = render_markdown(build_catalog(repo, "skills"))
    second = render_markdown(build_catalog(repo, "skills"))
    assert first == second
    rows = [line for line in first.splitlines() if line.startswith("| skill-")]
    assert [r.split("|")[1].strip() for r in rows] == ["skill-a", "skill-b"]


def test_description_first_sentence_escaped(tmp_path: Path) -> None:
    """Issue #10120 AC10."""
    env = _git_env()
    repo = _init_repo(tmp_path, env)
    path = repo / "skills/d/SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        "name: skill-d\n"
        "description: |\n"
        "  Pipe | here\u3002Second line\n"
        "---\n\n",
        encoding="utf-8",
    )
    _commit_all(repo, env, "add d")
    entries = build_catalog(repo, "skills")
    entry = next(e for e in entries if e.path.endswith("/d"))
    assert entry.description == "Pipe \\| here\u3002"
    md = render_markdown(entries)
    assert "Pipe \\| here\u3002" in md
    assert "\\|" in md.splitlines()[2]


def test_description_period_before_fullstop_wins(tmp_path: Path) -> None:
    """The earliest sentence separator ends the first sentence."""
    env = _git_env()
    repo = _init_repo(tmp_path, env)
    _write_skill(
        repo,
        "skills/p/SKILL.md",
        skill_name="skill-p",
        description="First. Second。Third",
    )
    _commit_all(repo, env, "add p")
    entries = build_catalog(repo, "skills")
    assert entries[0].description == "First."


def test_invalid_frontmatter_warning_says_how_to_fix(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #10218 AC7."""
    env = _git_env()
    repo = _init_repo(tmp_path, env)
    path = repo / "skills/bad/SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        "name: bad-skill\n"
        "description: [unclosed\n"
        "---\n\n",
        encoding="utf-8",
    )
    _commit_all(repo, env, "add broken skill frontmatter")
    with caplog.at_level(logging.WARNING, logger="mltgnt.skill.catalog"):
        entries = build_catalog(repo, "skills")
    assert not any(e.name == "bad-skill" for e in entries)
    warnings = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING
        and "invalid SKILL.md frontmatter" in r.message
        and "fix the YAML block" in r.message
    ]
    assert len(warnings) == 1


def test_message_mentioning_paths_and_markers_is_parsed(tmp_path: Path) -> None:
    """Commit bodies that look like paths or delimiters do not confuse parsing."""
    env = _git_env()
    repo = _init_repo(tmp_path, env)
    _write_skill(repo, "skills/q/SKILL.md", skill_name="skill-q")
    _commit_all(repo, env, "add q\n\n>>> note\nskills/r/SKILL.md comes later\n")
    _write_skill(repo, "skills/r/SKILL.md", skill_name="skill-r")
    _commit_all(repo, env, "add r\n\nRefs: #7\n")
    entries = build_catalog(repo, "skills", issue_repo="o/r")
    assert _entry_issue(entries, "q") is None
    assert _entry_issue(entries, "r") == IssueRef(repo="o/r", number=7)

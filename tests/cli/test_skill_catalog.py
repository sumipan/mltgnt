"""mltgnt skill catalog CLI (Issue #10120)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from mltgnt.cli.main import main
from mltgnt.skill.catalog import build_catalog, render_markdown


def _git_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_AUTHOR_NAME"] = "test"
    env["GIT_AUTHOR_EMAIL"] = "test@example.com"
    env["GIT_COMMITTER_NAME"] = env["GIT_AUTHOR_NAME"]
    env["GIT_COMMITTER_EMAIL"] = env["GIT_AUTHOR_EMAIL"]
    env["GIT_AUTHOR_DATE"] = "2020-01-01T12:00:00"
    env["GIT_COMMITTER_DATE"] = env["GIT_AUTHOR_DATE"]
    return env


def _run_git(repo: Path, env: dict[str, str], *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )


def _init_skill_repo(tmp_path: Path) -> Path:
    env = _git_env()
    _run_git(tmp_path, env, "init")
    _run_git(tmp_path, env, "checkout", "-b", "main")
    skill_dir = tmp_path / "skills" / "c"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: skill-c\ndescription: hello\n---\n\n",
        encoding="utf-8",
    )
    _run_git(tmp_path, env, "add", "-A")
    _run_git(tmp_path, env, "commit", "-m", "add c\n\nRefs: #12\n")
    return tmp_path


def test_out_writes_file_and_stdout_empty(tmp_path: Path, capsys) -> None:
    """Issue #10120 AC11."""
    repo = _init_skill_repo(tmp_path)
    out_file = tmp_path / "catalog.md"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "catalog",
                "skills",
                "--repo",
                str(repo),
                "--issue-repo",
                "o/r",
                "--out",
                str(out_file),
            ]
        )
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    expected = render_markdown(
        build_catalog(repo, "skills", issue_repo="o/r")
    )
    assert out_file.read_text(encoding="utf-8") == expected


def test_titles_file_applied(tmp_path: Path, capsys) -> None:
    """Issue #10120 AC12."""
    repo = _init_skill_repo(tmp_path)
    titles_path = tmp_path / "titles.json"
    titles_path.write_text(
        json.dumps({"o/r#12": "Title"}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "catalog",
                "skills",
                "--repo",
                str(repo),
                "--issue-repo",
                "o/r",
                "--titles",
                str(titles_path),
            ]
        )
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "[#12 Title](https://github.com/o/r/issues/12)" in out


def test_not_a_git_repo_exits_1(tmp_path: Path, capsys) -> None:
    """Issue #10120 AC13."""
    not_repo = tmp_path / "plain"
    not_repo.mkdir()
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "skill",
                "catalog",
                "skills",
                "--repo",
                str(not_repo),
            ]
        )
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert err.strip()

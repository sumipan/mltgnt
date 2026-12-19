"""Tests for .issuesmith/affected_tests.py."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "affected_tests", ROOT / ".issuesmith" / "affected_tests.py"
)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _mod
_spec.loader.exec_module(_mod)

changed_files = _mod.changed_files
select_tests = _mod.select_tests
main = _mod.main


def _touch(repo: Path, rel: str, text: str = "# test\n") -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git("init", "-b", "main", cwd=repo)
    _touch(repo, "README.md", "init\n")
    _git("add", "README.md", cwd=repo)
    _git("commit", "-m", "init", cwd=repo)
    _git("remote", "add", "origin", str(repo), cwd=repo)
    _git("update-ref", "refs/remotes/origin/main", "HEAD", cwd=repo)
    return repo


def test_mirror_tests_selected_for_changed_module(tmp_path: Path) -> None:
    """Refs #8312 AC1: src module maps to test_<mod> under tests/."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _touch(repo, "src/pkg/foo.py")
    _touch(repo, "tests/test_foo.py")
    _touch(repo, "tests/sub/test_foo_extra.py")
    _touch(repo, "tests/test_bar.py")
    assert select_tests(repo, ["src/pkg/foo.py"]) == [
        "tests/sub/test_foo_extra.py",
        "tests/test_foo.py",
    ]

    _touch(repo, "src/mltgnt/agent/runner.py")
    _touch(repo, "src/mltgnt/memory/__init__.py")
    _touch(repo, "tests/test_runner.py")
    _touch(repo, "tests/test_runner_extra.py")
    _touch(repo, "tests/test_memory.py")
    _touch(repo, "tests/agent/test_runner.py")
    _touch(repo, "tests/test_other.py")

    from_runner = select_tests(repo, ["src/mltgnt/agent/runner.py"])
    assert from_runner == [
        "tests/agent/test_runner.py",
        "tests/test_runner.py",
        "tests/test_runner_extra.py",
    ]

    from_init = select_tests(repo, ["src/mltgnt/memory/__init__.py"])
    assert from_init == ["tests/test_memory.py"]


def test_changed_test_file_selected(tmp_path: Path) -> None:
    """Refs #8312 AC2: changed test_*.py on branch is selected."""
    repo = _init_repo(tmp_path)
    _touch(repo, "tests/sub/test_baz.py", "v1\n")
    _git("add", "tests/sub/test_baz.py", cwd=repo)
    _git("commit", "-m", "base test", cwd=repo)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    _touch(repo, "tests/sub/test_baz.py", "v2\n")
    _git("add", "tests/sub/test_baz.py", cwd=repo)
    _git("commit", "-m", "change test", cwd=repo)

    paths = changed_files(repo, base)
    assert "tests/sub/test_baz.py" in select_tests(repo, paths)


def test_no_affected_tests_writes_empty_junit(tmp_path: Path) -> None:
    """Refs #8312 AC3: zero selected tests skips pytest and writes empty JUnit."""
    repo = _init_repo(tmp_path)
    _touch(repo, "tests/test_existing.py")
    _git("add", "tests/test_existing.py", cwd=repo)
    _git("commit", "-m", "add test", cwd=repo)
    _git("update-ref", "refs/remotes/origin/main", "HEAD", cwd=repo)
    _touch(repo, "README.md", "changed\n")
    _git("add", "README.md", cwd=repo)
    _git("commit", "-m", "readme only", cwd=repo)

    junit = tmp_path / "out" / "junit.xml"
    argv = ["-q", f"--junitxml={junit}"]

    real_run = subprocess.run

    def _fake_run(cmd, *args, **kwargs):
        if cmd and cmd[0] == "git":
            return real_run(cmd, *args, **kwargs)
        raise AssertionError(f"pytest must not run: {cmd}")

    with mock.patch.object(_mod.subprocess, "run", side_effect=_fake_run) as run_mock:
        code = main(argv, repo_root=repo)

    assert code == 0
    assert all(c.args[0][0] == "git" for c in run_mock.call_args_list)
    assert junit.is_file()
    assert 'tests="0"' in junit.read_text(encoding="utf-8")


def test_conventions_tests_always_selected(tmp_path: Path) -> None:
    """Refs #10491: conventions tests always run with module-mapped tests."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _touch(repo, "src/pkg/foo.py")
    _touch(repo, "tests/conventions/test_rule.py")
    _touch(repo, "tests/test_foo.py")
    _touch(repo, "tests/test_bar.py")
    assert select_tests(repo, ["src/pkg/foo.py"]) == [
        "tests/conventions/test_rule.py",
        "tests/test_foo.py",
    ]


def test_conventions_tests_selected_for_docs_only_change(tmp_path: Path) -> None:
    """Refs #10491: conventions tests run when only docs change."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _touch(repo, "tests/conventions/test_rule.py")
    _touch(repo, "tests/test_foo.py")
    assert select_tests(repo, ["README.md"]) == ["tests/conventions/test_rule.py"]


def test_no_conventions_dir_keeps_selection(tmp_path: Path) -> None:
    """Refs #10491: without conventions/, selection is unchanged."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _touch(repo, "src/pkg/foo.py")
    _touch(repo, "tests/test_foo.py")
    assert select_tests(repo, ["src/pkg/foo.py"]) == ["tests/test_foo.py"]


def test_checks_yaml_invokes_affected_tests() -> None:
    """Refs #8312 AC4: checks.yaml test command runs .issuesmith/affected_tests.py."""
    checks_path = ROOT / ".issuesmith" / "checks.yaml"
    data = yaml.safe_load(checks_path.read_text(encoding="utf-8"))
    command = data["test"]["command"]
    assert isinstance(command, list)
    script = next(
        (arg for arg in command if str(arg).endswith(".issuesmith/affected_tests.py")),
        None,
    )
    assert script is not None
    assert (ROOT / ".issuesmith" / "affected_tests.py").is_file()

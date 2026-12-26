"""The affected-tests stage must fail where CI would fail (real git, real pytest)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".issuesmith" / "affected_tests.py"

ALPHA = "def helper():\n    return 1\n\n\ndef test_alpha():\n    assert helper() == 1\n"
BETA_BAD = "from tests.test_alpha import helper\n\n\ndef test_beta():\n    assert helper() == 1\n"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _commit_to_origin_main(repo: Path, message: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n', encoding="utf-8"
    )
    (root / "tests" / "test_alpha.py").write_text(ALPHA, encoding="utf-8")
    _git(root.parent, "init", "-q", str(root))
    _commit_to_origin_main(root, "init")
    return root


def _run(repo: Path) -> tuple[subprocess.CompletedProcess[bytes], Path]:
    junit = repo.parent / "junit.xml"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "-q", f"--junitxml={junit}"],
        cwd=repo,
        capture_output=True,
        timeout=120,
    )
    return proc, junit


def test_import_from_tests_package_fails(repo: Path) -> None:
    (repo / "tests" / "test_beta.py").write_text(BETA_BAD, encoding="utf-8")
    proc, _ = _run(repo)
    assert proc.returncode != 0


def test_unselected_collection_error_blocks_selected_run(repo: Path) -> None:
    (repo / "tests" / "test_beta.py").write_text(BETA_BAD, encoding="utf-8")
    _commit_to_origin_main(repo, "bad import")
    marker = repo / "marker.txt"
    (repo / "tests" / "test_alpha.py").write_text(
        ALPHA
        + "\n\ndef test_marker():\n"
        + f"    open({str(marker)!r}, 'w').write('ran')\n",
        encoding="utf-8",
    )
    proc, junit = _run(repo)
    assert proc.returncode != 0
    assert not marker.exists()
    assert junit.exists()
    assert "test_beta" in junit.read_text(encoding="utf-8")


def test_clean_repository_passes_with_selection(repo: Path) -> None:
    (repo / "tests" / "test_alpha.py").write_text(
        ALPHA + "\n\ndef test_extra():\n    assert True\n", encoding="utf-8"
    )
    proc, junit = _run(repo)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert junit.exists()


def test_clean_repository_passes_without_selection(repo: Path) -> None:
    proc, junit = _run(repo)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert junit.exists()

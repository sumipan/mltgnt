"""Convention: ``src/mltgnt`` and ``tests`` must not embed downstream host vocabulary."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = REPO_ROOT / "src" / "mltgnt"
_THIS_FILE = Path(__file__).resolve()

_VOCAB = re.compile(
    r"nexus|diary|secretary|notes_root|/users/|wsl-host|corklab",
    re.IGNORECASE,
)

_KNOWN_VIOLATIONS: dict[str, tuple[str, ...]] = {
    "src/mltgnt/scheduler/models.py": (
        'if notify not in ("silent", "slack_secretary", "slack_custom"):',
    ),
    "src/mltgnt/scheduler/runner.py": (
        'return job.notify in ("slack_secretary", "slack_custom")',
    ),
    "tests/conventions/test_bridges_only_import_ghdag.py": (
        'HOST_TOKENS = ("/Users/", "Github/nexus", \'"jobs/\', "ghdag_watcher")',
        'assert find_host_leaks(SRC_ROOT / "agent", ("secretary",)) == []',
    ),
    "tests/scheduler/test_media_client_notify.py": (
        '"notify": "slack_secretary",',
        '"notify": "slack_secretary",',
    ),
    "tests/scheduler/test_scheduler_models.py": (
        '"notify": "slack_secretary",',
    ),
    "tests/scheduler/test_spawn_job_post.py": (
        'job = _skill_job(notify="slack_secretary", persona="persona-a")',
        'job = _skill_job(notify="slack_secretary", persona="persona-a")',
        'job = _skill_job(notify="slack_secretary", persona="persona-a")',
    ),
    "tests/test_scheduler.py": (
        '"notify": "slack_secretary",',
        '"notify": "slack_secretary",',
        '"notify": "slack_secretary",',
    ),
}


def downstream_vocabulary(source: str) -> list[str]:
    """Return stripped source lines that match forbidden downstream vocabulary."""
    return [line.strip() for line in source.splitlines() if _VOCAB.search(line)]


def _source_files() -> list[Path]:
    paths: list[Path] = sorted(p for p in _SRC_ROOT.rglob("*.py") if p.is_file())
    tests_root = REPO_ROOT / "tests"
    for path in sorted(tests_root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        if path.resolve() == _THIS_FILE:
            continue
        paths.append(path)
    return paths


@pytest.mark.parametrize(
    "path",
    _source_files(),
    ids=lambda p: str(p.relative_to(REPO_ROOT)),
)
def test_no_downstream_vocabulary(path: Path) -> None:
    """Each source file matches the known-violation ledger only."""
    rel = str(path.relative_to(REPO_ROOT))
    text = path.read_text(encoding="utf-8")
    assert downstream_vocabulary(text) == list(_KNOWN_VIOLATIONS.get(rel, ()))


def test_downstream_vocabulary_detects_host_vocabulary() -> None:
    sample = "# connects to nexus pipeline\nx = 1\n# see sumipan/nexus#3572"
    assert downstream_vocabulary(sample) == [
        "# connects to nexus pipeline",
        "# see sumipan/nexus#3572",
    ]


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ("NOTES_ROOT=/x", ["NOTES_ROOT=/x"]),
        ('p = "/Users/a/b"', ['p = "/Users/a/b"']),
        ("# see wsl-host web.py", ["# see wsl-host web.py"]),
        ("CORKLAB = 1", ["CORKLAB = 1"]),
    ],
)
def test_downstream_vocabulary_detects_added_tokens(sample: str, expected: list[str]) -> None:
    assert downstream_vocabulary(sample) == expected

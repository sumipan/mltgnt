"""Convention: ``src/mltgnt`` must not embed downstream host vocabulary.

Refs sumipan/nexus#8545 (AC-1, AC-2).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = REPO_ROOT / "src" / "mltgnt"

_VOCAB = re.compile(r"nexus|diary|secretary", re.IGNORECASE)

_KNOWN_VIOLATIONS: dict[str, tuple[str, ...]] = {
    "src/mltgnt/scheduler/runner.py": (
        'return job.notify in ("slack_secretary", "slack_custom")',
    ),
    "src/mltgnt/scheduler/models.py": (
        'if notify not in ("silent", "slack_secretary", "slack_custom"):',
    ),
}


def downstream_vocabulary(source: str) -> list[str]:
    """Return stripped source lines that match forbidden downstream vocabulary."""
    return [line.strip() for line in source.splitlines() if _VOCAB.search(line)]


def _mltgnt_py_files() -> list[Path]:
    return sorted(p for p in _SRC_ROOT.rglob("*.py") if p.is_file())


@pytest.mark.parametrize(
    "path",
    _mltgnt_py_files(),
    ids=lambda p: str(p.relative_to(REPO_ROOT)),
)
def test_no_downstream_vocabulary(path: Path) -> None:
    """Each ``src/mltgnt`` module matches the known-violation ledger only."""
    rel = str(path.relative_to(REPO_ROOT))
    text = path.read_text(encoding="utf-8")
    assert downstream_vocabulary(text) == list(_KNOWN_VIOLATIONS.get(rel, ()))


def test_downstream_vocabulary_detects_host_vocabulary() -> None:
    """Refs sumipan/nexus#8545 AC-2."""
    sample = "# connects to nexus pipeline\nx = 1\n# see sumipan/nexus#3572"
    assert downstream_vocabulary(sample) == [
        "# connects to nexus pipeline",
        "# see sumipan/nexus#3572",
    ]

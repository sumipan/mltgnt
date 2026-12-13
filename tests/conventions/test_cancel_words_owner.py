"""Convention: cancel_words vocabulary is owned by config.language (Issue #9947)."""
from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = REPO_ROOT / "src" / "mltgnt"
_OWNER = "src/mltgnt/config/language.py"


def _files_reading_cancel_words() -> list[str]:
    hits: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "cancel_words":
                hits.append(rel)
                break
    return hits


def test_cancel_words_attribute_reads_only_in_language_owner() -> None:
    """Issue #9947 AC1: only config.language reads LanguagePack.cancel_words."""
    assert _files_reading_cancel_words() == [_OWNER]

"""Convention: hub POST/PATCH body field ownership lives in interfaces.hub (Issue #9945)."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_HUB_MEDIA = REPO_ROOT / "src" / "mltgnt" / "media" / "hub"
_BODY_FIELD_LITERALS = frozenset({"attachments", "display"})


def _literal_hits(path: Path, literals: frozenset[str]) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value in literals:
            hits.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{node.lineno}")
    return hits


def test_form_owner_hub_request_body() -> None:
    """Issue #9945 AC1."""
    hits: list[str] = []
    for path in sorted(_HUB_MEDIA.glob("*.py")):
        hits.extend(_literal_hits(path, _BODY_FIELD_LITERALS))
    assert hits == []

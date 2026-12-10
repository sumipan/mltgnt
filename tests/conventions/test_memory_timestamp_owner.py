"""Convention: memory times, keys and sources are owned by memory (Issue #9382, #9386)."""
from __future__ import annotations

import ast
import re
from pathlib import Path

from mltgnt.memory.turn_records import (
    LEGACY_DIRECT_SOURCE_TAG,
    LEGACY_OBSERVE_SOURCE_TAG,
    PATROL_SOURCE_TAG,
    SCHEDULED_SOURCE_TAG,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = REPO_ROOT / "src" / "mltgnt"
_MINUTE_FMT = "%Y-%m-%d %H:%M"

_OWNED_FUNCTIONS: dict[str, str] = {
    "src/mltgnt/scheduler/runner.py": "_record_to_memory",
    "src/mltgnt/scheduler/actions/patrol.py": "run_patrol_action",
    "src/mltgnt/agent/persona_turn.py": "_record_episode",
    "src/mltgnt/skill/context.py": "_read_memory",
}

_SOURCE_NAMES = (
    LEGACY_DIRECT_SOURCE_TAG,
    LEGACY_OBSERVE_SOURCE_TAG,
    SCHEDULED_SOURCE_TAG,
    PATROL_SOURCE_TAG,
    "tasksmith",
)
_BARE_SOURCE_RE = re.compile(r"^[a-z0-9-]+$")


def _function_body(path: Path, name: str) -> ast.FunctionDef | None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _calls_time_formatter(func: ast.FunctionDef) -> list[str]:
    violations: list[str] = []
    for node in ast.walk(func):
        if not isinstance(node, ast.Call):
            continue
        func_expr = node.func
        if isinstance(func_expr, ast.Attribute) and func_expr.attr in (
            "strftime",
            "isoformat",
            "split",
            "rsplit",
        ):
            violations.append(func_expr.attr)
    return violations


def _bracketed_source_literals_outside_memory() -> list[str]:
    bracketed = {f"[{name}]" for name in _SOURCE_NAMES}
    hits: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel.startswith("src/mltgnt/memory/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value in bracketed:
                hits.append(f"{rel}:{node.lineno}")
    return hits


def _minute_format_literals_outside_memory() -> list[str]:
    hits: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel.startswith("src/mltgnt/memory/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == _MINUTE_FMT:
                hits.append(rel)
                break
    return hits


def test_no_memory_timestamp_formatting_outside_memory() -> None:
    """Issue #9382 AC-9 / #9386: memory writers and readers outside memory do not
    format times or split keys themselves."""
    assert _minute_format_literals_outside_memory() == []

    for rel, func_name in _OWNED_FUNCTIONS.items():
        func = _function_body(REPO_ROOT / rel, func_name)
        assert func is not None, f"missing {func_name} in {rel}"
        assert _calls_time_formatter(func) == []


def test_no_bracketed_source_names_outside_memory() -> None:
    """Issue #9386: sources are bare names; only memory adds brackets for display."""
    assert all(_BARE_SOURCE_RE.match(name) for name in _SOURCE_NAMES)
    assert _bracketed_source_literals_outside_memory() == []

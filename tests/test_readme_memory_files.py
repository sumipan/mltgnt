"""Every file written into the memory directories is listed in the README table."""

from __future__ import annotations

import fnmatch
import re
from datetime import datetime, timezone
from pathlib import Path

from mltgnt.config import MemoryConfig
from mltgnt.memory import append_memory_entry
from mltgnt.memory.semantic import SemanticStore

ROOT = Path(__file__).resolve().parents[1]
HEADING = "### Memory files"


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _table_rows(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    assert HEADING in lines, f"README.md has no {HEADING!r} heading"
    i = lines.index(HEADING) + 1
    while not lines[i].startswith("|"):
        i += 1
    header = _cells(lines[i])
    assert header[:2] == ["Name pattern", "Directory"]
    rows: list[tuple[str, str]] = []
    for line in lines[i + 2 :]:
        if not line.startswith("|"):
            break
        cells = _cells(line)
        rows.append((cells[0].strip("`"), cells[1]))
    return rows


def _glob(pattern: str) -> str:
    pattern = re.sub(r"<[^>]*>", "*", pattern).replace("YYYY-MM", "*")
    if pattern.endswith("/"):
        return pattern + "*"
    return pattern


def _created_files(tmp_path: Path) -> list[Path]:
    cfg = MemoryConfig(chat_dir=tmp_path, commit_debounce_sec=None)
    at = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    append_memory_entry(cfg, "alice", "user", "hi", at=at, source_tag="test")
    SemanticStore(
        tmp_path / "memory" / "alice" / "semantic.jsonl", persona_stem="alice"
    ).append("preference", "likes tea", "user", "test", ts=at)
    return sorted(p for p in tmp_path.rglob("*") if p.is_file())


def _unmatched(text: str, tmp_path: Path) -> list[str]:
    rows = _table_rows(text)
    missing: list[str] = []
    for path in _created_files(tmp_path):
        rel = path.relative_to(tmp_path)
        if rel.parts[0] == "memory" and len(rel.parts) > 1:
            name, marker = Path(*rel.parts[1:]).as_posix(), "<memory dir>"
        else:
            name, marker = rel.as_posix(), "chat_dir"
        if not any(
            marker in directory and fnmatch.fnmatchcase(name, _glob(pattern))
            for pattern, directory in rows
        ):
            missing.append(name)
    return missing


def test_every_created_file_is_in_readme_table(tmp_path: Path) -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert _unmatched(text, tmp_path) == []


def test_lock_row_is_what_matches_lock_files(tmp_path: Path) -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = text.splitlines()
    kept = [ln for ln in lines if not ln.startswith("| `.lock-memory-<persona>`")]
    assert len(kept) == len(lines) - 1
    assert ".lock-memory-alice" in _unmatched("\n".join(kept), tmp_path)

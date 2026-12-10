"""
tests/test_memory.py — mltgnt.memory Unit Test

Design: Issue #118 §7 AC-1, Issue #823 (JSONL Contact Us)
"""
from __future__ import annotations

import datetime
import json
import threading
from pathlib import Path

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory import (
    append_memory_entry,
    read_memory_tail_text,
    memory_file_path,
    persona_memory_lock,
)
from mltgnt.memory.api import read_memory_preferences
from mltgnt.memory._format import (
    MemoryEntry,
    parse_timestamp,
    write_store_version_marker,
    MemoryFormatError,
    parse_jsonl,
    serialize_entry,
    assemble_entries_text,
)


def make_config(tmp_path: Path) -> MemoryConfig:
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    write_store_version_marker(mem_dir)
    return MemoryConfig(
        chat_dir=tmp_path,
        chat_memory_dir=mem_dir,
    )


def _write_jsonl(path: Path, entries: list[MemoryEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(serialize_entry(e) + "\n")


def _v2_entry(ts: str, role: str, content: str, source: str, **kwargs) -> MemoryEntry:
    return MemoryEntry(ts=parse_timestamp(ts), role=role, content=content, source=source, **kwargs)

# ---------------------------------------------------------------------------
# JSONL Round Trip
# ---------------------------------------------------------------------------

def test_parse_jsonl_rejects_invalid_lines(tmp_path: Path) -> None:
    """Invalid JSONL raises MemoryFormatError (version 2)."""
    path = tmp_path / "test.jsonl"
    path.write_text(
        '{"ts":"2030-01-01T00:00:00+09:00","role":"user","content":"ok","source": "file"}\n'
        'INVALID JSON LINE\n'
        '{"ts":"2030-01-02T00:00:00+09:00","role":"user","content":"also ok","source": "file"}\n',
        encoding="utf-8",
    )
    with pytest.raises(MemoryFormatError):
        parse_jsonl(path)

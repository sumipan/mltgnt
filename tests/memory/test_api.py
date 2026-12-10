"""Tests for mltgnt.memory.api append entry helpers (Issue #9382, #9386)."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory import MemoryFormatError
from mltgnt.memory.api import append_memory_entry, memory_file_path


def _config(tmp_path: Path) -> MemoryConfig:
    return MemoryConfig(chat_dir=tmp_path, chat_memory_dir=tmp_path / "memory", commit_debounce_sec=3600)


def test_append_memory_entry_at_is_stored_as_aware_iso(tmp_path: Path) -> None:
    """Issue #9382 AC-1 / #9386: ``at`` is stored as the same instant with its offset."""
    config = _config(tmp_path)
    at = datetime(2026, 12, 10, 1, 2, tzinfo=UTC)
    append_memory_entry(
        config,
        "p",
        "user",
        "hello",
        at=at,
        source_tag="chat",
    )
    line = json.loads(memory_file_path(config, "p").read_text(encoding="utf-8").strip())
    assert datetime.fromisoformat(line["ts"]) == at
    assert line["ts"].endswith("+00:00")


def test_append_memory_entry_rejects_naive_at(tmp_path: Path) -> None:
    """Issue #9382 AC-2."""
    config = _config(tmp_path)
    with pytest.raises(ValueError, match="timezone-aware"):
        append_memory_entry(
            config,
            "p",
            "user",
            "hello",
            at=datetime(2026, 12, 10, 1, 2),
            source_tag="chat",
        )
    assert not memory_file_path(config, "p").exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timestamp": "2026-12-10T10:00:00+09:00", "at": datetime(2026, 12, 10, 1, 0, tzinfo=UTC)},
        {},
    ],
)
def test_append_memory_entry_rejects_both_or_neither_time(
    tmp_path: Path,
    kwargs: dict,
) -> None:
    """Issue #9382 AC-4."""
    config = _config(tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        append_memory_entry(config, "p", "user", "hello", source_tag="chat", **kwargs)
    assert not memory_file_path(config, "p").exists()


def test_append_memory_entry_aware_timestamp_string_is_stored(tmp_path: Path) -> None:
    """Issue #9382 AC-6 / #9386: a stored-form timestamp string is kept as is."""
    config = _config(tmp_path)
    ts = "2026-12-10T10:00:00+09:00"
    append_memory_entry(config, "p", "user", "hello", ts, source_tag="chat")
    line = json.loads(memory_file_path(config, "p").read_text(encoding="utf-8").strip())
    assert line["ts"] == ts
    assert line["source"] == "chat"


@pytest.mark.parametrize(
    ("timestamp", "source_tag"),
    [
        ("2026-12-10 09:25", "slack"),
        ("2026-12-10T09:25:00", "slack"),
        ("2026-12-10T09:25:00+09:00", "[slack]"),
    ],
)
def test_append_memory_entry_rejects_old_forms_without_writing(
    tmp_path: Path,
    timestamp: str,
    source_tag: str,
) -> None:
    """Issue #9386: naive timestamps and bracketed sources are refused before writing."""
    config = _config(tmp_path)
    with pytest.raises(MemoryFormatError):
        append_memory_entry(config, "p", "user", "hello", timestamp, source_tag=source_tag)
    assert not memory_file_path(config, "p").exists()


def test_append_memory_entry_rejected_input_leaves_existing_file_unchanged(
    tmp_path: Path,
) -> None:
    """Issue #9386: a refused append does not touch earlier records."""
    config = _config(tmp_path)
    append_memory_entry(config, "p", "user", "first", "2026-12-10T09:00:00+09:00", source_tag="slack")
    path = memory_file_path(config, "p")
    before = path.read_text(encoding="utf-8")
    with pytest.raises(MemoryFormatError):
        append_memory_entry(config, "p", "user", "second", "2026-12-10 09:25", source_tag="slack")
    with pytest.raises(MemoryFormatError):
        append_memory_entry(
            config, "p", "user", "third", "2026-12-10T09:25:00+09:00", source_tag="[slack]"
        )
    assert path.read_text(encoding="utf-8") == before

"""Tests for mltgnt.memory.api (Issue #9386)."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory._format import MemoryFormatError, format_timestamp
from mltgnt.memory.api import append_memory_entry, memory_file_path


def _config(tmp_path: Path) -> MemoryConfig:
    return MemoryConfig(chat_dir=tmp_path, chat_memory_dir=tmp_path / "memory", commit_debounce_sec=3600)


def test_append_memory_entry_at_writes_version_two_fields(tmp_path: Path) -> None:
    """Issue #9386: ``at`` is stored as timezone-aware ISO in ``ts``."""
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
    assert line["ts"] == format_timestamp(at)
    assert line["source"] == "chat"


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


def test_append_memory_entry_rejects_legacy_timestamp_and_bracket_source(tmp_path: Path) -> None:
    """Issue #9386 AC."""
    config = _config(tmp_path)
    with pytest.raises(MemoryFormatError):
        append_memory_entry(config, "p", "user", "hello", "2026-12-10 10:00", source_tag="chat")
    with pytest.raises(MemoryFormatError):
        append_memory_entry(
            config,
            "p",
            "user",
            "hello",
            datetime(2026, 12, 10, 10, 0, tzinfo=ZoneInfo("Asia/Tokyo")).isoformat(),
            source_tag="[slack]",
        )
    assert not memory_file_path(config, "p").exists()

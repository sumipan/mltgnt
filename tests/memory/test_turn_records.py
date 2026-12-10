"""Tests for mltgnt.memory.turn_records (#8540)."""
from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo

from mltgnt.memory.turn_records import (
    LEGACY_DIRECT_DEDUPE_PREFIX,
    LEGACY_DIRECT_SOURCE_TAG,
    LEGACY_OBSERVE_DEDUPE_PREFIX,
    LEGACY_OBSERVE_SOURCE_TAG,
    PATROL_SOURCE_TAG,
    SCHEDULED_SOURCE_TAG,
    TOOL_TRACE_RESULT_MAX_CHARS,
    direct_dedupe_base,
    format_tool_trace_block,
    observe_dedupe_key,
    patrol_dedupe_key,
    scheduled_dedupe_base,
)


def test_turn_record_helpers_preserve_legacy_format() -> None:
    """Issue #8540: dedupe keys keep slack-direct / slack-observe prefixes."""
    base = direct_dedupe_base("space", "thread", "msg-1")
    assert base == f"{LEGACY_DIRECT_DEDUPE_PREFIX}:space:thread:msg-1"
    assert (
        observe_dedupe_key("space", "msg-1", "observer")
        == f"{LEGACY_OBSERVE_DEDUPE_PREFIX}:space:msg-1:observer"
    )


def test_scheduled_and_patrol_keys_keep_legacy_form() -> None:
    """Issue #9382 AC-5."""
    fired_at = datetime(2026, 12, 10, 10, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
    assert scheduled_dedupe_base("job", fired_at) == "scheduled:job:2026-12-10T10:00:00+09:00"
    assert patrol_dedupe_key("job", "post-1") == "patrol:job:post-1"


def test_format_tool_trace_block_truncates_long_results() -> None:
    long_result = "x" * (TOOL_TRACE_RESULT_MAX_CHARS + 50)
    block = format_tool_trace_block(
        [{"tool": "read_file", "args": {"path": "a.md"}, "result": long_result}]
    )
    assert "[tool: read_file(path='a.md')]" in block
    result_line = next(line for line in block.splitlines() if line.startswith("[result:"))
    assert result_line.endswith("…(truncated)]")
    assert long_result[:TOOL_TRACE_RESULT_MAX_CHARS] in result_line


def test_source_constants_are_bare_source_names() -> None:
    """Issue #9386: hosts pass these constants straight to the memory entry point."""
    for source in (
        LEGACY_DIRECT_SOURCE_TAG,
        LEGACY_OBSERVE_SOURCE_TAG,
        SCHEDULED_SOURCE_TAG,
        PATROL_SOURCE_TAG,
    ):
        assert re.fullmatch(r"[a-z0-9-]+", source)

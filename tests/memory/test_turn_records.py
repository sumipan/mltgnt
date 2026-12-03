"""Tests for mltgnt.memory.turn_records (#8540)."""
from __future__ import annotations

from mltgnt.memory.turn_records import (
    LEGACY_DIRECT_DEDUPE_PREFIX,
    LEGACY_OBSERVE_DEDUPE_PREFIX,
    TOOL_TRACE_RESULT_MAX_CHARS,
    direct_dedupe_base,
    format_tool_trace_block,
    observe_dedupe_key,
)


def test_turn_record_helpers_preserve_legacy_format() -> None:
    """Issue #8540: dedupe keys keep slack-direct / slack-observe prefixes."""
    base = direct_dedupe_base("space", "thread", "msg-1")
    assert base == f"{LEGACY_DIRECT_DEDUPE_PREFIX}:space:thread:msg-1"
    assert (
        observe_dedupe_key("space", "msg-1", "observer")
        == f"{LEGACY_OBSERVE_DEDUPE_PREFIX}:space:msg-1:observer"
    )


def test_format_tool_trace_block_truncates_long_results() -> None:
    long_result = "x" * (TOOL_TRACE_RESULT_MAX_CHARS + 50)
    block = format_tool_trace_block(
        [{"tool": "read_file", "args": {"path": "a.md"}, "result": long_result}]
    )
    assert "[tool: read_file(path='a.md')]" in block
    result_line = next(line for line in block.splitlines() if line.startswith("[result:"))
    assert result_line.endswith("…(truncated)]")
    assert long_result[:TOOL_TRACE_RESULT_MAX_CHARS] in result_line

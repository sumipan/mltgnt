"""Tests for mltgnt.memory.core_render (Issue #4037)."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone, UTC

import pytest

from mltgnt.memory.core_render import mandatory_bytes, render_core
from mltgnt.memory.semantic import SemanticEntry

JST = timezone(timedelta(hours=9))


def _e(n: int, kind: str, content: str, *, status: str = "active", day: int = 1) -> SemanticEntry:
    return SemanticEntry(
        id=f"m_2026-09-{day:02d}_{n:04d}",
        ts=datetime(2026, 9, day, 10, n, tzinfo=JST),
        kind=kind,
        content=content,
        subject="user",
        source="s",
        status=status,
    )


def test_empty_returns_empty_string() -> None:
    assert render_core([]) == ""
    assert render_core([_e(1, "fact", "x", status="superseded")]) == ""



def test_superseded_entries_are_excluded() -> None:
    out = render_core([_e(1, "fact", "gone", status="superseded"), _e(2, "fact", "kept")])
    assert "gone" not in out
    assert "- [fact] kept" in out


def test_custom_heading_and_newlines_collapsed() -> None:
    out = render_core([_e(1, "fact", "line one\nline two")], heading="# Core")
    assert out == "# Core\n- [fact] line one line two"


def test_over_budget_drops_fact_and_preference_but_keeps_mandatory() -> None:
    entries = [_e(i, "fact", "f" * 200, day=2) for i in range(1, 30)]
    entries += [_e(i, "preference", "p" * 200, day=3) for i in range(1, 10)]
    entries += [_e(1, "caveat", "never share keys"), _e(2, "commitment", "ship on friday")]
    out = render_core(entries, max_bytes=4096)
    assert len(out.encode("utf-8")) <= 4096
    assert "- [caveat] never share keys" in out
    assert "- [commitment] ship on friday" in out
    assert out.count("[preference]") == 9
    assert 0 < out.count("[fact]") < 29


def test_newest_facts_win_under_budget() -> None:
    entries = [_e(1, "fact", "older " + "x" * 50), _e(2, "fact", "newer " + "y" * 50)]
    out = render_core(entries, max_bytes=80)
    assert "newer" in out
    assert "older" not in out


def test_mandatory_over_budget_is_not_truncated_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    """Issue #10207 AC6."""
    entries = [_e(i, "caveat", "c" * 100) for i in range(1, 6)] + [_e(9, "fact", "dropped")]
    with caplog.at_level(logging.WARNING, logger="mltgnt.memory.core_render"):
        out = render_core(entries, max_bytes=200)
    assert out.count("[caveat]") == 5
    assert "dropped" not in out
    warnings = [r.getMessage() for r in caplog.records]
    assert any("not truncated" in msg for msg in warnings)
    assert any("max_bytes" in msg for msg in warnings)


def test_mandatory_bytes_matches_render_core_mandatory_lines() -> None:
    """Issue #10147 AC7: mandatory_bytes counts only active caveat/commitment lines."""
    active_caveat = _e(1, "caveat", "watch the gap")
    active_commit = _e(2, "commitment", "reply daily")
    active_fact = _e(3, "fact", "lives nearby")
    closed_caveat = _e(4, "caveat", "old rule", status="superseded")
    entries = [active_caveat, active_commit, active_fact, closed_caveat]
    rendered = render_core(entries)
    mandatory_only = "\n".join(
        line for line in rendered.splitlines()[1:] if not line.startswith("- [fact]")
    )
    assert mandatory_bytes(entries) == len(mandatory_only.encode("utf-8"))


def test_newest_is_decided_by_instant_across_offsets() -> None:
    """Issue #9386: ordering compares ts as datetimes, not strings."""
    later_utc = SemanticEntry(
        id="m_a", ts=datetime(2026, 9, 1, 2, 0, tzinfo=UTC), kind="fact",
        content="later " + "x" * 50, subject="user", source="s",
    )
    earlier_jst = SemanticEntry(
        id="m_b", ts=datetime(2026, 9, 1, 10, 0, tzinfo=JST) - timedelta(hours=1), kind="fact",
        content="earlier " + "y" * 50, subject="user", source="s",
    )
    out = render_core([later_utc, earlier_jst], max_bytes=80)
    assert "later" in out
    assert "earlier" not in out

"""Patrol reply contract tests (Issue #9006)."""
from __future__ import annotations

import pytest

from mltgnt.patrol.contract import Reply, Violation, parse_reply

ELIGIBLE = ("t:1", "t:2")


def test_parse_reply_returns_reply_or_each_violation_code() -> None:
    """Issue #9006 AC-6."""
    ok_single = parse_reply('PATROL_TARGETS: ["t:1"]\nhello', ELIGIBLE, 400)
    assert isinstance(ok_single, Reply)
    assert ok_single.targets == ("t:1",)
    assert ok_single.text == "hello"

    ok_multi = parse_reply(
        'PATROL_TARGETS: ["t:1", "t:2"]\nline', ELIGIBLE, 400
    )
    assert isinstance(ok_multi, Reply)
    assert ok_multi.targets == ("t:1", "t:2")

    ok_silent = parse_reply("PATROL_TARGETS: []\n", ELIGIBLE, 400)
    assert isinstance(ok_silent, Reply)
    assert ok_silent.targets == ()

    cases = {
        "": "empty",
        "PATROL_TARGETS: bad\n": "targets_json",
        "PATROL_TARGETS: []\nstill text": "silent_with_text",
        "PATROL_TARGETS: [1]\nx": "targets_json",
        "PATROL_TARGETS: [\"t:9\"]\nhi": "target_not_allowed",
        'PATROL_TARGETS: ["t:1", "t:1"]\nhi': "targets_duplicate",
        'PATROL_TARGETS: ["t:1"]\n': "text_empty",
        'PATROL_TARGETS: ["t:1"]\n' + ("x" * 401): "text_too_long",
        "no header\n": "targets_count",
        'PATROL_TARGETS: ["t:1"]\nPATROL_TARGETS: []\nhi': "targets_count",
    }
    for raw, code in cases.items():
        result = parse_reply(raw, ELIGIBLE, 400)
        assert isinstance(result, Violation), raw
        assert result.code == code


def test_cover_all_partial_targets_is_targets_incomplete() -> None:
    """Issue #9081 AC-1."""
    result = parse_reply(
        'PATROL_TARGETS: ["t:1"]\nhi',
        ("t:1", "t:2"),
        400,
        cover_all=True,
    )
    assert result == Violation("targets_incomplete", missing=("t:2",))


def test_cover_all_silent_reply_is_targets_incomplete() -> None:
    """Issue #9081 AC-2."""
    result = parse_reply(
        "PATROL_TARGETS: []\n",
        ("t:1", "t:2"),
        400,
        cover_all=True,
    )
    assert result == Violation(
        "targets_incomplete", missing=("t:1", "t:2")
    )


def test_cover_all_all_targets_passes() -> None:
    """Issue #9081 AC-3."""
    result = parse_reply(
        'PATROL_TARGETS: ["t:2", "t:1"]\nhi',
        ("t:1", "t:2"),
        400,
        cover_all=True,
    )
    assert isinstance(result, Reply)
    assert result.targets == ("t:2", "t:1")
    assert result.text == "hi"


def test_without_cover_all_partial_and_silent_replies_pass() -> None:
    """Issue #9081 AC-4."""
    partial = parse_reply('PATROL_TARGETS: ["t:1"]\nhi', ("t:1", "t:2"), 400)
    assert isinstance(partial, Reply)
    assert partial.targets == ("t:1",)

    silent = parse_reply("PATROL_TARGETS: []\n", ("t:1", "t:2"), 400)
    assert isinstance(silent, Reply)
    assert silent.targets == ()

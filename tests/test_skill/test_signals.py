"""Tests for split_status_lines (Issue #9681)."""
from __future__ import annotations

from mltgnt.skill.signals import split_status_lines


def test_middle_bare_marker_is_not_stripped_from_body() -> None:
    """Issue #9681 AC4."""
    split = split_status_lines("head\nACCEPTED\nTODO: x", ["ACCEPTED"])
    assert split.body == "head\nACCEPTED\nTODO: x"


def test_non_name_shape_marker_stays_in_body() -> None:
    """Issue #9681 AC11."""
    split = split_status_lines(
        "preamble\n\nACCEPTED:NO_ACTION",
        ["ACCEPTED", "ACCEPTED:NO_ACTION"],
    )
    assert split.body == "preamble\n\nACCEPTED:NO_ACTION"
    assert split.status == "ACCEPTED:NO_ACTION"
    assert split.violation == ""


def test_pipeline_status_rejected_prefix_moves_reason_to_body() -> None:
    """Issue #9681 AC12."""
    split = split_status_lines(
        "PIPELINE_STATUS: REJECTED: missing argument",
        ["REJECTED: "],
    )
    assert split.body == "missing argument"
    assert split.status == "REJECTED"
    assert split.violation == ""


def test_trailing_pipeline_status_overrides_bare_marker() -> None:
    """Issue #9681 AC13."""
    split = split_status_lines(
        "report body\nACCEPTED\n\nPIPELINE_STATUS: REJECTED",
        ["ACCEPTED"],
    )
    assert split.body == "report body"
    assert split.status == "REJECTED"
    assert split.violation == ""


def test_prefix_marker_with_trailing_space_is_stripped() -> None:
    """Declarations are compared after trimming surrounding whitespace."""
    split = split_status_lines("body\nREJECTED:missing argument", ["REJECTED: "])
    assert split.body == "body\nmissing argument"
    assert split.status == "REJECTED"
    assert split.violation == ""


def test_body_without_status_lines_is_returned_unchanged() -> None:
    text = "line one\r\nline two\n"
    split = split_status_lines(text, ["ACCEPTED"])
    assert split.body == text
    assert split.violation == "P3: status line missing"

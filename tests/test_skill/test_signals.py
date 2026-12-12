"""Tests for split_status_lines (Issue #9681) and split_signals (Issue #9757)."""
from __future__ import annotations

from pathlib import Path

from mltgnt.skill.models import Declaration, ProducesSpec, SkillMeta
from mltgnt.skill.signals import split_signals, split_status_lines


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


def test_decorated_pipeline_status_line_is_stripped() -> None:
    """Issue #9705 AC2."""
    split = split_status_lines("body\n- **PIPELINE_STATUS: ACCEPTED**", ["ACCEPTED"])
    assert split.body == "body"
    assert split.status == "ACCEPTED"
    assert split.violation == ""


def test_split_signals_strips_status_and_declaration_lines(tmp_path: Path) -> None:
    """Issue #9757 AC4."""
    skill_md = tmp_path / "demo" / "SKILL.md"
    skill_md.parent.mkdir(parents=True)
    meta = SkillMeta(
        name="demo",
        description="d",
        argument_hint="",
        model=None,
        path=skill_md,
        produces=ProducesSpec(status_markers=["ACCEPTED"]),
        declarations=[
            Declaration(name="NOTE", run=("echo", "note"), payload="text"),
        ],
    )
    split = split_signals("body\nACCEPTED\nNOTE: x", meta)
    assert split.body == "body"
    assert split.status == "ACCEPTED"
    assert len(split.declarations) == 1
    assert split.declarations[0].payload == "x"
    assert split.violations == ()

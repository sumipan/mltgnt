"""Tests for split_status_lines (Issue #9681) and split_signals (Issue #9757)."""
from __future__ import annotations

from pathlib import Path

from mltgnt.skill.models import Declaration, ProducesSpec, SkillMeta
from mltgnt.skill.signals import (
    split_signals,
    split_status_lines,
    status_repair_prompt,
    status_violation,
)


def test_status_repair_prompt_text() -> None:
    """Issue #9958 AC2."""
    result = status_repair_prompt(
        "body\n\n",
        "P3: status line missing",
        None,
        ["ACCEPTED", "REJECTED"],
    )
    assert result == (
        "The scheduled skill reply below is missing a valid status marker.\n"
        "PIPELINE_STATUS_VIOLATION: P3: status line missing\n"
        "PIPELINE_STATUS_GOT: <absent>\n"
        'PIPELINE_STATUS_EXPECTED: ["ACCEPTED", "REJECTED"]\n'
        "\n"
        "Choose exactly one marker from the expected list that fits the reply "
        "content. Return only that single line — nothing else.\n"
        "Use PIPELINE_STATUS: <value> on its own trailing line. "
        "Do not rewrite the reply body.\n"
        "\n"
        "<<<REPLY\n"
        "body\n"
        "REPLY>>>\n"
    )


def test_middle_status_line_is_not_stripped_from_body() -> None:
    """A PIPELINE_STATUS line that is not trailing stays in the body."""
    text = "head\nPIPELINE_STATUS: INVALID_STATE\nTODO: x"
    split = split_status_lines(text, ["ACCEPTED"])
    assert split.body == text
    assert split.status is None


def test_bare_marker_lines_are_not_read() -> None:
    """Issue #9681 AC4: a bare marker line is body text, not a status."""
    split = split_status_lines("head\nACCEPTED\nTODO: x", ["ACCEPTED"])
    assert split.body == "head\nACCEPTED\nTODO: x"
    assert split.status is None


def test_ac7_leading_status_and_bare_trailing_token_are_not_read() -> None:
    """AC7: only trailing PIPELINE_STATUS lines are status lines."""
    for text in (
        "PIPELINE_STATUS: ACCEPTED\nreport body",
        "report body\nACCEPTED",
    ):
        split = split_status_lines(text, [])
        assert split.status is None
        assert split.body == text


def test_colon_suffix_marker_is_not_read() -> None:
    """The legacy `REJECTED:<reason>` line is no longer a status line."""
    text = "body\nREJECTED:missing argument"
    split = split_status_lines(text, ["REJECTED"])
    assert split.status is None
    assert split.body == text


def test_pipeline_status_reason_moves_to_body() -> None:
    """Issue #9681 AC12: the reason after the word is appended to the body."""
    split = split_status_lines(
        "PIPELINE_STATUS: REJECTED missing argument",
        ["REJECTED"],
    )
    assert split.body == "missing argument"
    assert split.status == "REJECTED"
    assert split.violation == ""


def test_bottom_status_line_wins_over_earlier_status_line() -> None:
    """Issue #9681 AC13: with several trailing status lines the bottom one decides."""
    split = split_status_lines(
        "report body\nPIPELINE_STATUS: ACCEPTED\n\nPIPELINE_STATUS: REJECTED",
        ["ACCEPTED"],
    )
    assert split.body == "report body"
    assert split.status == "REJECTED"
    assert split.violation == ""


def test_status_violation_p3_p4() -> None:
    assert status_violation(None, []) == ""
    assert status_violation("ANY", []) == ""
    assert status_violation(None, ["ACCEPTED"]) == "P3: status line missing"
    assert status_violation("FOO", ["ACCEPTED"]) == "P4: unknown status FOO"
    assert status_violation("ACCEPTED", ["ACCEPTED"]) == ""
    for word in ("ALREADY_APPLIED", "INVALID_STATE", "REJECTED", "SKIPPED"):
        assert status_violation(word, ["ACCEPTED"]) == ""


def test_split_status_lines_reports_violation() -> None:
    assert (
        split_status_lines("body\nPIPELINE_STATUS: FOO", ["ACCEPTED"]).violation
        == "P4: unknown status FOO"
    )
    assert split_status_lines("", ["ACCEPTED"]).violation == "P3: status line missing"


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
    split = split_signals("body\nPIPELINE_STATUS: ACCEPTED\nNOTE: x", meta)
    assert split.body == "body"
    assert split.status == "ACCEPTED"
    assert len(split.declarations) == 1
    assert split.declarations[0].payload == "x"
    assert split.violations == ()

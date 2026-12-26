"""Result sanitizing: noise, markers, status lines, repeats and final assistant text."""

from __future__ import annotations

import json

import pytest

from mltgnt.media._core.sanitizer import (
    dedupe_trailing_repeated_block,
    extract_final_assistant_text,
    sanitize_result_body,
)

LONG = "x" * 90


def _ev(**kw: object) -> str:
    return json.dumps(kw)


def _final(text: str) -> str:
    return _ev(type="assistant", message={"role": "assistant", "content": [{"type": "text", "text": text}]})


def test_sanitize_without_patterns_only_strips() -> None:
    assert sanitize_result_body("  a\n\nb  \n") == "a\n\nb"


def test_sanitize_blank_text_returns_empty() -> None:
    assert sanitize_result_body(" \n\t ") == ""


def test_sanitize_drops_leading_noise_paragraphs() -> None:
    text = "noise one\n\nnoise two\n\nreal\n\nnoise later"
    out = sanitize_result_body(text, leading_noise=lambda p: p.startswith("noise"))
    assert out == "real\n\nnoise later"


def test_sanitize_applies_formatter() -> None:
    assert sanitize_result_body("abc", formatter=str.upper) == "ABC"


def test_sanitize_cuts_at_earliest_marker_and_ignores_empty_marker() -> None:
    out = sanitize_result_body("keep <<B>> mid <<A>> tail", cut_markers=["<<A>>", "", "<<B>>"])
    assert out == "keep"


def test_sanitize_drops_status_lines_by_exact_and_prefix() -> None:
    text = "one\nDONE\n  [st] progress\ntwo\nDONE but more"
    out = sanitize_result_body(text, status_exact=["DONE"], status_prefixes=["[st]"])
    assert out == "one\ntwo\nDONE but more"


def test_sanitize_dedupes_repeated_trailing_block() -> None:
    assert sanitize_result_body(f"head\n\n{LONG}\n\n{LONG}") == f"head\n\n{LONG}"


def test_dedupe_keeps_one_copy_of_long_repeat() -> None:
    assert dedupe_trailing_repeated_block(f"a\n\n{LONG}\n\n{LONG}\n") == f"a\n\n{LONG}"


def test_dedupe_keeps_short_repeat() -> None:
    assert dedupe_trailing_repeated_block("hi\n\nhi") == "hi\n\nhi"


def test_dedupe_short_repeat_with_custom_threshold() -> None:
    assert dedupe_trailing_repeated_block("hello\n\nhello", min_repeat_chars=3) == "hello"


def test_dedupe_keeps_different_paragraphs() -> None:
    body = f"{LONG}\n\n{'y' * 90}"
    assert dedupe_trailing_repeated_block(body) == body


def test_dedupe_single_long_paragraph_unchanged() -> None:
    assert dedupe_trailing_repeated_block(f" {LONG * 2} ") == LONG * 2


def test_extract_returns_last_final_text_after_last_tool_call() -> None:
    lines = [
        _final("early"),
        _ev(type="tool_call", name="t"),
        _final("first"),
        _final("second"),
    ]
    assert extract_final_assistant_text("\n".join(lines)) == "second"


def test_extract_joins_text_blocks() -> None:
    content = [{"type": "text", "text": "a"}, {"type": "other"}, {"type": "text", "text": "b"}]
    line = _ev(type="assistant", message={"role": "assistant", "content": content})
    assert extract_final_assistant_text(line) == "ab"


def test_extract_ignores_streaming_deltas() -> None:
    msg = {"role": "assistant", "content": [{"type": "text", "text": "delta"}]}
    lines = [
        _final("final"),
        _ev(type="assistant", message=msg, timestamp_ms=1),
        _ev(type="assistant", message=msg, model_call_id="m"),
    ]
    assert extract_final_assistant_text("\n".join(lines)) == "final"


def test_extract_none_when_no_text_after_last_tool_call() -> None:
    text = "\n".join([_final("before"), _ev(type="tool_call")])
    assert extract_final_assistant_text(text) is None


def test_extract_none_for_empty_or_blank_input() -> None:
    assert extract_final_assistant_text("") is None
    assert extract_final_assistant_text("  \n ") is None


def test_extract_skips_invalid_lines_and_unexpected_shapes() -> None:
    bad_role = _ev(type="assistant", message={"role": "user", "content": [{"type": "text", "text": "u"}]})
    bad_content = _ev(type="assistant", message={"role": "assistant", "content": "str"})
    lines = ["not json", "[1, 2]", "", bad_role, bad_content, _final("ok")]
    assert extract_final_assistant_text("\n".join(lines)) == "ok"


def test_internal_helpers_are_not_public() -> None:
    import mltgnt.agent
    import mltgnt.media

    for name in (
        "dedupe_trailing_repeated_block",
        "extract_final_assistant_text",
        "sanitize_result_body",
        "strip_leading_paragraphs",
    ):
        assert name not in mltgnt.media.__all__
    assert "run_skill_contract" not in mltgnt.agent.__all__
    with pytest.raises(ImportError):
        from mltgnt.media import sanitize_result_body  # noqa: F401

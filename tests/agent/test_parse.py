"""tests/agent/test_parse.py — tool-call JSON extraction and error codes (#9189)."""
from __future__ import annotations

import json

import pytest

from mltgnt.agent._parse import (
    _find_json_candidate,
    _parse_error_paragraph,
    _parse_json_response,
    _parse_tool_call,
)


def test_last_fenced_block_wins():
    """AC1: an example block in the prose is ignored; the last block is read."""
    raw = (
        "Here is an example:\n"
        '```json\n{"tool": "example", "args": {}}\n```\n'
        "Now the real call:\n"
        '```json\n{"tool": "final", "args": {"x": 1}}\n```'
    )
    assert _parse_json_response(raw) == {"tool": "final", "args": {"x": 1}}


def test_find_json_candidate_uses_last_fenced_block():
    bad = json.dumps({"tool": "nope", "args": {}})
    good = json.dumps({"tool": "done", "args": {}})
    raw = f"```json\n{bad}\n```\nprose\n```json\n{good}\n```"
    assert _find_json_candidate(raw) == good


def test_single_fenced_block():
    """AC2: a single fenced block is returned as a dict."""
    raw = 'text\n```json\n{"tool": "t", "args": {"a": 1}}\n```\nmore'
    assert _parse_json_response(raw) == {"tool": "t", "args": {"a": 1}}


def test_no_fence_uses_first_to_last_brace():
    """AC3: without a fence, first { through last } is parsed."""
    raw = 'Sure. {"tool": "t", "args": {"a": 1}} done'
    assert _parse_json_response(raw) == {"tool": "t", "args": {"a": 1}}


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("no json here", "no_json"),
        ('{"tool": "t", "args": }', "invalid_json"),
        ('{"tools": 1}', "tools_not_list"),
        ('{"tool": "t"}', "missing_tool_or_args"),
        ('{"tools": [{"tool": "x"}]}', "missing_tool_or_args"),
        ('{"tools": ["x"]}', "missing_tool_or_args"),
    ],
)
def test_failure_reason_codes(raw, code):
    """AC4: each failure returns its reason code."""
    assert _parse_tool_call(raw) == (None, code)
    assert _parse_json_response(raw) is None


def test_parse_error_paragraph_format():
    text = _parse_error_paragraph("no_json")
    assert text.startswith("[PARSE_ERROR] no_json: ")
    assert "Reply with exactly one fenced json block at the end of your reply" in text

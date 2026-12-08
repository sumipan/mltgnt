"""tests/agent/test_parse.py — tool-call JSON extraction and error codes (#9189)."""
from __future__ import annotations

import json

from mltgnt.agent._parse import (
    _find_json_candidate,
    _parse_error_paragraph,
    _parse_tool_call,
)


def test_find_json_candidate_uses_last_fenced_block():
    bad = json.dumps({"tool": "nope", "args": {}})
    good = json.dumps({"tool": "done", "args": {}})
    raw = f"```json\n{bad}\n```\nprose\n```json\n{good}\n```"
    assert _find_json_candidate(raw) == good
    data, code = _parse_tool_call(raw)
    assert code is None
    assert isinstance(data, dict)
    assert data["tool"] == "done"


def test_parse_tool_call_returns_no_json():
    assert _parse_tool_call("no braces here") == (None, "no_json")
    assert _parse_error_paragraph("no_json").startswith("[PARSE_ERROR] no_json:")


def test_parse_tool_call_returns_invalid_json():
    assert _parse_tool_call('{"tool": }') == (None, "invalid_json")


def test_parse_tool_call_returns_tools_not_list():
    raw = json.dumps({"tools": "search"})
    assert _parse_tool_call(raw) == (None, "tools_not_list")


def test_parse_tool_call_returns_missing_tool_or_args():
    assert _parse_tool_call('{"tool": "x"}') == (None, "missing_tool_or_args")
    raw = json.dumps({"tools": [{"tool": "x"}]})
    assert _parse_tool_call(raw) == (None, "missing_tool_or_args")

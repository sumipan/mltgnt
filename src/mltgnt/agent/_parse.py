"""mltgnt.agent._parse — parse JSON from an LLM response."""
from __future__ import annotations

import json
import logging
import re
from typing import Literal, cast

_logger = logging.getLogger(__name__)

ParseErrorCode = Literal[
    "no_json",
    "invalid_json",
    "tools_not_list",
    "missing_tool_or_args",
]

_REASON_MESSAGES: dict[str, str] = {
    "no_json": "Response contains no JSON object.",
    "invalid_json": "Response is not valid JSON.",
    "tools_not_list": "The tools field must be a list.",
    "missing_tool_or_args": "Each tool call must include tool and args.",
}

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _find_json_candidate(raw: str) -> str | None:
    """Return JSON text from the last fenced block, or first ``{`` through last ``}``."""
    blocks = _FENCED_JSON_RE.findall(raw)
    if blocks:
        return cast(str, blocks[-1])
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    return raw[start : end + 1]


def _parse_error_paragraph(code: ParseErrorCode) -> str:
    return (
        f"[PARSE_ERROR] {code}: {_REASON_MESSAGES[code]} "
        "Reply with exactly one fenced json block at the end of your reply, "
        'for example: {"tool": "<name>", "args": {}}'
    )


def _validate_tool_entry(item: dict) -> dict | None:
    if "tool" not in item or "args" not in item:
        return None
    if not isinstance(item["args"], dict):
        return None
    if "thought" not in item:
        _logger.warning("thought key missing in LLM response; proceeding without thought")
    return item


def _parse_tool_call(raw: str) -> tuple[dict | list[dict] | None, ParseErrorCode | None]:
    """Parse tool-call JSON from raw LLM text.

    Returns ``(data, error_code)`` where ``error_code`` is set when ``data`` is ``None``.
    """
    candidate = _find_json_candidate(raw)
    if candidate is None:
        return None, "no_json"

    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return None, "invalid_json"

    if "tools" in data:
        tools = data["tools"]
        if not isinstance(tools, list):
            return None, "tools_not_list"
        validated: list[dict] = []
        for item in tools:
            if not isinstance(item, dict):
                return None, "missing_tool_or_args"
            entry = _validate_tool_entry(item)
            if entry is None:
                return None, "missing_tool_or_args"
            validated.append(entry)
        return validated, None

    entry = _validate_tool_entry(data)
    if entry is None:
        return None, "missing_tool_or_args"
    return entry, None


def _parse_json_response(raw: str) -> dict | list[dict] | None:
    """Extract tool-call JSON from raw LLM text.

    Parse priority:
      1. JSON inside the last ```json {...} ``` code block
      2. Substring from the first { to the last }

    Single form: {"tool": str, "args": dict} → dict
    Multi form: {"tools": [{"tool": str, "args": dict}, ...]} → list[dict]
    "args" is required. "thought" is optional (WARN log when missing).
    """
    data, _code = _parse_tool_call(raw)
    return data

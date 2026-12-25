"""
mltgnt.memory._sufficiency — LLM-based sufficiency judgment.

Design: Issue #197 Phase 2/3
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from mltgnt._llm_reply import reply_lines

_log = logging.getLogger(__name__)

SUFFICIENT_TOKEN = "SUFFICIENT"
INSUFFICIENT_TOKEN = "INSUFFICIENT"
MEMORY_TOKEN = "MEMORY"
SKILL_TOKEN = "SKILL"

__all__: list[str] = []


@dataclass(frozen=True)
class SearchAction:
    """Next search action decided by the LLM."""

    source: Literal["memory", "skill"]
    query: str


@dataclass(frozen=True)
class SufficiencyResult:
    """Sufficiency judgment result."""

    sufficient: bool
    action: SearchAction | None  # None when sufficient=True
    reason: str | None = None  # "parse_error" when the reply could not be read


def _build_prompt(query: str, collected_text: str) -> str:
    return f"""You are an assistant that judges whether collected information is sufficient.

User question: {query}

Collected information:
{collected_text}

Judge whether the information above is enough to answer the user's question.

If sufficient, output only "SUFFICIENT" on line 1.
If insufficient, output in this format:
Line 1: "INSUFFICIENT"
Line 2: search source ("MEMORY" or "SKILL")
Line 3: a search query to fill the missing information"""


def judge_sufficiency(
    query: str,
    collected_text: str,
    llm_call: Callable[[str], str],
) -> SufficiencyResult:
    """Judge sufficiency of collected information using an LLM.

    On parse failure, treat as sufficient=True (fail-safe).
    If the LLM call itself raises, propagate to the caller.

    Args:
        query: User question
        collected_text: Collected information text
        llm_call: Function that calls the LLM

    Returns:
        SufficiencyResult
    """
    prompt = _build_prompt(query, collected_text)
    response = llm_call(prompt)

    lines = reply_lines(response)
    if not lines:
        _log.debug("judge_sufficiency: empty response, treating as SUFFICIENT")
        return SufficiencyResult(sufficient=True, action=None, reason="parse_error")

    verdict_index: int | None = None
    verdict_token: str | None = None
    for index, line in enumerate(lines):
        upper = line.upper()
        if upper == SUFFICIENT_TOKEN:
            verdict_index = index
            verdict_token = SUFFICIENT_TOKEN
            break
        if upper == INSUFFICIENT_TOKEN:
            verdict_index = index
            verdict_token = INSUFFICIENT_TOKEN
            break

    if verdict_index is None or verdict_token is None:
        first = lines[0]
        _log.debug(
            "judge_sufficiency: unexpected response format '%s', treating as SUFFICIENT",
            first,
        )
        return SufficiencyResult(sufficient=True, action=None, reason="parse_error")

    if verdict_token == SUFFICIENT_TOKEN:
        return SufficiencyResult(sufficient=True, action=None)

    after = verdict_index + 1
    if len(lines) < after + 2:
        _log.debug(
            "judge_sufficiency: INSUFFICIENT response missing source/query lines, "
            "treating as SUFFICIENT"
        )
        return SufficiencyResult(sufficient=True, action=None, reason="parse_error")

    source_raw = lines[after].upper()
    requery = lines[after + 1]
    if source_raw == MEMORY_TOKEN:
        source: Literal["memory", "skill"] = "memory"
    elif source_raw == SKILL_TOKEN:
        source = "skill"
    else:
        _log.debug(
            "judge_sufficiency: unknown source '%s', treating as SUFFICIENT",
            source_raw,
        )
        return SufficiencyResult(sufficient=True, action=None, reason="parse_error")
    return SufficiencyResult(
        sufficient=False,
        action=SearchAction(source=source, query=requery),
    )


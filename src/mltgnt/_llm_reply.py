"""mltgnt._llm_reply — normalize line-oriented LLM replies for strict token checks."""
from __future__ import annotations

_FENCE_PREFIX = "```"
_TRAILING_PUNCT = ".,:;!"


def _strip_wrapping(line: str) -> str:
    s = line
    while s and s[0] in ("`", '"', "'"):
        s = s[1:]
    while s and s[-1] in ("`", '"', "'"):
        s = s[:-1]
    return s.rstrip(_TRAILING_PUNCT)


def reply_lines(text: str) -> list[str]:
    """Return the non-empty, unwrapped lines of an LLM reply."""
    result: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(_FENCE_PREFIX):
            continue
        line = _strip_wrapping(line).strip()
        if line:
            result.append(line)
    return result

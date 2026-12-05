"""Internal helpers for leading source-origin marker lines in assistant text."""
from __future__ import annotations

import logging
import re

_log = logging.getLogger(__name__)

_SOURCE_MARKER_LINE = re.compile(
    r"^(?:\[([a-z0-9_-]+)\]|\[\[([a-z0-9_-]+)\]\])$"
)


def strip_leading_source_marker(text: str) -> str:
    """Remove a single leading ``[tag]`` / ``[[tag]]`` line when ``tag`` matches the marker alphabet."""
    if not text:
        return text
    lines = text.split("\n")
    index = 0
    while index < len(lines) and not lines[index].strip():
        index += 1
    if index >= len(lines):
        return text
    line = lines[index]
    if _SOURCE_MARKER_LINE.fullmatch(line) is None:
        return text
    index += 1
    while index < len(lines) and not lines[index].strip():
        index += 1
    remainder = "\n".join(lines[index:])
    _log.debug("strip_leading_source_marker: removed leading source marker")
    return remainder

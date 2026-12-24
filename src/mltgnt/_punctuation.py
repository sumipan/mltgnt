"""Unicode-property punctuation predicates shared across packages."""

from __future__ import annotations

import unicodedata


def _is_other_punct_named(ch: str, suffix: str) -> bool:
    return len(ch) == 1 and unicodedata.category(ch) == "Po" and unicodedata.name(ch, "").endswith(suffix)


def is_comma(ch: str) -> bool:
    return _is_other_punct_named(ch, "COMMA")


def is_full_stop(ch: str) -> bool:
    return _is_other_punct_named(ch, "FULL STOP")


def is_middle_dot(ch: str) -> bool:
    return _is_other_punct_named(ch, "MIDDLE DOT")


def is_open_bracket(ch: str) -> bool:
    return len(ch) == 1 and unicodedata.category(ch) == "Ps"


def is_close_bracket(ch: str) -> bool:
    return len(ch) == 1 and unicodedata.category(ch) == "Pe"

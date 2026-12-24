"""Deterministic gate (no side effects, medium-agnostic) (#3318).

Pure functions for co-occurrence of request phrasing with artifact
references, and for detecting async work promises in direct replies.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator

from mltgnt._punctuation import (
    is_close_bracket,
    is_comma,
    is_full_stop,
    is_open_bracket,
)
from mltgnt.config.language import LanguagePack, get_language_pack

_ARTIFACT_EXTS = ("md", "txt", "docx", "xlsx", "pptx", "pdf", "csv", "tsv")
_EXT_ALT = "|".join(_ARTIFACT_EXTS)

_URL_TRAILING_ASCII = ".,;:"

_URL_RE = re.compile(r"https?://[^\s<>\[\]()]+")
_FILE_RE = re.compile(
    rf"(?:[^\s/]+/)*[^\s/]+\.(?:{_EXT_ALT})",
    re.IGNORECASE,
)


def _strip_url_trailing(value: str) -> str:
    end = len(value)
    while end > 0 and (
        value[end - 1] in _URL_TRAILING_ASCII
        or is_comma(value[end - 1])
        or is_full_stop(value[end - 1])
    ):
        end -= 1
    return value[:end]


def _iter_urls(text: str) -> Iterator[tuple[int, int, str]]:
    pos = 0
    while True:
        m = _URL_RE.search(text, pos)
        if m is None:
            return
        raw = m.group(0)
        cut_len = next(
            (
                i
                for i, ch in enumerate(raw)
                if not ch.isascii() and (is_open_bracket(ch) or is_close_bracket(ch))
            ),
            len(raw),
        )
        cut = raw[:cut_len]
        if cut_len <= raw.index("://") + 3:
            pos = m.start() + 1
            continue
        end = m.start() + cut_len
        yield m.start(), end, _strip_url_trailing(cut)
        pos = end


def extract_artifact_references(text: str) -> tuple[str, ...]:
    """Return URL and artifact file refs in order, without duplicates."""
    if not text:
        return ()

    spans: list[tuple[int, int, str]] = list(_iter_urls(text))

    url_ranges = [(s, e) for s, e, _ in spans]
    for m in _FILE_RE.finditer(text):
        start, end = m.start(), m.end()
        if any(us <= start < ue or us < end <= ue for us, ue in url_ranges):
            continue
        spans.append((start, end, m.group(0)))

    spans.sort(key=lambda t: t[0])
    seen: set[str] = set()
    out: list[str] = []
    for _, _, value in spans:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return tuple(out)


def has_work_request(text: str, pack: LanguagePack | None = None) -> bool:
    """Whether text contains request phrasing (co-occurrence is caller's job).

    ``pack`` defaults to the current language pack (``EN`` unless set).
    """
    if not text:
        return False
    markers = (pack or get_language_pack()).work_request_markers
    return any(marker in text for marker in markers)


def is_create_request(text: str, pack: LanguagePack | None = None) -> bool:
    """Whether text contains create-request phrasing (after NFKC normalize).

    ``pack`` defaults to the current language pack (``EN`` unless set).
    """
    if not text:
        return False
    normalized = unicodedata.normalize("NFKC", text)
    markers = (pack or get_language_pack()).create_request_markers
    return any(marker in normalized for marker in markers)


def should_force_delegate(text: str) -> bool:
    """True when request phrasing co-occurs with an artifact reference."""
    return has_work_request(text) and bool(extract_artifact_references(text))


should_preempt_delegate = should_force_delegate


def match_deferred_promise(reply: str, pack: LanguagePack | None = None) -> str | None:
    """Return the matched async-work-promise substring, or None.

    ``pack`` defaults to the current language pack (``EN`` unless set).
    """
    if not reply or not reply.strip():
        return None
    normalized = unicodedata.normalize("NFKC", reply)
    patterns = (pack or get_language_pack()).deferred_patterns
    for pat in patterns:
        m = pat.search(normalized)
        if m is not None:
            return m.group(0)
    return None

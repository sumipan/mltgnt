"""Cancel a conversation's jobs from the thread.

Cancel words are ``LanguagePack.cancel_words``; stopping a job is the host's
``cancel_job`` (e.g. a DAG cancel), replying about the outcome is the caller's.
"""

from __future__ import annotations

from mltgnt.config.language import LanguagePack, get_language_pack

__all__: list[str] = []


def is_cancel_request(text: str, language: LanguagePack | None = None) -> bool:
    """True when ``text`` equals or starts with a cancel word (case-insensitive)."""
    if language is None:
        language = get_language_pack()
    stripped = (text or "").strip().casefold()
    if not stripped:
        return False
    return any(stripped.startswith(word.casefold()) for word in language.cancel_words if word)

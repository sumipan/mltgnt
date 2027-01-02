"""mltgnt.config.language — language-pack dataclass for locale-specific vocabulary."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "LanguagePack",
    "get_language_pack",
    "set_language_pack",
    "is_cancel_request",
    "has_cancel_word",
    "is_approval",
    "mentions_word",
]


@dataclass(frozen=True)
class LanguagePack:
    """Locale-specific vocabulary injected into processing functions.

    Locale-specific strings are collected here so callers can substitute a
    different locale by passing a custom pack or calling set_language_pack.
    None-default arguments on each consuming function fall back to
    get_language_pack() (EN by default).
    """

    work_request_markers: tuple[str, ...]
    create_request_markers: tuple[str, ...]
    deferred_patterns: tuple[re.Pattern[str], ...]
    compress_prompt_template: str
    v21_required_sections: tuple[str, ...]
    v21_example_section: str
    meta_header_needles: tuple[str, ...]
    dedupe_opener_re: re.Pattern[str]
    persona_cut_re: re.Pattern[str]
    # Persona stems to exclude from listing by default (e.g. sample/template files)
    exclude_stems: frozenset[str]
    persona_end_re: re.Pattern[str] = re.compile(r"\n-{3,}\s*\n\s*\(end\)")
    cancel_words: frozenset[str] = frozenset({"cancel", "stop"})
    composite_header: str = (
        "The following messages arrived after your previous reply. "
        "Take them into account in this reply."
    )
    composite_cancel_suffix: str = (
        "Note: a stop request is included. Stop the current work and report that you stopped."
    )
    # Media-layer vocabulary (mltgnt.media)
    approval_words: frozenset[str] = frozenset({"OK", "ok", "yes", "approve"})
    # Status value (mltgnt.interfaces.media.Status) -> display label
    status_labels: dict[str, str] = field(
        hash=False,
        default_factory=lambda: {
            "received": "Received",
            "working": "Working",
            "done": "Done",
            "failed": "Failed",
            "cancelled": "Cancelled",
        }
    )
    enqueue_failed_text: str = "Failed to enqueue the request. Please try again later."
    progress_line_pattern: re.Pattern[str] = re.compile(r"^\s*\[progress\]:?\s*(?P<text>.+)$", re.MULTILINE)
    # Memory-tool trigger words (mltgnt.memory.tools); empty by default, injected by callers
    remember_trigger_words: frozenset[str] = frozenset()
    forget_trigger_words: frozenset[str] = frozenset()
    memory_core_heading: str = "## Memory (core)"
    memory_thread_tail_heading: str = "## Recent turns in this thread"
    memory_recent_heading: str = "## Recent conversations (other threads)"
    # Localized legacy persona headings -> canonical English names; empty by default
    persona_section_aliases: dict[str, str] = field(hash=False, default_factory=dict)
    # Compaction Phase 1 meta lines to drop, in addition to the English ones
    phase1_meta_prefixes: tuple[str, ...] = ()
    phase1_meta_markers: tuple[str, ...] = ()
    patrol_approval_hint: str = (
        'Reply "OK {approval_id}" in this thread to run this, '
        'or "cancel {approval_id}" to skip it.'
    )
    patrol_ask_text: str = "Run {declaration} [{approval_id}]?"
    patrol_ask_approve_label: str = "Run"
    chat_approval_heading: str = "Waiting for your approval:"
    chat_approval_action_line: str = "- {declaration}"
    chat_approval_action_payload_line: str = "- {declaration}: {payload}"
    chat_approval_approve_label: str = "Run"
    chat_approval_unsupported_line: str = (
        "Not run: this medium cannot take reactions, "
        "so these actions could not be approved: {declarations}"
    )
    chat_approval_done_line: str = "{declaration}: done"
    chat_approval_failed_line: str = "{declaration}: failed ({detail})"
    chat_approval_missing_line: str = (
        "{declaration}: not run, the skill {skill} or this declaration no longer exists."
    )
    chat_approval_changed_line: str = (
        "{declaration}: not run, the declaration changed after the question was asked."
    )
    chat_approval_follow_up_text: str = (
        "[approval result] A person approved these actions and they ran:\n"
        "{results}\nTell the person what was done and continue."
    )
    chat_approval_follow_up_line: str = "- {declaration}: {result}"
    chat_approval_unreadable_text: str = (
        "Not run: the stored approval for this question could not be read."
    )
    chat_approval_interrupted_line: str = (
        "{declaration}: stopped by a restart while running; it may or may not have run."
    )
    chat_approval_resume_expired_line: str = (
        "Not run: the run stopped and the question expired before it could go on. "
        "These actions did not run: {declarations}"
    )
    turn_interrupted_text: str = (
        "This reply was interrupted by a restart. Please send your message again."
    )
    ask_option_line: str = ":{stamp}: {label}"
    ask_cancel_label: str = "Cancel"
    ask_answered_line: str = "Chosen: {label}"
    ask_expired_line: str = "Expired with no answer."
    ask_unsupported_text: str = (
        "This medium cannot take reactions, so this question was withdrawn."
    )
    attachments_heading: str = "Attachments sent with this message:"
    attachment_line: str = "- {name}: {uri}"
    attachment_unreadable_line: str = "- {name}: could not be read"


_EN_WORK_REQUEST_MARKERS: tuple[str, ...] = (
    "please",
    "could you",
    "can you",
    "fix",
    "update",
    "create",
    "make",
    "write",
    "brush up",
)

_EN_CREATE_REQUEST_MARKERS: tuple[str, ...] = (
    "create",
    "make a new",
    "new file",
    "write a new",
)

_EN_DEFERRED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"will do (it )?later", re.IGNORECASE),
    re.compile(r"\bhold on\b", re.IGNORECASE),
    re.compile(r"\blater\b", re.IGNORECASE),
    re.compile(r"\bI'll (get|work) on it\b", re.IGNORECASE),
    re.compile(r"\basked [^\s]{1,24} to\b", re.IGNORECASE),
)

_EN_COMPRESS_PROMPT_TEMPLATE = (
    "Generate a v2.1 light block from the persona's heavy block below.\n\n"
    "## Output format\n\n"
    "1. Lead sentence (summarize the essence of the persona in 1-2 sentences)\n"
    "2. Required subsections (bold headings):\n"
    "   - **Tone** - characteristics of how they speak\n"
    "   - **Values** - what they care about\n"
    "   - **Positive reactions** - when they are pleased\n"
    "   - **Friction** - when they are bothered\n"
    "3. Recommended (optional):\n"
    "   - **Examples** - 1-3 examples as block quotes (> )\n\n"
    "## Constraints\n"
    "- At most 1500 characters (strict)\n"
    "- Use the bold heading names above exactly as written\n"
    "- If examples are included, always format them as block quotes\n\n"
    "## Heavy block:\n"
    "{heavy_text}"
)

_EN_V21_REQUIRED_SECTIONS: tuple[str, ...] = (
    "**Tone**",
    "**Values**",
    "**Positive reactions**",
    "**Friction**",
)

_EN_META_HEADER_NEEDLES: tuple[str, ...] = (
    "response (stdout)",
    "'s response",
)

EN = LanguagePack(
    work_request_markers=_EN_WORK_REQUEST_MARKERS,
    create_request_markers=_EN_CREATE_REQUEST_MARKERS,
    deferred_patterns=_EN_DEFERRED_PATTERNS,
    compress_prompt_template=_EN_COMPRESS_PROMPT_TEMPLATE,
    v21_required_sections=_EN_V21_REQUIRED_SECTIONS,
    v21_example_section="**Examples**",
    meta_header_needles=_EN_META_HEADER_NEEDLES,
    dedupe_opener_re=re.compile(r"^This week's plan \([^)]{1,80}\)[,:]", re.MULTILINE),
    persona_cut_re=re.compile(r"\n\n\S+ tone body:"),
    exclude_stems=frozenset({"sample"}),
    persona_end_re=re.compile(r"\n-{3,}\s*\n\s*\(end\)"),
    cancel_words=frozenset({"cancel", "stop"}),
    composite_header=(
        "The following messages arrived after your previous reply. "
        "Take them into account in this reply."
    ),
    composite_cancel_suffix=(
        "Note: a stop request is included. Stop the current work and report that you stopped."
    ),
    approval_words=frozenset({"OK", "ok", "yes", "approve"}),
    status_labels={
        "received": "Received",
        "working": "Working",
        "done": "Done",
        "failed": "Failed",
        "cancelled": "Cancelled",
    },
    enqueue_failed_text="Failed to enqueue the request. Please try again later.",
    progress_line_pattern=re.compile(r"^\s*\[progress\]:?\s*(?P<text>.+)$", re.MULTILINE),
    remember_trigger_words=frozenset(),
    forget_trigger_words=frozenset(),
    persona_section_aliases={},
    phase1_meta_prefixes=(),
    phase1_meta_markers=(),
    patrol_approval_hint=(
        'Reply "OK {approval_id}" in this thread to run this, '
        'or "cancel {approval_id}" to skip it.'
    ),
)

_current: LanguagePack = EN


def _normalize(text: str) -> str:
    """Casefold and turn punctuation / symbols (emoji included) into spaces."""
    out: list[str] = []
    for ch in (text or "").casefold():
        cat = unicodedata.category(ch)
        out.append(
            " " if cat.startswith(("P", "Z")) or cat in ("Sm", "Sc", "Sk", "So") else ch
        )
    return " ".join("".join(out).split())


def _word_pattern(word: str) -> re.Pattern[str] | None:
    w = _normalize(word)
    if not w:
        return None
    return re.compile(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])")


def _contains_word(normalized: str, words: Iterable[str]) -> bool:
    for word in words:
        pat = _word_pattern(word)
        if pat is not None and pat.search(normalized):
            return True
    return False


def mentions_word(text: str, word: str) -> bool:
    """True when ``text`` contains ``word`` as a word (case-insensitive)."""
    return _contains_word(_normalize(text), (word,))


def has_cancel_word(text: str, language: LanguagePack | None = None) -> bool:
    """True when ``text`` contains a cancel word anywhere in normalized text.

    Use :func:`is_cancel_request` to tell whether a reply declines a proposal
    or asks to stop work in progress.
    """
    if language is None:
        language = get_language_pack()
    normalized = _normalize(text)
    return _contains_word(normalized, language.cancel_words)


def is_cancel_request(text: str, language: LanguagePack | None = None) -> bool:
    """True when ``text`` asks to stop work or declines a proposal.

    Used for in-flight work cancellation and for patrol proposal rejection.
    Matching is at the start of normalized text, with the same word boundaries as
    :func:`has_cancel_word`.
    """
    if language is None:
        language = get_language_pack()
    normalized = _normalize(text)
    if not normalized:
        return False
    for word in language.cancel_words:
        if not word:
            continue
        pat = _word_pattern(word)
        if pat is not None and pat.match(normalized):
            return True
    return False


_QUESTION_MARKS = ("?", "\uff1f", "\u00bf", "\u061f")


def is_approval(text: str, language: LanguagePack | None = None) -> bool:
    """True when ``text`` consists of approval words only.

    False when the raw text contains a question mark (ASCII, fullwidth,
    inverted or Arabic) or a cancel word. Otherwise the text is normalized, every match of
    every approval word is removed, and the result is true only when at least
    one approval word matched and nothing but whitespace is left. So "OK" and
    "yes 👍" approve; "not ok", "is this ok?" and "ok?" do not.
    """
    if language is None:
        language = get_language_pack()
    if any(q in (text or "") for q in _QUESTION_MARKS):
        return False
    if has_cancel_word(text, language):
        return False
    rest = _normalize(text)
    matched = False
    for word in sorted(language.approval_words, key=len, reverse=True):
        pat = _word_pattern(word)
        if pat is None:
            continue
        rest, n = pat.subn(" ", rest)
        if n:
            matched = True
    return matched and not rest.strip()


def get_language_pack() -> LanguagePack:
    """Return the current language pack (EN until set_language_pack is called)."""
    return _current


def set_language_pack(pack: LanguagePack) -> None:
    """Replace the current language pack. Raises TypeError for non-LanguagePack values."""
    global _current
    if not isinstance(pack, LanguagePack):
        raise TypeError(f"pack must be a LanguagePack, got {type(pack).__name__}")
    _current = pack

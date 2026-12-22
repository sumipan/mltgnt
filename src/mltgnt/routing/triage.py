"""mltgnt.routing.triage

Slack triage preprocessing utilities.
Moved from persona/triage.py (Issue #911).
"""

from __future__ import annotations

import logging
import re

from mltgnt.config.language import LanguagePack, get_language_pack

TRIAGE_PROFILE_MAX_CHARS = 6000


def extract_triage_section(markdown: str, *, pack: LanguagePack | None = None) -> str | None:
    """Return the triage section body from persona Markdown, or None.

    Prefer v2 ``## Light``; fall back to v1 ``## Triage``. Legacy localized
    headings from ``LanguagePack.persona_section_aliases`` remain readable for
    existing persona files.
    """
    m = re.search(r"^##\s+Light\s*$", markdown, re.MULTILINE)
    if not m:
        m = re.search(r"^##\s+Triage\s*$", markdown, re.MULTILINE)
    if not m:
        aliases = (pack or get_language_pack()).persona_section_aliases
        legacy = [k for canonical in ("Light", "Triage") for k, v in aliases.items() if v == canonical]
        for heading in legacy:
            m = re.search(rf"^##\s+{re.escape(heading)}\s*$", markdown, re.MULTILINE)
            if m:
                break
    if not m:
        return None
    after = markdown[m.end() :].lstrip("\n")
    m2 = re.search(r"^##\s+", after, re.MULTILINE)
    if m2:
        body = after[: m2.start()].rstrip()
    else:
        body = after.rstrip()
    return body if body else None


def prepare_profile_for_triage(profile_content: str | None, logger) -> str | None:
    """Shorten a persona profile for triage."""
    if not profile_content or not profile_content.strip():
        return None
    raw = profile_content.strip()
    section = extract_triage_section(raw)
    if section and section.strip():
        text = section.strip()
        source = "triage_section"
    else:
        text = raw
        source = "full_persona"
    orig_len = len(text)
    truncated = 0
    if len(text) > TRIAGE_PROFILE_MAX_CHARS:
        text = (
            text[:TRIAGE_PROFILE_MAX_CHARS].rstrip() + "\n…(truncated. Place a summary under `## Triage` for stability)"
        )
        truncated = 1
    profile_level = logging.WARNING if truncated else logging.DEBUG
    logger.log(
        profile_level,
        "[slack-triage] triage_profile source=%s original_chars=%d embedded_chars=%d truncated=%d",
        source,
        orig_len,
        len(text),
        truncated,
    )
    return text

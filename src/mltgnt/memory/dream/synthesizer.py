"""mltgnt.memory.dream.synthesizer — synthesize DreamSummary via LLM."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from mltgnt.config.language import get_language_pack
from mltgnt.memory._format import MemoryEntry, assemble_entries_text
from mltgnt.memory.dream._format import DreamSection, DreamSummary

LlmCall = Callable[[str], str]

_DEFAULT_CATEGORIES = ("Behavior patterns", "Preferences and tendencies")

_SYNTH_PROMPT = """\
Read the following memory entries and summarize/synthesize per specified category.

Categories:
{categories}

Output format (strict):
Separate each category with a `## CategoryName` heading; write body text only.
No preamble, postscript, or metadata.

{existing_block}
[Memory entries]
{entries_text}
"""

_GLOBAL_SYNTH_PROMPT = """\
Below are memory summaries for multiple personas. Cross all personas and build a unified user profile.

Categories:
{categories}

Output format (strict):
Separate each category with a `## CategoryName` heading; write body text only.
Unify shared patterns across personas; note conflicting traits with context.
No preamble, postscript, or metadata.

{existing_block}{persona_blocks}"""

_SECTION_RE = re.compile(r"^##\s+(.+?)\s*\n(.*?)(?=^##\s+|\Z)", re.MULTILINE | re.DOTALL)

__all__ = [
    "Synthesizer",
]


class Synthesizer:
    @staticmethod
    def synthesize(
        entries: list[MemoryEntry],
        existing: DreamSummary | None,
        *,
        persona: str,
        llm_call: LlmCall,
        timezone: str,
        categories: tuple[str, ...] = _DEFAULT_CATEGORIES,
    ) -> DreamSummary:
        if not entries:
            raise ValueError("synthesize requires at least one memory entry")

        entries_text = assemble_entries_text(entries).strip()
        if existing and existing.sections:
            existing_lines = "\n".join(f"## {s.category}\n{s.content.strip()}" for s in existing.sections)
            existing_block = f"[Existing dream summary]\n{existing_lines}\n\n"
        else:
            existing_block = ""

        prompt = _SYNTH_PROMPT.format(
            categories="\n".join(f"- {c}" for c in categories),
            existing_block=existing_block,
            entries_text=entries_text,
        )
        raw = llm_call(prompt)
        parsed = _parse_sections(raw, source_entries=len(entries))
        merged = _merge_sections(existing, parsed)
        updated_at = datetime.now(ZoneInfo(timezone)).isoformat(timespec="seconds")
        return DreamSummary(persona=persona, sections=merged, updated_at=updated_at)


def _list_chat_persona_stems(
    chat_dir: Path,
    exclude_stems: frozenset[str] | None = None,
) -> list[str]:
    """Return stems from persona .md files under chat_dir (persona-layer independent)."""
    _exclude = get_language_pack().exclude_stems if exclude_stems is None else exclude_stems
    if not chat_dir.is_dir():
        return []
    stems: list[str] = []
    for path in chat_dir.iterdir():
        if not path.is_file() or path.suffix.lower() != ".md":
            continue
        if path.stem in _exclude:
            continue
        stems.append(path.stem)
    return sorted(stems)


def _parse_sections(raw: str, *, source_entries: int) -> list[DreamSection]:
    sections: list[DreamSection] = []
    for match in _SECTION_RE.finditer(raw.strip()):
        category = match.group(1).strip()
        content = match.group(2).strip()
        if category and content:
            sections.append(
                DreamSection(
                    category=category,
                    content=content,
                    source_entries=source_entries,
                )
            )
    if not sections:
        raise ValueError("LLM response contained no parseable dream sections")
    return sections


def _merge_sections(
    existing: DreamSummary | None,
    new_sections: list[DreamSection],
) -> list[DreamSection]:
    if existing is None:
        return list(new_sections)
    by_category = {s.category: s for s in existing.sections}
    for section in new_sections:
        by_category[section.category] = section
    return list(by_category.values())

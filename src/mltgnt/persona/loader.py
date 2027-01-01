"""mltgnt.persona.loader

Load and interpret agent files.

Only load() is public. Callers use mltgnt.persona.load_persona().
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import yaml

from mltgnt.config import DEFAULT_WEIGHT_MAP, PersonaConfig
from mltgnt.config.language import get_language_pack
from mltgnt.persona.schema import (
    PersonaFM,
    frontmatter_type_errors,
    parse_fm,
    unknown_frontmatter_keys,
    unknown_keys_hint,
)

PromptFilter = Callable[[str, dict[str, Any]], str]

_TZ = ZoneInfo("Asia/Tokyo")

logger = logging.getLogger(__name__)

_warned_unknown_sections: set[tuple[str, tuple[str, ...]]] = set()

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)^---\n?", re.DOTALL | re.MULTILINE)


def _read_persona_file(path: Path) -> tuple[dict[str, Any], str]:
    """Read a persona file; return (frontmatter mapping, body text).

    Raise PersonaValidationError (code PERSONA_INVALID, with hint) when the
    file is not UTF-8 text, has no frontmatter, has broken YAML, or the
    frontmatter is not a mapping.
    """
    from mltgnt.persona import PersonaValidationError

    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise PersonaValidationError(
            f"persona file is not UTF-8 text: {path}",
            hint="save the persona file as UTF-8",
        ) from e
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        raise PersonaValidationError(
            f"persona file has no YAML frontmatter: {path}",
            hint=(
                "start the file with a '---' line, persona: and "
                f"name: {path.stem}, then a closing '---' line"
            ),
        )
    try:
        parsed = yaml.safe_load(m.group(1))
    except yaml.YAMLError as e:
        raise PersonaValidationError(
            f"invalid YAML in persona frontmatter: {path}: {e}",
            hint="fix the YAML syntax at the position shown in the message",
        ) from e
    if not isinstance(parsed, dict):
        raise PersonaValidationError(
            f"persona frontmatter is not a mapping in {path}: got {type(parsed).__name__}",
            hint="write the frontmatter as key: value lines starting with persona:",
        )
    return parsed, raw[m.end():]


def _default_datetime_filter(accumulated: str, ctx: dict[str, Any]) -> str:
    now: datetime = ctx.get("now") or datetime.now(_TZ)
    return accumulated + f"Current datetime: {now.strftime('%Y-%m-%d %H:%M:%S')} (JST)\n\n"


# ---------------------------------------------------------------------------
# Persona object
# ---------------------------------------------------------------------------


@dataclass
class Persona:
    """Holds the contents of an agent file.

    Attributes:
        name:        Persona name (FM persona.name / file stem)
        fm:          Parsed PersonaFM
        sections:    Body section dictionary (for example, "Background" to text)
        body:        Full body without FM
        path:        Source file path
    """

    name: str
    fm: PersonaFM
    sections: dict[str, str]
    body: str
    path: Path
    weight_map: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_WEIGHT_MAP))
    _prompt_filters: list[tuple[str, PromptFilter]] = field(default_factory=list, init=False, repr=False)

    DEFAULT_OP_MODE: str = "critique"

    def __post_init__(self) -> None:
        self._prompt_filters = [("datetime", _default_datetime_filter)]

    def register_prompt_filter(self, name: str, fn: PromptFilter) -> None:
        self._prompt_filters = [(n, f) for n, f in self._prompt_filters if n != name]
        self._prompt_filters.append((name, fn))

    def format_prompt(
        self, instruction: str, *, weight: str = "heavy", light_only: bool = False
    ) -> str:
        ctx: dict[str, Any] = {"now": datetime.now(_TZ), "persona": self}
        prefix = ""
        for _, fn in self._prompt_filters:
            prefix = fn(prefix, ctx)

        def _weight_for(key: str) -> str | None:
            """Return section weight via weight_map prefix match. None if no match."""
            for wk, wv in self.weight_map.items():
                if key == wk or key.startswith(wk):
                    return wv
            return None

        light_text = self.sections.get("Light", "") if light_only else ""
        if light_only and not light_text.strip():
            logger.warning(
                "[persona] %r: persona_weight light requested but the persona "
                "has no Light section; using the default persona text",
                self.name,
            )
            light_only = False

        # Warn + fallback when sections are missing from weight_map
        unknown = [] if light_only else [k for k in self.sections if _weight_for(k) is None]
        if light_only:
            body_part = f"## Light\n\n{light_text}"
        elif unknown:
            key = (self.name, tuple(unknown))
            if key not in _warned_unknown_sections:
                logger.warning(
                    "[persona] %r: sections not in weight_map %s; "
                    "fix section names or add entries to weight_map",
                    self.name,
                    unknown,
                )
                _warned_unknown_sections.add(key)
            body_part = self.body
        else:
            selected = [f"## {key}\n\n{text}" for key, text in self.sections.items() if _weight_for(key) == weight]
            body_part = "\n\n".join(selected)

        return (
            "You are the following character; reply in their tone and personality.\n\n"
            f"{prefix}"
            f"{body_part}\n\n"
            "--- User instruction ---\n\n"
            f"{instruction}"
        )

    def extract_output_format(self, op_mode: str | None = None) -> str | None:
        """Return the H4 block for op_mode from the output-format section."""
        op_mode = op_mode or self.DEFAULT_OP_MODE
        section = self.sections.get("Output format")
        if section is None:
            return None
        blocks = re.split(r"^#### ", section, flags=re.MULTILINE)
        for block in blocks:
            if block.startswith(op_mode):
                text = block[len(op_mode) :].strip()
                return text if text else None
        return None


def load(path: Path, *, config: PersonaConfig | None = None) -> Persona:
    """Load a Persona from a file path.

    Raise PersonaNotFoundError (a FileNotFoundError) if the file is missing.
    Raise PersonaValidationError if YAML frontmatter parse fails.
    Raise PersonaValidationError (code ``PERSONA_UNKNOWN_KEY``) when the
    frontmatter contains unknown keys.
    """
    from mltgnt.persona import PersonaValidationError

    if not path.exists():
        from mltgnt.exceptions import PersonaNotFoundError
        from mltgnt.persona.registry import _not_found_hint

        raise PersonaNotFoundError(
            f"Persona file not found: {path}",
            hint=_not_found_hint(path.parent),
        )

    meta, content = _read_persona_file(path)
    if "persona" not in meta:
        raise PersonaValidationError(
            f"YAML frontmatter missing required key 'persona': {path}",
            hint=f"add persona: with name: {path.stem}",
        )

    body = content.strip()

    unknown = unknown_frontmatter_keys(meta)
    if unknown:
        raise PersonaValidationError(
            f"Unknown persona frontmatter key(s) in {path.name}: {', '.join(unknown)}",
            code="PERSONA_UNKNOWN_KEY",
            hint=unknown_keys_hint(unknown),
        )

    type_errors = frontmatter_type_errors(meta)
    if type_errors:
        raise PersonaValidationError(
            f"Invalid persona frontmatter value(s) in {path.name}: "
            + "; ".join(f"{e.path} must be {e.expected}, got {e.value!r}" for e in type_errors),
            code="PERSONA_INVALID",
            hint="; ".join(e.hint for e in type_errors),
        )

    fm = parse_fm(meta, file_stem=path.stem)

    aliases = config.section_aliases if config else get_language_pack().persona_section_aliases
    sections = _parse_sections(body, section_aliases=aliases)

    logger.debug(
        "[persona] loaded %r (sections: %s, fm_keys: %s)",
        fm.name,
        list(sections.keys()),
        [k for k in meta if meta[k] is not None],
    )

    wm = dict(config.weight_map) if config else dict(DEFAULT_WEIGHT_MAP)
    return Persona(
        name=fm.name or path.stem,
        fm=fm,
        sections=sections,
        body=body,
        path=path,
        weight_map=wm,
    )


_H2_EXPAND_KEYS: tuple[str, ...] = ("Heavy", "Reference")


def _expand_h3_sections(
    section_text: str,
    *,
    section_aliases: dict[str, str] | None = None,
) -> dict[str, str]:
    """Split into a flat dict by H3 (###) subsections.

    First line of each block is the heading name; the rest is body.
    Ignore pre-H3 content before the first H3 (discard if empty).
    """
    result: dict[str, str] = {}
    aliases = get_language_pack().persona_section_aliases if section_aliases is None else section_aliases
    parts = re.split(r"^###\s+", section_text, flags=re.MULTILINE)
    for part in parts:
        if not part.strip():
            continue
        lines = part.split("\n", 1)
        raw_key = lines[0].strip()
        key = aliases.get(raw_key, raw_key)
        body = lines[1].strip() if len(lines) > 1 else ""
        if key:
            result[key] = body
    return result


_LENTICULAR_OPEN = 0x3010
_LENTICULAR_CLOSE = 0x3011


def _strip_lenticular_annotations(title: str) -> str:
    """Remove bracketed annotations, with the whitespace run just before each."""
    parts: list[str] = []
    pos = 0
    n = len(title)
    while pos < n:
        i = next((x for x in range(pos, n) if ord(title[x]) == _LENTICULAR_OPEN), -1)
        if i == -1:
            break
        j = next((x for x in range(i + 1, n) if ord(title[x]) == _LENTICULAR_CLOSE), -1)
        if j == -1:
            break
        k = i
        while k > pos and title[k - 1].isspace():
            k -= 1
        parts.append(title[pos:k])
        pos = j + 1
    parts.append(title[pos:])
    return "".join(parts)


def _parse_sections(
    body: str,
    *,
    section_aliases: dict[str, str] | None = None,
) -> dict[str, str]:
    """Split body into sections by ## headings.

    Heading lines themselves are not included in section bodies.
    For numbered headings like "## 1. Background", remove the number prefix.
    Exclude sections starting with "## 0. ..." (§0).

    In v2, further expand ``## Heavy`` and ``## Reference`` by H3 (###)
    into a flat dict keyed by H3 heading names.
    """
    sections: dict[str, str] = {}
    current_key: str | None = None
    current_lines: list[str] = []
    skip_current: bool = False
    aliases = get_language_pack().persona_section_aliases if section_aliases is None else section_aliases

    for line in body.splitlines():
        m = re.match(r"^##\s+(\d+\.\s+)?(.+)", line)
        if m:
            if current_key is not None and not skip_current:
                sections[current_key] = "\n".join(current_lines).strip()
            num_prefix = m.group(1) or ""
            raw_title = m.group(2).strip()
            # Exclude §0
            if num_prefix.strip() == "0.":
                skip_current = True
                current_key = None
                current_lines = []
                continue
            skip_current = False
            # Strip full-width bracket annotations used by legacy files.
            raw_title = _strip_lenticular_annotations(raw_title).strip()
            current_key = aliases.get(raw_title, raw_title)
            current_lines = []
        else:
            if not skip_current:
                current_lines.append(line)

    if current_key is not None and not skip_current:
        sections[current_key] = "\n".join(current_lines).strip()

    # Expand the v2 container sections via H3 into a flat dictionary.
    for h2_key in _H2_EXPAND_KEYS:
        if h2_key in sections:
            h3_sections = _expand_h3_sections(
                sections.pop(h2_key),
                section_aliases=aliases,
            )
            sections.update(h3_sections)

    return sections

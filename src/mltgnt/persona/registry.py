"""mltgnt.persona.registry

List personas in a directory and resolve names (including aliases).

- Return only leaf files (`<persona_dir>/<name>.md`)
- Exclude subdirectories (`<persona_dir>/<name>/`)
- sample persona stem (CJK via escapes) is excluded via EXCLUDE_STEMS
"""

from __future__ import annotations

import logging
from pathlib import Path

from mltgnt.config.language import get_language_pack
from mltgnt.exceptions import PersonaNotFoundError

logger = logging.getLogger(__name__)

EXCLUDE_STEMS: frozenset[str] = frozenset()


def resolve(name: str, persona_dir: Path) -> Path:
    """Accept a persona name or file path; return an absolute path.

    - Absolute paths or strings ending in `.md` become Path as-is
    - Otherwise complete to `<persona_dir>/<name>.md`
    - Does not resolve aliases (use resolve_with_alias for that)
    """
    p = Path(name)
    if p.is_absolute():
        return p
    if name.endswith(".md"):
        return (persona_dir / p).resolve()
    return persona_dir / f"{name}.md"


def _not_found_hint(persona_dir: Path) -> str:
    """Hint listing the persona names available in ``persona_dir``."""
    names = list_personas(persona_dir)
    if not names:
        return f"{persona_dir} holds no persona files"
    return f"available personas: {', '.join(names)}"


def resolve_with_alias(
    name: str,
    persona_dir: Path,
    exclude_stems: frozenset[str] | None = None,
) -> Path:
    """Resolve a persona file path by name or alias.

    1. Return `<persona_dir>/<name>.md` if it exists
    2. Otherwise scan all persona aliases for a match. Files that cannot be
       read (OSError) or parsed (PersonaValidationError) are skipped with a
       warning on logger ``mltgnt.persona.registry``; step 1 does not read
       the file, so loading a broken persona by its own name still raises

    Args:
        exclude_stems: Stems to skip. When None falls back to the current pack's
            exclude_stems (get_language_pack(), EN by default).

    Raises:
        PersonaNotFoundError: When neither name nor alias matches, or
            persona_dir does not exist (a FileNotFoundError subclass)
    """
    _exclude = get_language_pack().exclude_stems if exclude_stems is None else exclude_stems
    # Direct name lookup first
    direct = resolve(name, persona_dir)
    if direct.exists():
        return direct

    if not persona_dir.is_dir():
        raise PersonaNotFoundError(
            f"Persona directory not found: {persona_dir}",
            hint=f"persona directory {persona_dir} does not exist; pass an existing directory as persona_dir",
        )

    # Alias scan (read frontmatter of all files)
    from mltgnt.persona import PersonaValidationError
    from mltgnt.persona.loader import _read_persona_file

    for p in sorted(persona_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() != ".md":
            continue
        if p.stem in _exclude:
            continue
        try:
            meta, _ = _read_persona_file(p)
            persona_ns = meta.get("persona") or {}
            if not isinstance(persona_ns, dict):
                continue
            aliases_raw = persona_ns.get("aliases") or []
            aliases = list(aliases_raw) if isinstance(aliases_raw, list) else []
            if name in aliases:
                return p
        except (PersonaValidationError, OSError) as e:
            hint = getattr(e, "hint", None) or type(e).__name__
            logger.warning(
                "persona alias lookup skipped %s: %s (%s); "
                "its aliases are ignored until the file is fixed or removed",
                p,
                e,
                hint,
            )
            continue

    raise PersonaNotFoundError(
        f"Persona '{name}' not found (name/alias mismatch): {persona_dir}",
        hint=_not_found_hint(persona_dir),
    )


def list_personas(
    persona_dir: Path,
    exclude_stems: frozenset[str] | None = None,
) -> list[str]:
    """Return valid persona name stems.

    - Only `<persona_dir>/*.md` (exclude files in subdirs)
    - Exclude stems in exclude_stems (defaults to the current pack's
      exclude_stems — get_language_pack(), EN by default — when None)
    - Return sorted by name
    """
    _exclude = get_language_pack().exclude_stems if exclude_stems is None else exclude_stems
    if not persona_dir.is_dir():
        return []

    stems: list[str] = []
    for p in persona_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() != ".md":
            continue
        if p.stem in _exclude:
            continue
        stems.append(p.stem)

    return sorted(stems)

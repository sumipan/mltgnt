"""mltgnt.persona.schema

Schema definition and validation for persona frontmatter.

FM structure:
    spec_version: str  # optional. Persona schema version (e.g. "2.2.0")

    persona:
      name: str          # required. Must match file stem
      aliases: list[str] # optional
      description: str   # optional

    ops:
      slack:
        username: str
        icon_emoji: str
        icon_url: str
      engine: str
      model: str
      skills: list[str]  # optional. Absent = all skills; [] = no skills
      phrases: dict
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mltgnt.config.language import get_language_pack
from mltgnt.env import read_env
from mltgnt.exceptions import EngineConfigError

# ---------------------------------------------------------------------------
# Known allowed keys
# ---------------------------------------------------------------------------

_KNOWN_PERSONA_KEYS: frozenset[str] = frozenset({"name", "aliases", "description"})

_KNOWN_TOP_KEYS: frozenset[str] = frozenset({"persona", "ops", "spec_version"})

_KNOWN_OPS_KEYS: frozenset[str] = frozenset({"slack", "engine", "model", "skills", "phrases"})

_KNOWN_OPS_SLACK_KEYS: frozenset[str] = frozenset(
    {"username", "icon_emoji", "icon_url", "channel", "secondary_channels", "nickname"}
)

# Required sections (## <name> must exist in the body)
REQUIRED_SECTIONS: tuple[str, ...] = (
    "Background",
    "Values",
    "Reaction patterns",
    "Tone",
    "Output format",
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PersonaFM:
    """Holds parsed frontmatter."""

    name: str
    aliases: list[str] = field(default_factory=list)
    description: str = ""
    spec_version: str | None = None

    # ops namespace
    engine: str = ""
    model: str = ""
    skills: list[str] | None = None
    slack_username: str | None = None
    slack_icon_emoji: str | None = None
    slack_icon_url: str | None = None
    slack_channel: str | None = None
    slack_secondary_channels: list[str] = field(default_factory=list)
    slack_nickname: str | None = None

    # Unknown keys (kept for validation)
    unknown_keys: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Parse functions
# ---------------------------------------------------------------------------


_FM_FIELD_TYPES: dict[str, tuple[str, str]] = {
    "spec_version": ("str", '"1"'),
    "persona": ("mapping", "{name: guide}"),
    **{
        f"persona.{k}": v
        for k, v in {
            "name": ("str", "guide"),
            "aliases": ("str_list", "[navigator]"),
            "description": ("str", "Helps users find their way."),
        }.items()
        if k in _KNOWN_PERSONA_KEYS
    },
    "ops": ("mapping", "{engine: claude}"),
    "ops.slack": ("mapping", "{username: Guide}"),
    **{
        f"ops.slack.{k}": v
        for k, v in {
            "username": ("str", "Guide"),
            "icon_emoji": ("str", ":compass:"),
            "icon_url": ("str", "https://example.com/guide.png"),
            "channel": ("str", "C0123456789"),
            "secondary_channels": ("str_list", "[C0987654321]"),
            "nickname": ("str", "guide"),
        }.items()
        if k in _KNOWN_OPS_SLACK_KEYS
    },
    "ops.engine": ("str", "claude"),
    "ops.model": ("str", "sonnet"),
    "ops.skills": ("str_list", "[search]"),
    "ops.phrases": ("mapping", "{greeting: [Hello]}"),
}

_KIND_WORDS = {"str": "a string", "str_list": "a list of strings", "mapping": "a mapping"}


@dataclass(frozen=True)
class FrontmatterTypeError:
    """One frontmatter value with the wrong type."""

    path: str
    expected: str
    value: Any
    hint: str


def unknown_frontmatter_keys(meta: dict[Any, Any]) -> list[str]:
    """Return dotted names of unknown keys (non-string keys are rendered with str())."""
    unknown: list[str] = []
    persona_ns = meta.get("persona")
    if isinstance(persona_ns, dict):
        for k in persona_ns:
            if k not in _KNOWN_PERSONA_KEYS:
                unknown.append(f"persona.{k}")
    ops_ns = meta.get("ops")
    if isinstance(ops_ns, dict):
        slack_ops = ops_ns.get("slack")
        if isinstance(slack_ops, dict):
            for k in slack_ops:
                if k not in _KNOWN_OPS_SLACK_KEYS:
                    unknown.append(f"ops.slack.{k}")
        for k in ops_ns:
            if k not in _KNOWN_OPS_KEYS:
                unknown.append(f"ops.{k}")
    for k in meta:
        if k not in _KNOWN_TOP_KEYS:
            unknown.append(str(k))
    return unknown


def _kind_ok(kind: str, value: Any) -> bool:
    if kind == "str":
        return type(value) is str
    if kind == "mapping":
        return type(value) is dict
    return type(value) is list and all(type(x) is str for x in value)


def frontmatter_type_errors(meta: dict[str, Any]) -> list[FrontmatterTypeError]:
    """Check value types against the persona frontmatter schema (None is never valid)."""
    errors: list[FrontmatterTypeError] = []
    bad: set[str] = set()
    for path, (kind, example) in _FM_FIELD_TYPES.items():
        parts = path.split(".")
        node: Any = meta
        present = True
        for i, part in enumerate(parts):
            parent = ".".join(parts[:i])
            if i > 0 and (parent in bad or type(node) is not dict):
                present = False
                break
            if part not in node:
                present = False
                break
            node = node[part]
        if not present:
            continue
        if _kind_ok(kind, node):
            continue
        bad.add(path)
        hint = f"use {path}: {example}"
        if node is None:
            hint += " or remove the key to use the default"
        if kind == "str_list" and type(node) is list:
            for i, item in enumerate(node):
                if type(item) is not str:
                    errors.append(
                        FrontmatterTypeError(f"{path}[{i}]", "a string", item, hint)
                    )
            continue
        errors.append(FrontmatterTypeError(path, _KIND_WORDS[kind], node, hint))
    return errors


def parse_fm(meta: dict[str, Any], file_stem: str = "") -> PersonaFM:
    """Build PersonaFM from a frontmatter dict whose value types were checked."""
    spec_version = _str_or_none(meta.get("spec_version"))

    persona_ns = meta.get("persona")
    persona_ns = persona_ns if isinstance(persona_ns, dict) else {}
    name = _str_or_none(persona_ns.get("name")) or file_stem
    aliases = list(persona_ns.get("aliases") or [])
    description = _str_or_none(persona_ns.get("description")) or ""

    ops_ns = meta.get("ops")
    ops_ns = ops_ns if isinstance(ops_ns, dict) else {}
    engine = _str_or_none(ops_ns.get("engine")) or ""
    model = _str_or_none(ops_ns.get("model")) or ""
    raw_skills = ops_ns.get("skills")
    skills = list(raw_skills) if isinstance(raw_skills, list) else None
    slack_ops = ops_ns.get("slack")
    slack_ops = slack_ops if isinstance(slack_ops, dict) else {}
    slack_username = _str_or_none(slack_ops.get("username"))
    slack_icon_emoji = _str_or_none(slack_ops.get("icon_emoji"))
    slack_icon_url = _str_or_none(slack_ops.get("icon_url"))
    slack_channel = _str_or_none(slack_ops.get("channel"))
    slack_secondary_channels = list(slack_ops.get("secondary_channels") or [])
    slack_nickname = _str_or_none(slack_ops.get("nickname"))
    unknown = unknown_frontmatter_keys(meta)

    if not name:
        name = file_stem

    return PersonaFM(
        name=name,
        aliases=aliases,
        description=description,
        spec_version=spec_version,
        engine=engine,
        model=model,
        skills=skills,
        slack_username=slack_username,
        slack_icon_emoji=slack_icon_emoji,
        slack_icon_url=slack_icon_url,
        slack_channel=slack_channel,
        slack_secondary_channels=slack_secondary_channels,
        slack_nickname=slack_nickname,
        unknown_keys=unknown,
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@dataclass
class ValidationResult:
    ok: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def unknown_keys_hint(unknown_keys: list[str]) -> str:
    """Build a hint listing allowed keys for namespaces that had unknown keys."""
    sections_needed: set[str] = set()
    for key in unknown_keys:
        if key.startswith("ops.slack."):
            sections_needed.add("ops.slack")
        elif key.startswith("ops."):
            sections_needed.add("ops")
        elif key.startswith("persona."):
            sections_needed.add("persona")
        else:
            sections_needed.add("top-level")

    parts: list[str] = []
    for section in ("top-level", "persona", "ops", "ops.slack"):
        if section not in sections_needed:
            continue
        if section == "top-level":
            allowed = sorted(_KNOWN_TOP_KEYS)
        elif section == "persona":
            allowed = sorted(_KNOWN_PERSONA_KEYS)
        elif section == "ops":
            allowed = sorted(_KNOWN_OPS_KEYS)
        else:
            allowed = sorted(_KNOWN_OPS_SLACK_KEYS)
        parts.append(f"Allowed: {section}: {', '.join(allowed)}")
    return "; ".join(parts)


def validate_sections(body: str, fm: PersonaFM) -> ValidationResult:
    """Check that the body contains required sections."""
    warns: list[str] = []
    errors: list[str] = []

    for sec in REQUIRED_SECTIONS:
        aliases = [
            alias
            for alias, canonical in get_language_pack().persona_section_aliases.items()
            if canonical == sec
        ]
        candidates = (sec, *aliases)
        # Allow both numbered and unnumbered canonical or legacy headings.
        import re

        if not any(
            re.search(rf"^##\s+(?:\d+\.\s+)?{re.escape(candidate)}(?:\s|$)", body, re.MULTILINE)
            for candidate in candidates
        ):
            warns.append(f'Required section "{sec}" not found')

    return ValidationResult(ok=len(errors) == 0, warnings=warns, errors=errors)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _str_or_none(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    return s if s else None


# ---------------------------------------------------------------------------
# Engine / command builders
# ---------------------------------------------------------------------------

VALID_ENGINES: frozenset[str] = frozenset({"claude", "cursor", "codex"})

SYSTEM_DEFAULT_ENGINE: str = "claude"
SYSTEM_DEFAULT_MODEL: str = ""

_DEFAULT_ENGINE_ENV: str = "MLTGNT_DEFAULT_ENGINE"


def system_default_engine() -> str:
    """Return the host-wide default engine (always SYSTEM_DEFAULT_ENGINE).

    MLTGNT_DEFAULT_ENGINE is no longer read as a setting. If it is set to a
    non-blank value, raise EngineConfigError (code ENV_REMOVED; a ConfigError
    and a ValueError). Unset or blank -> SYSTEM_DEFAULT_ENGINE.
    Set ops.engine in the persona definition to use another engine.
    """
    if read_env(_DEFAULT_ENGINE_ENV).strip():
        raise EngineConfigError(
            f"{_DEFAULT_ENGINE_ENV} is no longer read",
            code="ENV_REMOVED",
            hint=(
                f"unset {_DEFAULT_ENGINE_ENV} and set ops.engine in each persona "
                "definition that should use an engine other than the built-in default"
            ),
        )
    return SYSTEM_DEFAULT_ENGINE

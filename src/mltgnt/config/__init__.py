"""
mltgnt.config — host-independent configuration dataclasses.

Design: Issue #118 §4.1, Issue #123 §4.1
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TypeVar, overload

# get_language_pack / set_language_pack are importable from here; adding them
# to __all__ is deferred until tests/test_all_snapshot.py is updated (#4349).
from mltgnt.config.language import (
    LanguagePack,
    get_language_pack,
    set_language_pack,
)
from mltgnt.exceptions import ConfigError

__all__ = [
    "ConversationConfig",
    "HostRoots",
    "MemoryConfig",
    "PersonaConfig",
    "SchedulerConfig",
    "SkillConfig",
    "set_host_roots",
    "set_skill_config",
]

_T = TypeVar("_T")


class _CanonicalWeightMap(dict[str, str]):
    """English-keyed mapping with lookup-only support for legacy headings."""

    @overload
    def get(self, key: str, default: None = None, /) -> str | None: ...

    @overload
    def get(self, key: str, default: str, /) -> str: ...

    @overload
    def get(self, key: str, default: _T, /) -> str | _T: ...

    def get(self, key: str, default: _T | None = None, /) -> str | _T | None:
        canonical = get_language_pack().persona_section_aliases.get(key, key)
        return super().get(canonical, default)


_CAPABILITY_MCP_TOOL_RE = re.compile(r"^mcp__[A-Za-z0-9_-]+__[A-Za-z0-9_-]+$")


DEFAULT_WEIGHT_MAP = _CanonicalWeightMap(
    {
        "Background": "heavy",
        "Values": "heavy",
        "Reaction patterns": "heavy",
        "Tone": "heavy",
        "Output format": "reference",
        "Light": "light",
    }
)


@dataclass(frozen=True)
class PersonaConfig:
    """Settings required for persona load and interpretation."""

    weight_map: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_WEIGHT_MAP))
    section_aliases: dict[str, str] = field(
        default_factory=lambda: dict(get_language_pack().persona_section_aliases)
    )
    exclude_stems: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ConversationConfig:
    """Conversation-layer storage paths and thresholds (queue, session, ledger).

    Like MemoryConfig, the host injects paths. Do not hardcode them.
    """

    queue_dir: Path
    sessions_dir: Path
    ledger_dir: Path
    thread_index_dir: Path
    thread_persona_path: Path
    posts_dir: Path | None = None
    audit_path: Path | None = None
    stale_after_sec: int = 3600
    max_queued: int = 20
    cleanup_ttl_days: int = 14
    thread_persona_ttl_days: int = 30


@dataclass(frozen=True)
class MemoryConfig:
    """Paths and thresholds for memory management."""

    chat_dir: Path
    chat_memory_dir: Path | None = None
    inject_max_bytes: int = 10_240
    inject_max_entries: int = 12
    preferences_max_bytes: int = 5_120
    lock_timeout_sec: float = 30.0
    lock_stale_threshold_sec: float = 300.0
    raw_days: int = 7
    mid_weeks: int = 3
    compact_threshold_bytes: int = 40_960
    compact_target_bytes: int = 25_600
    preferences_section_name: str = "User’s preferences and tendencies"
    protected_layers: tuple[str, ...] = ("caveat",)
    timezone: str = "Asia/Tokyo"  # used by _redistribute_entries
    dream_model: str = ""  # empty: engine default via call_llm
    dream_engine: str = ""  # empty: system_default_engine()
    use_dream_summary: bool = False
    dream_dir_name: str = "memory"
    commit_debounce_sec: float | None = 300.0  # None disables memory git commits
    global_dream_exclude_personas: tuple[str, ...] = ()


@dataclass(frozen=True)
class SchedulerConfig:
    """Paths and settings for the scheduler."""

    schedule_yaml: Path
    state_dir: Path
    timezone: str = "Asia/Tokyo"
    salt: str = ""


@dataclass(frozen=True)
class SkillConfig:
    """Host settings for the skill layer.

    passthrough_env: environment variable names whose ``$KEY`` occurrences in a
    skill body are replaced with ``os.environ.get(KEY, "")`` by
    ``mltgnt.skill.runner.run``. Built-in keys (ARGUMENTS / PERSONA / SKILL_DIR /
    REPO_ROOT / positional) take precedence.

    provided_capabilities: when set, returns capability names the host currently
    provides; the scheduler compares them to ``SkillMeta.requires`` before running
    scheduled skill jobs. When ``None``, scheduled jobs for skills with non-empty
    ``requires`` prevent scheduler startup and such skills are not run;
    ``env_passthrough`` and ``bin`` are still checked on each run.

    requires_skip_message: optional formatter for skip notifications; receives the
    skill name and a ``missing`` list that contains capability names in ``requires``
    order, then ``env:<NAME>`` entries for unsatisfied ``env_passthrough``, then
    ``bin:<NAME>`` entries for missing binaries. Return ``None`` to post nothing;
    the skipped mark and the log line stay.

    capability_tools: maps capability names (as in ``requires``) to MCP tool names
    allowed when assembling persona permissions. Empty by default.
    """

    passthrough_env: tuple[str, ...] = ()
    provided_capabilities: Callable[[], Collection[str]] | None = None
    requires_skip_message: Callable[[str, list[str]], str | None] | None = None
    capability_tools: Mapping[str, tuple[str, ...]] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        value = self.passthrough_env
        if isinstance(value, str):
            raise TypeError("passthrough_env must be an iterable of names, not a str")
        object.__setattr__(self, "passthrough_env", tuple(value))

        tools_raw = self.capability_tools
        if isinstance(tools_raw, str):
            raise ConfigError(
                "capability_tools must be a mapping of capability names to tool tuples",
                code="SKILL_CAPABILITY_TOOLS_INVALID",
            )
        normalized: dict[str, tuple[str, ...]] = {}
        for key, tool_names in tools_raw.items():
            if not isinstance(key, str) or not key:
                raise ConfigError(
                    f"capability_tools key must be a non-empty string: {key!r}",
                    code="SKILL_CAPABILITY_TOOLS_INVALID",
                )
            if isinstance(tool_names, str):
                raise ConfigError(
                    f"capability_tools[{key!r}] must be a sequence of tool names, not str",
                    code="SKILL_CAPABILITY_TOOLS_INVALID",
                )
            try:
                names_tuple = tuple(tool_names)
            except TypeError as exc:
                raise ConfigError(
                    f"capability_tools[{key!r}] must be a sequence of tool names: "
                    f"{tool_names!r}",
                    code="SKILL_CAPABILITY_TOOLS_INVALID",
                ) from exc
            for tool_name in names_tuple:
                if (
                    not isinstance(tool_name, str)
                    or not tool_name
                    or not _CAPABILITY_MCP_TOOL_RE.match(tool_name)
                ):
                    raise ConfigError(
                        f"capability_tools[{key!r}] invalid MCP tool name: {tool_name!r}",
                        code="SKILL_CAPABILITY_TOOLS_INVALID",
                    )
            normalized[key] = names_tuple
        object.__setattr__(self, "capability_tools", MappingProxyType(normalized))


_current_skill_config: SkillConfig = SkillConfig()


def get_skill_config() -> SkillConfig:
    """Return the process-wide skill-layer settings."""
    return _current_skill_config


def set_skill_config(config: SkillConfig) -> None:
    """Replace the process-wide skill-layer settings."""
    global _current_skill_config
    _current_skill_config = config


def _paths_nested(a: Path, b: Path) -> bool:
    try:
        a.relative_to(b)
        return True
    except ValueError:
        pass
    try:
        b.relative_to(a)
        return True
    except ValueError:
        return False


@dataclass(frozen=True)
class HostRoots:
    """Process-wide notes and host repository roots injected once at startup."""

    notes: Path
    host: Path

    def __post_init__(self) -> None:
        for label, path in (("notes", self.notes), ("host", self.host)):
            if not path.exists() or not path.is_dir():
                raise ConfigError(
                    f"host root path is not a directory: {label}={path!s}",
                    code="HOST_ROOTS_INVALID",
                )
        notes_resolved = self.notes.resolve()
        host_resolved = self.host.resolve()
        if notes_resolved == host_resolved:
            raise ConfigError(
                "notes and host roots must not resolve to the same path",
                code="HOST_ROOTS_INVALID",
            )
        if _paths_nested(notes_resolved, host_resolved):
            raise ConfigError(
                "notes and host roots must not contain one another",
                code="HOST_ROOTS_INVALID",
            )


_host_roots: HostRoots | None = None


def get_host_roots() -> HostRoots | None:
    """Return host roots when set; otherwise ``None``."""
    return _host_roots


def set_host_roots(roots: HostRoots) -> None:
    """Set process-wide host roots once; repeat with the same value is a no-op."""
    global _host_roots
    if _host_roots is None:
        _host_roots = roots
        return
    if _host_roots == roots:
        return
    raise ConfigError(
        "host roots were already configured for this process",
        code="HOST_ROOTS_ALREADY_SET",
    )

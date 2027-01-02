"""
mltgnt.config — host-independent configuration dataclasses.

Design: Issue #118 §4.1, Issue #123 §4.1
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TypeVar, overload

from ghdag.io import file_lock

# get_language_pack / set_language_pack are importable from here; adding them
# to __all__ is deferred until tests/test_all_snapshot.py is updated (#4349).
from mltgnt.config.language import (
    LanguagePack,
    get_language_pack,
    set_language_pack,
)
from mltgnt.exceptions import ConfigError

__all__ = [
    "file_lock",
    "ConversationConfig",
    "HostRoots",
    "MemoryConfig",
    "NotesCommitConfig",
    "PersonaConfig",
    "SchedulerConfig",
    "RECORDS_FILE_NAME",
    "default_records_path",
    "SkillConfig",
    "set_host_roots",
    "set_notes_commit_config",
    "set_skill_config",
    "get_host_roots",
    "get_notes_commit_config",
    "get_skill_config",
    "DEFAULT_WEIGHT_MAP",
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
_NAMED_COMMAND_NAME_RE = re.compile(r"^[a-z][a-z0-9-]*$")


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


_REMOVED = object()
_HINT_SKILL_CAPABILITY_TOOLS = (
    'Example: capability_tools={"search": ("mcp__server__tool",)}; keys are non-empty '
    "capability names, values are tuples of names of the form mcp__<server>__<tool>."
)
_HINT_SKILL_NAMED_COMMANDS = (
    'Example: named_commands={"list-items": ("mytool", "list")}; keys use lowercase '
    "letters, digits and hyphens and start with a letter; values are non-empty tuples "
    "of non-empty strings."
)
_HINT_NOTES_COMMIT_CONFIG = (
    'Example: NotesCommitConfig(subject_prefix="notes", pre_commit=(("make", "fmt"),)); '
    "subject_prefix is not blank and each pre_commit entry is a non-empty argv tuple."
)
_HINT_HOST_ROOTS_INVALID = (
    'Example: HostRoots(notes=Path("/srv/notes"), host=Path("/srv/host")); both paths '
    "are existing directories, different, and neither inside the other."
)
_HINT_HOST_ROOTS_ALREADY_SET = (
    "set_host_roots can be called only once per process with different roots "
    "(repeating the same roots is a no-op); get_host_roots() returns the current ones."
)

_log = logging.getLogger(__name__)
_LOCK_STALE_WARNED = False


@dataclass(frozen=True)
class PersonaConfig:
    """Settings required for persona load and interpretation."""

    weight_map: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_WEIGHT_MAP))
    section_aliases: dict[str, str] = field(
        default_factory=lambda: dict(get_language_pack().persona_section_aliases)
    )
    exclude_stems: frozenset[str] = frozenset()


def _check_not_negative(owner: str, field: str, value: float | None) -> None:
    if value is None:
        return
    if value < 0:
        raise ConfigError(
            f"{owner}.{field} must be 0 or greater, got {value!r}",
            hint=f"{field}: set 0 or a positive number",
        )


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

    def __post_init__(self) -> None:
        for name in ("stale_after_sec", "max_queued", "cleanup_ttl_days", "thread_persona_ttl_days"):
            _check_not_negative("ConversationConfig", name, getattr(self, name))


@dataclass(frozen=True)
class MemoryConfig:
    """Paths and thresholds for memory management."""

    chat_dir: Path
    chat_memory_dir: Path | None = None
    inject_max_bytes: int = 10_240
    inject_max_entries: int = 12
    preferences_max_bytes: int = 5_120
    lock_timeout_sec: float = 30.0
    lock_stale_threshold_sec: float | None = None
    raw_days: int = 7
    mid_weeks: int = 3
    compact_threshold_bytes: int = 40_960
    compact_target_bytes: int = 25_600
    preferences_section_name: str = "User’s preferences and tendencies"
    protected_layers: tuple[str, ...] = ("caveat",)
    dream_model: str = ""  # empty: engine default via call_llm
    dream_engine: str = ""  # empty: system_default_engine()
    use_dream_summary: bool = False
    dream_dir_name: str = "memory"
    commit_debounce_sec: float | None = 300.0  # None disables memory git commits
    global_dream_exclude_personas: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "inject_max_bytes",
            "inject_max_entries",
            "preferences_max_bytes",
            "lock_timeout_sec",
            "lock_stale_threshold_sec",
            "raw_days",
            "mid_weeks",
            "compact_threshold_bytes",
            "compact_target_bytes",
            "commit_debounce_sec",
        ):
            _check_not_negative("MemoryConfig", name, getattr(self, name))
        global _LOCK_STALE_WARNED
        if self.lock_stale_threshold_sec is not None and not _LOCK_STALE_WARNED:
            _LOCK_STALE_WARNED = True
            _log.warning(
                "MemoryConfig.lock_stale_threshold_sec is no longer used: the operating "
                "system releases the memory lock when its holder exits. "
                "You can remove this setting."
            )


RECORDS_FILE_NAME = "mltgnt-records.jsonl"


def default_records_path(repo_root: Path) -> Path:
    """Default file for mltgnt's own job records: ``<repo_root>/jobs/mltgnt-records.jsonl``."""
    return repo_root / "jobs" / RECORDS_FILE_NAME


@dataclass(frozen=True)
class SchedulerConfig:
    """Paths and settings for the scheduler.

    ``schedule_yaml`` may be a schedule YAML file or a directory whose direct
    ``*.yaml`` children are read in file name order. Job ids must be unique
    across all of them.
    """

    schedule_yaml: Path
    state_dir: Path
    timezone: str
    salt: str = ""
    records_path: Path | None = None  # None: default_records_path(repo_root)


@dataclass(frozen=True)
class SkillConfig:
    """Host settings for the skill layer.

    passthrough_env: environment variable names whose ``$KEY`` occurrences in a
    skill body are replaced with ``os.environ.get(KEY, "")`` by
    ``mltgnt.skill.runner.run``. Built-in keys (ARGUMENTS / PERSONA / SKILL_DIR /
    REPO_ROOT / positional) take precedence. ``REPO_ROOT`` is taken from
    ``HostRoots.host`` (empty when host roots are not set), not from the environment.

    provided_capabilities: when set, returns capability names the host currently
    provides; the scheduler compares them to ``SkillMeta.requires`` before running
    scheduled skill jobs. When ``None``, scheduled jobs for skills with non-empty
    ``requires`` prevent scheduler startup and such skills are not run;
    ``env_passthrough`` and ``bin`` are still checked on each run.

    notify_requires_skip: when false, ``mltgnt.skill.requires.requires_skip_message``
    returns ``None`` and no skip notice is posted. Skipped marks and log lines are
    unchanged.

    capability_tools: maps capability names (as in ``requires``) to MCP tool names
    allowed when assembling persona permissions. Empty by default.

    named_commands: maps capability names (as in ``requires``) to argv tuples for
    host-registered shell commands scripts may invoke by name on ``PATH``.
    """

    passthrough_env: tuple[str, ...] = ()
    provided_capabilities: Callable[[], Collection[str]] | None = None
    requires_skip_message: InitVar[object] = _REMOVED
    notify_requires_skip: bool = True
    capability_tools: Mapping[str, tuple[str, ...]] = field(default_factory=dict, hash=False)
    named_commands: Mapping[str, tuple[str, ...]] = field(default_factory=dict, hash=False)

    def __post_init__(self, requires_skip_message: object) -> None:
        if requires_skip_message is not _REMOVED:
            raise ConfigError(
                "SkillConfig no longer accepts requires_skip_message",
                hint="Set notify_requires_skip=False to turn the notice off.",
            )
        value = self.passthrough_env
        if isinstance(value, str):
            raise TypeError("passthrough_env must be an iterable of names, not a str")
        object.__setattr__(self, "passthrough_env", tuple(value))

        tools_raw = self.capability_tools
        if isinstance(tools_raw, str):
            raise ConfigError(
                "capability_tools must be a mapping of capability names to tool tuples",
                code="SKILL_CAPABILITY_TOOLS_INVALID",
                hint=_HINT_SKILL_CAPABILITY_TOOLS,
            )
        normalized: dict[str, tuple[str, ...]] = {}
        for key, tool_names in tools_raw.items():
            if not isinstance(key, str) or not key:
                raise ConfigError(
                    f"capability_tools key must be a non-empty string: {key!r}",
                    code="SKILL_CAPABILITY_TOOLS_INVALID",
                    hint=_HINT_SKILL_CAPABILITY_TOOLS,
                )
            if isinstance(tool_names, str):
                raise ConfigError(
                    f"capability_tools[{key!r}] must be a sequence of tool names, not str",
                    code="SKILL_CAPABILITY_TOOLS_INVALID",
                    hint=_HINT_SKILL_CAPABILITY_TOOLS,
                )
            try:
                names_tuple = tuple(tool_names)
            except TypeError as exc:
                raise ConfigError(
                    f"capability_tools[{key!r}] must be a sequence of tool names: "
                    f"{tool_names!r}",
                    code="SKILL_CAPABILITY_TOOLS_INVALID",
                    hint=_HINT_SKILL_CAPABILITY_TOOLS,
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
                        hint=_HINT_SKILL_CAPABILITY_TOOLS,
                    )
            normalized[key] = names_tuple
        object.__setattr__(self, "capability_tools", MappingProxyType(normalized))

        named_raw = self.named_commands
        if isinstance(named_raw, str):
            raise ConfigError(
                "named_commands must be a mapping of names to argv tuples",
                code="SKILL_NAMED_COMMANDS_INVALID",
                hint=_HINT_SKILL_NAMED_COMMANDS,
            )
        named_normalized: dict[str, tuple[str, ...]] = {}
        for key, argv_raw in named_raw.items():
            if not isinstance(key, str) or not key or not _NAMED_COMMAND_NAME_RE.match(key):
                raise ConfigError(
                    f"named_commands key must match ^[a-z][a-z0-9-]*$: {key!r}",
                    code="SKILL_NAMED_COMMANDS_INVALID",
                    hint=_HINT_SKILL_NAMED_COMMANDS,
                )
            if isinstance(argv_raw, str):
                raise ConfigError(
                    f"named_commands[{key!r}] must be a sequence of strings, not str",
                    code="SKILL_NAMED_COMMANDS_INVALID",
                    hint=_HINT_SKILL_NAMED_COMMANDS,
                )
            try:
                argv_tuple = tuple(argv_raw)
            except TypeError as exc:
                raise ConfigError(
                    f"named_commands[{key!r}] must be a sequence of strings: {argv_raw!r}",
                    code="SKILL_NAMED_COMMANDS_INVALID",
                    hint=_HINT_SKILL_NAMED_COMMANDS,
                ) from exc
            if not argv_tuple or not all(isinstance(part, str) and part for part in argv_tuple):
                raise ConfigError(
                    f"named_commands[{key!r}] must be a non-empty sequence of "
                    f"non-empty strings: {argv_raw!r}",
                    code="SKILL_NAMED_COMMANDS_INVALID",
                    hint=_HINT_SKILL_NAMED_COMMANDS,
                )
            named_normalized[key] = argv_tuple
        object.__setattr__(self, "named_commands", MappingProxyType(named_normalized))

        if named_normalized:
            registered = frozenset(named_normalized)
            original_provider = self.provided_capabilities

            def _provided_with_named() -> Collection[str]:
                if original_provider is None:
                    return registered
                return frozenset(original_provider()) | registered

            object.__setattr__(self, "provided_capabilities", _provided_with_named)


_current_skill_config: SkillConfig = SkillConfig()


def get_skill_config() -> SkillConfig:
    """Return the process-wide skill-layer settings."""
    return _current_skill_config


def set_skill_config(config: SkillConfig) -> None:
    """Replace the process-wide skill-layer settings."""
    global _current_skill_config
    _current_skill_config = config


@dataclass(frozen=True)
class NotesCommitConfig:
    """Optional notes-tree git commit settings (disabled when unset)."""

    subject_prefix: str = "notes"
    pre_commit: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        if not self.subject_prefix.strip():
            raise ConfigError(
                "notes commit subject_prefix must not be blank",
                code="NOTES_COMMIT_CONFIG_INVALID",
                hint=_HINT_NOTES_COMMIT_CONFIG,
            )
        normalized: list[tuple[str, ...]] = []
        for entry in self.pre_commit:
            if isinstance(entry, str):
                raise ConfigError(
                    "notes commit pre_commit entries must be argv tuples",
                    code="NOTES_COMMIT_CONFIG_INVALID",
                    hint=_HINT_NOTES_COMMIT_CONFIG,
                )
            argv = tuple(entry)
            if not argv:
                raise ConfigError(
                    "notes commit pre_commit argv must not be empty",
                    code="NOTES_COMMIT_CONFIG_INVALID",
                    hint=_HINT_NOTES_COMMIT_CONFIG,
                )
            normalized.append(argv)
        object.__setattr__(self, "pre_commit", tuple(normalized))


_notes_commit_config: NotesCommitConfig | None = None


def get_notes_commit_config() -> NotesCommitConfig | None:
    """Return notes commit settings when configured; otherwise ``None``."""
    return _notes_commit_config


def set_notes_commit_config(config: NotesCommitConfig | None) -> None:
    """Enable, replace, or disable notes commit settings for this process."""
    global _notes_commit_config
    _notes_commit_config = config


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
                    hint=_HINT_HOST_ROOTS_INVALID,
                )
        notes_resolved = self.notes.resolve()
        host_resolved = self.host.resolve()
        if notes_resolved == host_resolved:
            raise ConfigError(
                "notes and host roots must not resolve to the same path",
                code="HOST_ROOTS_INVALID",
                hint=_HINT_HOST_ROOTS_INVALID,
            )
        if _paths_nested(notes_resolved, host_resolved):
            raise ConfigError(
                "notes and host roots must not contain one another",
                code="HOST_ROOTS_INVALID",
                hint=_HINT_HOST_ROOTS_INVALID,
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
        hint=_HINT_HOST_ROOTS_ALREADY_SET,
    )

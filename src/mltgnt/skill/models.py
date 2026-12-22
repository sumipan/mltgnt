"""
mltgnt.skill.models — SkillMeta / SkillFile dataclass definitions.

Design: Issue #124 §6.1, Issue #1382 U1 (SKILL I/O redesign Phase 1)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from mltgnt.exceptions import MltgntError

if TYPE_CHECKING:
    from mltgnt.interfaces.types import ChatInput


@dataclass
class ArtifactSpec:
    """Element of produces.artifacts. Out-of-body file reference."""

    path: str
    role: str = "primary"  # "primary" | "log" | "attachment"


@dataclass
class ProducesSpec:
    """Skill output contract (when skill_io: v1)."""

    content_type: str = "text/markdown"  # "text/markdown" | "text/plain"
    artifacts: list[ArtifactSpec] = field(default_factory=list)
    status_markers: list[str] = field(default_factory=list)


@dataclass
class ConsumesSpec:
    """Input contract when participating in a pipe."""

    producer: str  # upstream skill name (SkillMeta.name)
    content_type: str = "text/markdown"


@dataclass(frozen=True)
class Declaration:
    """SKILL.md frontmatter declarations[] entry (Issue #8367)."""

    name: str
    run: tuple[str, ...]
    payload: str = "none"  # "none" | "text" | "json"
    needs: tuple[str, ...] = ()
    approval: bool = False


@dataclass(frozen=True)
class SkillCommand:
    """SKILL.md frontmatter commands[] entry (Issue #10078 W4)."""

    name: str
    run: tuple[str, ...]
    subcommands: tuple[str, ...] = ()


class MatchKind(StrEnum):
    SLASH = "slash"
    LITERAL = "literal"
    TRIGGER = "trigger"
    LLM = "llm"
    AGENTIC = "agentic"
    AGENTIC_AMBIGUOUS = "agentic-ambiguous"
    NONE = "none"


_KNOWN_MATCH_KIND_PREFIXES = frozenset(k.value for k in MatchKind if k is not MatchKind.NONE)


def make_rationale(kind: MatchKind, detail: str | None = None) -> str:
    if kind is MatchKind.NONE:
        if detail is not None:
            raise ValueError("NONE match kind must not have detail")
        return MatchKind.NONE.value
    if not detail:
        raise ValueError(f"{kind.value} match kind requires detail")
    return f"{kind.value}:{detail}"


def rationale_kind(rationale: str) -> MatchKind | None:
    if rationale == MatchKind.NONE.value:
        return MatchKind.NONE
    if ":" not in rationale:
        return None
    prefix, _, rest = rationale.partition(":")
    if not rest or prefix not in _KNOWN_MATCH_KIND_PREFIXES:
        return None
    return MatchKind(prefix)


class ExitStatus:
    SUCCESS = 0
    ALREADY_APPLIED = 1
    INVALID_STATE = 2
    CONTRACT_VIOLATION = 3
    USAGE_ERROR = 64


@dataclass
class SideEffectsSpec:
    """Side-effect declaration for skill runs (SKILL.md frontmatter side_effects)."""

    writes: list[str] = field(default_factory=list)
    network: list[str] = field(default_factory=list)
    mutates: list[str] = field(default_factory=list)
    conditional: list[str] = field(default_factory=list)


@dataclass
class SkillRunResult:
    """Return value of runner.run() (pre-execution + post-execution combined)."""

    chat_input: "ChatInput"
    expected_markers: list[str]
    skill_io: str
    content: str = ""
    exit_code: int = 0
    diagnostics: list[str] = field(default_factory=list)
    artifacts: list[ArtifactSpec] = field(default_factory=list)
    status_markers: list[str] = field(default_factory=list)
    produces: ProducesSpec | None = None


@dataclass
class SkillMatchResult:
    """Return value of matcher.match(). Includes match path and candidates."""

    decisive: SkillMeta | None
    candidates: list[SkillMeta]
    rationale: str
    arguments: str


class SkillLoadError(MltgntError):
    """Raised on skill load / Tool validation failure."""

    code = "SKILL_LOAD_FAILED"


@dataclass
class SkillMeta:
    """Metadata loaded at discover time (Progressive Disclosure)."""

    name: str
    description: str
    argument_hint: str
    model: str | None
    path: Path
    triggers: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    skill_io: str = "legacy"  # "legacy" | "v1"
    input_schema: dict = field(default_factory=dict)  # JSON Schema object
    produces: ProducesSpec | None = None
    consumes: list[ConsumesSpec] = field(default_factory=list)
    side_effects: SideEffectsSpec | None = None
    knowledge_paths: list[Path] = field(default_factory=list)
    declarations: list[Declaration] = field(default_factory=list)
    commands: list[SkillCommand] = field(default_factory=list)
    run: tuple[str, ...] = ()
    requires: list[str] = field(default_factory=list)
    env_passthrough: tuple[str, ...] = ()
    bin: tuple[str, ...] = ()


@dataclass
class SkillFile:
    """Full-text data loaded at run time."""

    meta: SkillMeta
    body: str

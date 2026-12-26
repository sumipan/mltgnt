"""mltgnt.memory.reflection — reflection parser and applier."""
from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from mltgnt.exceptions import MltgntError
from mltgnt.memory.core_render import MANDATORY_KINDS, mandatory_bytes
from mltgnt.memory.semantic import SemanticEntry, SemanticStore, validate_entry

__all__ = [
    "ApplyReport",
    "ReflectionParseError",
    "ReflectionResult",
    "apply_reflection",
    "check_reflection",
    "parse_reflection",
]

MAX_ACTIVE_REFLECTIONS = 7
MAX_ADDS = 5
MANDATORY_BUDGET_BYTES = 1024

_log = logging.getLogger(__name__)


class ReflectionParseError(MltgntError, ValueError):
    """The reflection output is not the expected JSON object."""

    code = "REFLECTION_PARSE_FAILED"


@dataclass(frozen=True)
class ReflectionAdd:
    kind: str
    content: str
    subject: str


@dataclass(frozen=True)
class ReflectionResult:
    reflection: str
    add: tuple[ReflectionAdd, ...] = ()
    supersede: tuple[str, ...] = ()
    procedure_notes: tuple[str, ...] = ()


@dataclass
class ApplyReport:
    added: list[str] = field(default_factory=list)
    superseded: list[str] = field(default_factory=list)
    reflection_id: str | None = None
    rejected: list[tuple[str, str]] = field(default_factory=list)  # (content, reason)
    ignored_supersede: list[str] = field(default_factory=list)
    truncated: int = 0


def _extract_object(text: str) -> Any:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ReflectionParseError("no JSON object in reflection output")
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ReflectionParseError(f"invalid JSON: {exc}") from exc


def _partition_adds(
    adds: tuple[ReflectionAdd, ...],
) -> tuple[tuple[ReflectionAdd, ...], tuple[ReflectionAdd, ...]]:
    candidates: list[ReflectionAdd] = []
    reflection_copies: list[ReflectionAdd] = []
    for add in adds:
        if add.kind == "reflection":
            reflection_copies.append(add)
        else:
            candidates.append(add)
    return tuple(candidates), tuple(reflection_copies)


def check_reflection(
    result: ReflectionResult,
    *,
    active: Sequence[SemanticEntry],
    enforce_limit: bool = True,
) -> list[str]:
    """Return human-readable violation messages (empty when valid)."""
    violations: list[str] = []
    active_id_set = {e.id for e in active}
    probe_ts = datetime(1970, 1, 1, tzinfo=UTC)
    candidates, _ = _partition_adds(result.add)
    mandatory_probes: list[SemanticEntry] = []
    for add in candidates:
        probe = SemanticEntry(
            id="",
            ts=probe_ts,
            kind=add.kind,
            content=add.content,
            subject=add.subject,
            source="probe",
        )
        for code in validate_entry(probe):
            violations.append(f"add: {code} (kind={add.kind!r}, subject={add.subject!r})")
        if add.kind in MANDATORY_KINDS:
            mandatory_probes.append(probe)
    if enforce_limit and len(candidates) > MAX_ADDS:
        n = len(candidates)
        violations.append(
            f"add: {n} items present; the limit is {MAX_ADDS}. "
            f"Return only the {MAX_ADDS} most valuable items to keep."
        )
    for entry_id in result.supersede:
        if entry_id not in active_id_set:
            violations.append(f"supersede: unknown or inactive id {entry_id!r}")
    if enforce_limit:
        superseded = set(result.supersede)
        kept = [e for e in active if e.id not in superseded]
        total = mandatory_bytes([*kept, *mandatory_probes])
        budget = MANDATORY_BUDGET_BYTES
        if total > budget:
            violations.append(
                f"budget: caveat/commitment entries would total {total} bytes after "
                f"your reply; the budget is {budget} bytes. Supersede the ones that "
                f"no longer apply, or add fewer."
            )
    return violations


def parse_reflection(text: str) -> ReflectionResult:
    """Parse the LLM output. Raises ``ReflectionParseError`` on malformed input."""
    data = _extract_object(text)
    if not isinstance(data, dict):
        raise ReflectionParseError("reflection output must be a JSON object")
    reflection = data.get("reflection") or ""
    raw_add = data.get("add") or []
    raw_supersede = data.get("supersede") or []
    raw_notes = data.get("procedure_notes")
    if not isinstance(reflection, str):
        raise ReflectionParseError("'reflection' must be a string")
    if not isinstance(raw_add, list) or not all(isinstance(a, dict) for a in raw_add):
        raise ReflectionParseError("'add' must be a list of objects")
    if not isinstance(raw_supersede, list) or not all(isinstance(s, str) for s in raw_supersede):
        raise ReflectionParseError("'supersede' must be a list of strings")
    if raw_notes is not None and (
        not isinstance(raw_notes, list) or not all(isinstance(s, str) for s in raw_notes)
    ):
        raise ReflectionParseError("'procedure_notes' must be a list of strings")
    add = tuple(
        ReflectionAdd(
            kind=str(a.get("kind") or ""),
            content=str(a.get("content") or "").strip(),
            subject=str(a.get("subject") or ""),
        )
        for a in raw_add
    )
    if raw_notes is None:
        procedure_notes: tuple[str, ...] = ()
    else:
        procedure_notes = tuple(s.strip() for s in raw_notes if s.strip())
    return ReflectionResult(
        reflection=reflection.strip(),
        add=add,
        supersede=tuple(raw_supersede),
        procedure_notes=procedure_notes,
    )


def _retire_old_reflections(store: SemanticStore) -> None:
    reflections = sorted(
        (e for e in store.active() if e.kind == "reflection"),
        key=lambda e: (e.ts, e.id),
        reverse=True,
    )
    for entry in reflections[MAX_ACTIVE_REFLECTIONS:]:
        store.supersede(entry.id)


def apply_reflection(
    store: SemanticStore,
    result: ReflectionResult,
    *,
    run_id: str,
    ts: datetime,
) -> ApplyReport:
    """Apply supersedes, then adds (at most ``MAX_ADDS``), then the reflection itself, then keep only the newest ``MAX_ACTIVE_REFLECTIONS`` active reflections."""
    report = ApplyReport()
    source = f"reflection:{run_id}"
    active_ids = {e.id for e in store.active()}
    for entry_id in result.supersede:
        if entry_id in active_ids and store.supersede(entry_id):
            report.superseded.append(entry_id)
            active_ids.discard(entry_id)
        else:
            _log.debug(
                "apply_reflection: ignoring supersede of missing/inactive id %s",
                entry_id,
            )
            report.ignored_supersede.append(entry_id)

    adds, reflection_copies = _partition_adds(result.add)
    for add in reflection_copies:
        report.rejected.append((add.content, "reflection_in_add"))
    if len(adds) > MAX_ADDS:
        report.truncated = len(adds) - MAX_ADDS
        _log.warning(
            "apply_reflection: reduce adds to %d (dropping %d extras)",
            MAX_ADDS,
            len(adds) - MAX_ADDS,
        )
        adds = adds[:MAX_ADDS]
    for add in adds:
        probe = SemanticEntry(id="", ts=ts, kind=add.kind, content=add.content, subject=add.subject, source=source)
        errors = validate_entry(probe)
        if errors:
            report.rejected.append((add.content, errors[0]))
            continue
        if store.find_duplicate(add.content, add.kind, add.subject) is not None:
            report.rejected.append((add.content, "duplicate"))
            continue
        report.added.append(store.append(add.kind, add.content, add.subject, source, ts=ts).id)

    if result.reflection and store.find_duplicate(result.reflection, "reflection", "self") is None:
        report.reflection_id = store.append("reflection", result.reflection, "self", source, ts=ts).id
    _retire_old_reflections(store)
    return report

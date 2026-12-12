"""Split scheduler skill output into body and trailing status lines (Issue #9681)."""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from mltgnt.skill.declarations import (
    DeclaredLine,
    declaration_line_re,
    split_declarations,
)
from mltgnt.skill.models import SkillMeta

_NAME_SHAPE_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_PIPELINE_STATUS_LINE_RE = declaration_line_re(["PIPELINE_STATUS"])

_RESERVED_STATUS_WORDS = frozenset(
    {"ALREADY_APPLIED", "INVALID_STATE", "REJECTED", "SKIPPED"}
)


@dataclass(frozen=True)
class StatusSplit:
    body: str
    status: str | None
    violation: str


@dataclass(frozen=True)
class SignalSplit:
    body: str
    status: str | None
    declarations: tuple[DeclaredLine, ...]
    violations: tuple[str, ...]


def status_markers_of(meta: SkillMeta) -> list[str]:
    if meta.produces is None:
        return []
    decl_names = {d.name for d in meta.declarations}
    out: list[str] = []
    for marker in meta.produces.status_markers:
        key = marker.strip().rstrip(":")
        if key in decl_names:
            continue
        out.append(marker)
    return out


def is_name_shape(word: str) -> bool:
    return bool(_NAME_SHAPE_RE.match(word))


def _decl_prefix(decl: str) -> str:
    return decl.strip()


def _parse_trailing_line(
    stripped: str, markers: Sequence[str]
) -> tuple[str, str | None, str]:
    """Classify a trailing line: kind is remove | keep_stop | stop.

    Returns (kind, status_word, reason_to_append).
    """
    pm = _PIPELINE_STATUS_LINE_RE.match(stripped)
    if pm is not None:
        remainder = (pm.group(2) or "").strip()
        for decl in markers:
            if not decl.strip().endswith(":"):
                continue
            prefix = _decl_prefix(decl)
            base = prefix.rstrip(":")
            if remainder.startswith(prefix):
                reason = remainder[len(prefix) :].strip()
                return "remove", base, reason
            if remainder.startswith(f"{base}:"):
                reason = remainder[len(base) + 1 :].strip()
                return "remove", base, reason
        word = remainder.split(None, 1)[0]
        rest = remainder[len(word) :].strip()
        return "remove", word, rest

    decls = [_decl_prefix(d) for d in markers]
    for decl in decls:
        if not decl.endswith(":") and not is_name_shape(decl) and stripped == decl:
            return "keep_stop", decl, ""
    for decl in decls:
        if decl.endswith(":"):
            if stripped.startswith(decl):
                reason = stripped[len(decl) :].strip()
                return "remove", decl.rstrip(":"), reason
        elif is_name_shape(decl) and stripped == decl:
            return "remove", decl, ""

    return "stop", None, ""


def _known_status_word(word: str, markers: Sequence[str]) -> bool:
    if word in _RESERVED_STATUS_WORDS:
        return True
    for decl in (_decl_prefix(d) for d in markers):
        if word == (decl.rstrip(":") if decl.endswith(":") else decl):
            return True
    return False


def split_status_lines(text: str, status_markers: Sequence[str]) -> StatusSplit:
    markers = list(status_markers)
    if not text:
        violation = "P3: status line missing" if markers else ""
        return StatusSplit(body=text, status=None, violation=violation)

    lines = text.splitlines()
    idx = len(lines) - 1
    while idx >= 0 and not lines[idx].strip():
        idx -= 1

    remove_indices: list[int] = []
    reasons: list[str] = []
    status: str | None = None

    in_status_run = False
    while idx >= 0:
        stripped = lines[idx].strip()
        if not stripped:
            if in_status_run:
                remove_indices.append(idx)
            idx -= 1
            continue
        kind, word, reason = _parse_trailing_line(stripped, markers)
        if kind == "stop":
            break
        if kind == "keep_stop":
            if status is None:
                status = word
            break
        in_status_run = True
        remove_indices.append(idx)
        if len(remove_indices) == 1:
            status = word
        if reason:
            reasons.insert(0, reason)
        idx -= 1

    if not remove_indices:
        body = text
    else:
        # The status run (plus blank lines) always extends to the end of text.
        body = "\n".join(lines[: min(remove_indices)]).rstrip("\n")
        if reasons:
            extra = "\n".join(reasons)
            body = f"{body}\n{extra}" if body else extra

    violation = ""
    if markers:
        if status is None:
            violation = "P3: status line missing"
        elif not _known_status_word(status, markers):
            violation = f"P4: unknown status {status}"

    return StatusSplit(body=body, status=status, violation=violation)


def split_signals(text: str, meta: SkillMeta) -> SignalSplit:
    """Strip declaration lines then trailing status markers from skill output."""
    decl_body, declared = split_declarations(text, {meta.name: meta})
    status_split = split_status_lines(decl_body, status_markers_of(meta))
    violations: list[str] = []
    if status_split.violation:
        violations.append(status_split.violation)
    for line in declared:
        if line.mark == "unreadable":
            violations.append(f"{line.declaration.name}: unreadable payload")
    return SignalSplit(
        body=status_split.body,
        status=status_split.status,
        declarations=tuple(declared),
        violations=tuple(violations),
    )

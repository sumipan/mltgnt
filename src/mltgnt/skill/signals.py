"""Split scheduler skill output into body and trailing status lines (Issue #9681)."""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from mltgnt.skill.declarations import (
    DeclaredLine,
    _match_declaration_line,
    declaration_line_re,
    split_declarations,
)
from mltgnt.skill.models import SkillMeta
from mltgnt.skill.outcome import Outcome

__all__ = [
    "RESERVED_STATUS_WORDS",
    "SignalSplit",
    "StatusSplit",
    "format_status_line",
    "outcome_for_status",
    "split_signals",
    "split_status_lines",
    "status_line_instruction",
    "status_markers_of",
    "status_repair_prompt",
    "status_violation",
]

PIPELINE_STATUS = "PIPELINE_STATUS"

PIPELINE_STATUS_PLAIN_TOKEN_HINT = (
    "Use PIPELINE_STATUS: <value> on its own trailing line. "
    "Do not rewrite the reply body."
)

_PIPELINE_STATUS_LINE_RE = declaration_line_re([PIPELINE_STATUS])

RESERVED_STATUS_WORDS = frozenset(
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


def format_status_line(word: str) -> str:
    """Return a single ``PIPELINE_STATUS: <word>`` line."""
    if not word or " " in word or word.splitlines() != [word]:
        raise ValueError(f"invalid pipeline status word: {word!r}")
    return f"{PIPELINE_STATUS}: {word}"


def status_line_instruction(
    markers: Sequence[str],
    declaration_names: Sequence[str],
) -> str:
    """Build the ``## Pipeline status`` section appended to skill orders."""
    marker_lines = "\n".join(f"- {m}" for m in markers)
    sections = [
        "## Pipeline status",
        "End the reply with exactly one trailing line:",
        f"{PIPELINE_STATUS}: <value>",
        "Allowed values:",
        marker_lines,
    ]
    if declaration_names:
        decl_lines = "\n".join(f"- {name}: <payload>" for name in declaration_names)
        sections.extend(
            [
                "",
                "Place each declaration on its own line before the status line:",
                decl_lines,
            ]
        )
    sections.append("")
    sections.append(PIPELINE_STATUS_PLAIN_TOKEN_HINT)
    return "\n".join(sections) + "\n"


def status_repair_prompt(
    reply: str,
    violation: str,
    status: str | None,
    expected_markers: Sequence[str],
) -> str:
    """Build the one-shot prompt asking an LLM to append a valid status marker."""
    status_display = status if status else "<absent>"
    lines = [
        "The scheduled skill reply below is missing a valid status marker.",
        f"{PIPELINE_STATUS}_VIOLATION: {violation}",
        f"{PIPELINE_STATUS}_GOT: {status_display}",
        (
            f"{PIPELINE_STATUS}_EXPECTED: "
            f"{json.dumps(list(expected_markers), ensure_ascii=False)}"
        ),
        "",
        (
            "Choose exactly one marker from the expected list that fits the reply "
            "content. Return only that single line — nothing else."
        ),
        PIPELINE_STATUS_PLAIN_TOKEN_HINT,
        "",
        "<<<REPLY",
        reply.rstrip("\n"),
        "REPLY>>>",
    ]
    return "\n".join(lines) + "\n"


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


def status_violation(status: str | None, markers: Sequence[str]) -> str:
    """Return the P3/P4 violation text for *status* against declared *markers*.

    Empty string when no markers are declared or the status is acceptable.
    """
    declared = [m.strip() for m in markers]
    if not declared:
        return ""
    if status is None:
        return "P3: status line missing"
    if status in RESERVED_STATUS_WORDS or status in declared:
        return ""
    return f"P4: unknown status {status}"


def outcome_for_status(body: str, status: str | None) -> Outcome:
    """Map the trailing status word and the stripped *body* onto an ``Outcome``."""
    if status == "SKIPPED":
        return Outcome.skipped("SKIPPED")
    if status == "INVALID_STATE":
        return Outcome.failed("INVALID_STATE", body)
    return Outcome.ok(body, status=status)


def split_status_lines(text: str, status_markers: Sequence[str]) -> StatusSplit:
    """Split trailing ``PIPELINE_STATUS:`` lines (blank lines skipped) off *text*."""
    markers = list(status_markers)
    if not text:
        return StatusSplit(
            body=text, status=None, violation=status_violation(None, markers)
        )

    lines = text.splitlines()
    idx = len(lines) - 1
    while idx >= 0 and not lines[idx].strip():
        idx -= 1

    remove_indices: list[int] = []
    reasons: list[str] = []
    status: str | None = None

    while idx >= 0:
        stripped = lines[idx].strip()
        if not stripped:
            remove_indices.append(idx)
            idx -= 1
            continue
        pm = _match_declaration_line(_PIPELINE_STATUS_LINE_RE, stripped)
        remainder = (pm[1] or "").strip() if pm is not None else ""
        if not remainder:
            break
        word, _, reason = remainder.partition(" ")
        word = word.strip()
        reason = reason.strip()
        remove_indices.append(idx)
        if status is None:
            status = word
        if reason:
            reasons.insert(0, reason)
        idx -= 1

    if status is None:
        return StatusSplit(
            body=text, status=None, violation=status_violation(None, markers)
        )

    # The status run (plus blank lines) always extends to the end of text.
    body = "\n".join(lines[: min(remove_indices)]).rstrip("\n")
    if reasons:
        extra = "\n".join(reasons)
        body = f"{body}\n{extra}" if body else extra

    return StatusSplit(
        body=body, status=status, violation=status_violation(status, markers)
    )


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

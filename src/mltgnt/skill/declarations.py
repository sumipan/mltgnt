"""
mltgnt.skill.declarations — SKILL.md declaration lines: split, check, and run.

Handler scripts should exit 0 when reporting user-facing failure (missing input);
non-zero only for broken execution. Skills with scripts/ require side_effects (lint V14).
"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any

from mltgnt._atomic_write import atomic_write_text
from mltgnt._punctuation import is_comma, is_full_stop, is_middle_dot
from mltgnt.exceptions import MltgntError
from mltgnt.skill.models import Declaration, SkillMeta

_DECL_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_ALLOWED_PAYLOADS = frozenset({"none", "text", "json"})


@dataclass(frozen=True)
class DeclaredLine:
    skill: str
    skill_dir: Path
    declaration: Declaration
    payload: object
    raw: str
    mark: str = "ok"


@dataclass(frozen=True)
class DeclarationResult:
    """Outcome of run_declaration; status is one of done, failed, not_allowed, unreadable, needs_approval."""

    status: str
    text: str = ""
    artifacts: tuple[str, ...] = ()
    detail: str = ""


class DeclarationError(MltgntError, ValueError):
    """Raised when declaration metadata fails startup checks."""

    code = "SKILL_DECLARATION_INVALID"

    def __init__(self, reasons: list[str], hint: str | None = None) -> None:
        self.reasons = list(reasons)
        super().__init__("\n".join(self.reasons), hint=hint)


def is_path_like_arg(arg: str, *, index: int) -> bool:
    """True when a run argv element should be resolved under the skill directory."""
    if index == 0:
        return "/" in arg
    return "/" in arg or bool(PurePath(arg).suffix)


def parse_run_frontmatter(raw: object) -> tuple[str, ...]:
    """Parse frontmatter ``run``; absent key becomes ``()``."""
    if raw is None:
        return ()
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"declaration run must be a non-empty list of strings: {raw!r}")
    if not all(isinstance(x, str) and x for x in raw):
        raise ValueError(f"declaration run must be a non-empty list of strings: {raw!r}")
    return tuple(raw)


def build_run_command(
    run: tuple[str, ...],
    skill_dir: Path,
    suffix: tuple[str, ...] = (),
) -> str:
    """Build a shell command from run argv, resolved paths, and suffix args."""
    argv = [*resolve_run_argv(run, skill_dir), *suffix]
    command = shlex.join(argv)
    if "$" in command:
        raise ValueError("run argv must not contain $ after resolution")
    return command


def resolve_run_argv(argv: tuple[str, ...], skill_dir: Path) -> list[str]:
    """Resolve path-like argv elements to absolute paths under skill_dir."""
    resolved: list[str] = []
    for i, arg in enumerate(argv):
        if not is_path_like_arg(arg, index=i):
            resolved.append(arg)
            continue
        p = Path(arg)
        if p.is_absolute():
            resolved.append(arg)
        else:
            resolved.append(str((skill_dir / arg).resolve()))
    return resolved


def _declaration_char(ch: str) -> str:
    """Map one punctuation character to its ASCII-like form (length preserving)."""
    if ch.isascii():
        return ch
    if is_comma(ch) or is_full_stop(ch):
        return "."
    if is_middle_dot(ch):
        return "\N{BULLET}"
    if unicodedata.normalize("NFKC", ch) == ":":
        return ":"
    return ch


def _declaration_line_prefix() -> str:
    return r"^\s*(?:(?:[-*\N{BULLET}]|\d+[.)])\s*)?"


def _match_declaration_line(
    line_re: re.Pattern[str], line: str
) -> tuple[str, str | None] | None:
    """Match *line_re* after mapping fullwidth forms to ASCII; slice groups from *line*."""
    m = line_re.match("".join(map(_declaration_char, line)))
    if m is None:
        return None
    name_start, name_end = m.span(1)
    payload_start, payload_end = m.span(2)
    payload = None if payload_start == -1 else line[payload_start:payload_end]
    return line[name_start:name_end], payload


def declaration_line_re(names: Collection[str]) -> re.Pattern[str]:
    """Public wrapper for declaration-line tolerant parsing."""
    return _declaration_line_re(names)


def _declaration_line_re(names: Collection[str]) -> re.Pattern[str]:
    if not names:
        return re.compile(r"(?!)")
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(
        _declaration_line_prefix()
        + r"(?:`|\*\*|__)*\s*"
        + rf"({alt})(?![A-Za-z0-9])\s*(?:\*\*|__)?\s*"
        + r"(?:[:]\s*(?:\*\*|__)?\s*(.*?)|\s*)"
        + r"\s*(?:`|\*\*|__)*\s*$",
        re.IGNORECASE,
    )


def _find_declaration(
    name_upper: str,
    skills: dict[str, SkillMeta],
) -> tuple[str, Path, Declaration] | None:
    for skill_name, meta in skills.items():
        for decl in meta.declarations:
            if decl.name.upper() == name_upper:
                return skill_name, meta.path.parent, decl
    return None


def _parse_payload(
    decl: Declaration,
    raw_payload: str,
    *,
    full_line: str,
) -> tuple[object, str]:
    """Return (payload, mark). mark is ok or unreadable."""
    body = (raw_payload or "").strip()
    if decl.payload == "none":
        return None, "ok"
    if decl.payload == "text":
        return body, "ok"
    if decl.payload == "json":
        candidates = [body] if body else []
        jm = re.search(r"\{.*\}\s*$", full_line)
        if jm:
            candidates.append(jm.group(0))
        for candidate in candidates:
            try:
                return json.loads(candidate), "ok"
            except (TypeError, ValueError):
                continue
        return None, "unreadable"
    return None, "unreadable"


def _fence_marker(line: str) -> tuple[str, int] | None:
    """Return (char, length) when *line* opens a code fence, else None."""
    stripped = line.lstrip()
    if not stripped or stripped[0] not in "`~":
        return None
    ch = stripped[0]
    count = len(stripped) - len(stripped.lstrip(ch))
    if count < 3:
        return None
    if ch == "`" and "`" in stripped[count:]:
        return None
    return ch, count


def _closes_fence(line: str, opener: tuple[str, int]) -> bool:
    ch, count = opener
    stripped = line.strip()
    return len(stripped) >= count and stripped == ch * len(stripped)


def split_declarations(
    text: str,
    skills: dict[str, SkillMeta],
    *,
    allowed: Collection[str] | None = None,
) -> tuple[str, list[DeclaredLine]]:
    """Strip declaration lines from text; return cleaned body and lines in order."""
    names = {d.name for meta in skills.values() for d in meta.declarations}
    line_re = _declaration_line_re(names)
    allowed_set = None if allowed is None else frozenset(allowed)

    body_lines: list[str] = []
    declared: list[DeclaredLine] = []

    # keepends: removing a line must not alter the remaining line endings
    # (e.g. a trailing newline or CRLF); only the declaration lines go away.
    fence: tuple[str, int] | None = None
    for chunk in (text or "").splitlines(keepends=True):
        line = chunk.splitlines()[0] if chunk.splitlines() else ""
        if fence is not None:
            body_lines.append(chunk)
            if _closes_fence(line, fence):
                fence = None
            continue
        opener = _fence_marker(line)
        if opener is not None:
            fence = opener
            body_lines.append(chunk)
            continue
        matched = _match_declaration_line(line_re, line)
        if matched is None:
            body_lines.append(chunk)
            continue
        name, raw_payload = matched
        found = _find_declaration(name.upper(), skills)
        if found is None:
            body_lines.append(chunk)
            continue
        skill_name, skill_dir, decl = found
        if raw_payload is None and decl.payload != "none":
            # Only payload: none declarations may omit the colon.
            body_lines.append(chunk)
            continue
        payload_obj, mark = _parse_payload(
            decl, raw_payload or "", full_line=line
        )
        if allowed_set is not None and skill_name not in allowed_set:
            mark = "not_allowed"
        declared.append(
            DeclaredLine(
                skill=skill_name,
                skill_dir=skill_dir,
                declaration=decl,
                payload=payload_obj,
                raw=line,
                mark=mark,
            )
        )

    return "".join(body_lines), declared


def check_declarations(
    skills: dict[str, SkillMeta],
    *,
    provided: Collection[str],
) -> None:
    """Validate declaration metadata; raise DeclarationError with all reasons."""
    reasons: list[str] = []
    provided_set = frozenset(provided)
    seen_names: dict[str, str] = {}

    for skill_name, meta in skills.items():
        skill_dir = meta.path.parent
        for decl in meta.declarations:
            if decl.name in seen_names:
                reasons.append(
                    f"duplicate declaration name {decl.name!r}: "
                    f"{seen_names[decl.name]!r} and {skill_name!r}"
                )
            else:
                seen_names[decl.name] = skill_name

            for need in decl.needs:
                if need not in provided_set:
                    reasons.append(
                        f"skill {skill_name!r}: declaration {decl.name!r} "
                        f"needs unknown context key {need!r}"
                    )

            for i, arg in enumerate(decl.run):
                if not is_path_like_arg(arg, index=i):
                    continue
                if Path(arg).is_absolute():
                    continue
                if not (skill_dir / arg).is_file():
                    reasons.append(
                        f"skill {skill_name!r}: declaration {decl.name!r} "
                        f"run missing file {arg!r}"
                    )

    if reasons:
        raise DeclarationError(reasons)


def run_declaration(
    line: DeclaredLine,
    *,
    context: dict,
    jobs_dir: Path,
    exec_done_dir: Path,
    timeout: float,
    idempotency_key: str,
    approved: bool = False,
) -> DeclarationResult:
    """Enqueue one declaration handler as a shell job and return the parsed outcome."""
    if line.mark == "not_allowed":
        return DeclarationResult(status="not_allowed")
    if line.mark == "unreadable":
        return DeclarationResult(status="unreadable", detail="unreadable payload")
    if line.declaration.approval and not approved:
        return DeclarationResult(
            status="needs_approval",
            detail="approval required",
        )

    if not line.declaration.run:
        return DeclarationResult(
            status="failed",
            detail=f"declaration {line.declaration.name} has no run",
        )

    input_dir = jobs_dir / "declarations"
    input_stem = hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()
    input_path = input_dir / f"{input_stem}.json"
    command = build_run_command(
        line.declaration.run,
        line.skill_dir,
        (str(input_path),),
    )

    input_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        input_path,
        json.dumps(
            {
                "name": line.declaration.name,
                "payload": line.payload,
                "context": context,
            },
            ensure_ascii=False,
        )
        + "\n",
    )

    from mltgnt.bridges.ghdag_bridge import run_job

    job_outcome = run_job(
        command,
        "shell",
        "bash",
        timeout,
        idempotency_key,
        jobs_dir,
        exec_done_dir,
    )
    if job_outcome.outcome != "ok":
        detail = job_outcome.code or ""
        if job_outcome.outcome == "failed" and job_outcome.detail:
            detail = f"{job_outcome.code}: {job_outcome.detail}"
        return DeclarationResult(status="failed", detail=detail)

    stripped = (job_outcome.body or "").strip()
    if not stripped:
        return DeclarationResult(status="failed", detail="empty stdout")

    try:
        data = json.loads(stripped)
    except (TypeError, ValueError) as e:
        return DeclarationResult(status="failed", detail=str(e))

    if not isinstance(data, dict):
        return DeclarationResult(status="failed", detail="stdout is not a JSON object")

    text = data.get("text", "")
    if text is not None and not isinstance(text, str):
        return DeclarationResult(status="failed", detail="text must be a string")

    artifacts_raw = data.get("artifacts")
    if artifacts_raw is None:
        artifacts_raw = []
    if not isinstance(artifacts_raw, list) or not all(
        isinstance(a, str) for a in artifacts_raw
    ):
        return DeclarationResult(status="failed", detail="artifacts must be a list of strings")

    return DeclarationResult(
        status="done",
        text=text or "",
        artifacts=tuple(artifacts_raw),
    )


def parse_declaration_item(item: dict) -> Declaration:
    """Parse one frontmatter declarations[] entry; raises ValueError on invalid shape."""
    if not isinstance(item, dict):
        raise ValueError(f"declaration entry must be a mapping: {item!r}")
    name = item.get("name")
    if not isinstance(name, str) or not _DECL_NAME_RE.match(name):
        raise ValueError(f"declaration name must match ^[A-Z][A-Z0-9_]*$: {name!r}")
    payload = item.get("payload", "none")
    if not isinstance(payload, str) or payload not in _ALLOWED_PAYLOADS:
        raise ValueError(f"declaration payload must be none, text, or json: {payload!r}")
    if "run" in item:
        run_tuple = parse_run_frontmatter(item.get("run"))
    else:
        run_tuple = ()
    if not run_tuple:
        if item.get("approval") is True:
            raise ValueError(
                f"declaration {name!r} with approval requires run commands"
            )
        needs_raw_check = item.get("needs", [])
        if needs_raw_check:
            raise ValueError(
                f"declaration {name!r} with needs requires run commands"
            )
    needs_raw = item.get("needs", [])
    if needs_raw is None:
        needs_raw = []
    if not isinstance(needs_raw, list) or not all(isinstance(x, str) for x in needs_raw):
        raise ValueError(f"declaration needs must be a list of strings: {needs_raw!r}")
    approval_raw = item.get("approval", False)
    if not isinstance(approval_raw, bool):
        raise ValueError(
            f"declaration approval must be true or false: {approval_raw!r}"
        )
    memory_raw = item.get("memory", False)
    if not isinstance(memory_raw, bool):
        raise DeclarationError(
            [f"declaration {name!r} memory must be true or false: {memory_raw!r}"],
            hint="use `memory: true` or `memory: false`",
        )
    if memory_raw and payload != "text":
        raise DeclarationError(
            [f"declaration {name!r} with memory requires payload: text (got {payload!r})"],
            hint="set `payload: text` on the declaration",
        )
    if memory_raw and run_tuple:
        raise DeclarationError(
            [f"declaration {name!r} with memory must not have run"],
            hint=(
                "remove `run`, or use a separate declaration; a line with `run` "
                "is consumed by its handler and never reaches the recording step"
            ),
        )
    continue_raw = item.get("continue_turn", False)
    if not isinstance(continue_raw, bool):
        raise DeclarationError(
            [f"declaration {name!r} continue_turn must be true or false: {continue_raw!r}"],
            hint="use `continue_turn: true` or `continue_turn: false`",
        )
    if continue_raw and approval_raw is not True:
        raise DeclarationError(
            [f"declaration {name!r} with continue_turn requires approval: true"],
            hint=(
                "set `approval: true` on the declaration, or remove `continue_turn`; "
                "a follow-up turn starts only after a person approves"
            ),
        )
    return Declaration(
        name=name,
        run=run_tuple,
        payload=payload,
        needs=tuple(needs_raw),
        approval=approval_raw,
        memory=memory_raw,
        continue_turn=continue_raw,
    )


def parse_declarations_frontmatter(raw: Any) -> list[Declaration]:
    """Parse frontmatter declarations key; raises ValueError on invalid shape."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"declarations field must be a list: {raw!r}")
    decls = [parse_declaration_item(item) for item in raw]
    memory_names = [d.name for d in decls if d.memory]
    if len(memory_names) > 1:
        raise DeclarationError(
            [
                "only one declaration may have memory: true, found: "
                + ", ".join(repr(n) for n in memory_names)
            ],
            hint="keep `memory: true` on one entry",
        )
    return decls

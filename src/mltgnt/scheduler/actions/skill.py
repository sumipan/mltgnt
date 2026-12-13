from __future__ import annotations

import fnmatch
import json
import re
import shlex
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from collections.abc import Callable
from typing import Any

from zoneinfo import ZoneInfo

from mltgnt.scheduler.fanout import fanout_prompt_suffix
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.models import ExitStatus, SkillMeta, SkillRunResult
from mltgnt.skill.outcome import Outcome

_STATUS_MARKER_RE = re.compile(r"^PIPELINE_STATUS:\s*(\S+)\s*$")
_ARGUMENTS_PLACEHOLDER_RE = re.compile(r"\$ARGUMENTS\b")

PIPELINE_STATUS_PLAIN_TOKEN_HINT = (
    "Use PIPELINE_STATUS: <value> when the marker is a plain token. "
    "When an expected marker ends with ':', put the reason after the "
    "colon on the same line. Do not rewrite the reply body."
)


def _declaration_context(
    job: ScheduleJob,
    fired_at: datetime,
    host_context: Callable[[ScheduleJob, datetime], dict[str, Any]] | None,
) -> tuple[dict[str, Any] | None, str]:
    """Return (context, "") or (None, error message)."""
    context: dict[str, Any] = {
        "job_id": job.id,
        "fired_at": fired_at.isoformat(),
    }
    persona_raw = job.action_args.get("persona")
    persona_name = str(persona_raw).strip() if persona_raw else ""
    if not persona_name and job.persona:
        persona_name = str(job.persona).strip()
    if persona_name:
        context["persona_name"] = persona_name
    if host_context is not None:
        try:
            host_ret = host_context(job, fired_at)
        except Exception as e:
            err_text = str(e)
            first_line = (
                err_text.splitlines()[0]
                if err_text.strip()
                else type(e).__name__
            )
            return None, (
                f"job {job.id}: declaration_context failed: {first_line}"
            )
        if not isinstance(host_ret, dict):
            return None, (
                f"job {job.id}: declaration_context must return dict, "
                f"got {type(host_ret).__name__}"
            )
        context.update(host_ret)
    return context, ""


def _checked_declaration_context(
    job: ScheduleJob,
    skill_name: str,
    meta: SkillMeta,
    fired_at: datetime,
    host_context: Callable[[ScheduleJob, datetime], dict[str, Any]] | None,
) -> tuple[dict[str, Any] | None, str]:
    if not meta.declarations:
        return None, ""
    context, err = _declaration_context(job, fired_at, host_context)
    if err:
        return None, err
    from mltgnt.skill.declarations import DeclarationError, check_declarations

    try:
        check_declarations({skill_name: meta}, provided=frozenset(context))
    except DeclarationError as e:
        return None, f"job {job.id}: {e}"
    return context, ""


def _process_scheduler_declarations(
    job: ScheduleJob,
    *,
    skill_name: str,
    meta: SkillMeta,
    msg: str,
    fired_at: datetime,
    repo_root: Path,
    context: dict[str, Any],
    keep_approval_lines: bool = False,
) -> tuple[bool, str]:
    """Run declaration handlers on LLM output; return updated job message."""
    from mltgnt.skill.declarations import run_declaration, split_declarations

    body, lines = split_declarations(msg, {skill_name: meta})
    if not lines:
        return True, msg
    jobs_dir = repo_root / "jobs"
    exec_done_dir = jobs_dir / "done"
    timeout = float(job.timeout_seconds or 120)
    extras: list[str] = []

    for i, line in enumerate(lines):
        if not line.declaration.run:
            extras.append(line.raw)
            continue
        idem = f"scheduler:{job.id}:{fired_at.isoformat()}:decl:{i}"
        result = run_declaration(
            line,
            context=context,
            jobs_dir=jobs_dir,
            exec_done_dir=exec_done_dir,
            timeout=timeout,
            idempotency_key=idem,
        )
        if result.status == "failed":
            return (
                False,
                f"job {job.id}: declaration {line.declaration.name} "
                f"failed: {result.detail}",
            )
        if result.status == "needs_approval":
            if keep_approval_lines:
                extras.append(line.raw)
            else:
                extras.append(
                    f"{line.declaration.name}: not run (approval required)"
                )
                _write_declaration_approval_audit(
                    repo_root / "jobs" / "audit.jsonl",
                    skill_name=skill_name,
                    job_id=job.id,
                    declaration=line.declaration.name,
                )
        elif result.status == "unreadable":
            extras.append(f"{line.declaration.name}: unreadable payload")
        elif result.status == "done" and result.text:
            extras.append(result.text)

    out = body.rstrip()
    if extras:
        joined = "\n\n".join(extras)
        out = f"{out}\n\n{joined}" if out else joined
    return True, out


def _snapshot_writes(patterns: list[str], repo_root: Path) -> dict[str, float]:
    result: dict[str, float] = {}
    scanned: set[Path] = set()
    for pattern in patterns:
        # Find the non-wildcard prefix directory to scan broadly
        dir_parts: list[str] = []
        for part in Path(pattern).parts:
            if any(c in part for c in "*?["):
                break
            dir_parts.append(part)
        scan_dir = repo_root.joinpath(*dir_parts) if dir_parts else repo_root
        if scan_dir in scanned or not scan_dir.is_dir():
            continue
        scanned.add(scan_dir)
        for p in scan_dir.iterdir():
            if p.is_file():
                rel = str(p.relative_to(repo_root))
                result[rel] = p.stat().st_mtime
    return result


def _compute_write_diff(
    before: dict[str, float],
    after: dict[str, float],
) -> list[str]:
    changed = []
    for key, mtime in after.items():
        if key not in before or before[key] != mtime:
            changed.append(key)
    return changed


def _write_declaration_approval_audit(
    audit_path: Path,
    *,
    skill_name: str,
    job_id: str,
    declaration: str,
) -> None:
    record = {
        "schema_version": 1,
        "event_type": "declaration_needs_approval",
        "timestamp": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "skill_name": skill_name,
        "job_id": job_id,
        "declaration": declaration,
    }
    try:
        with audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"declaration_approval_audit: write failed: {e}", file=sys.stderr)


def _write_side_effect_audit(
    audit_path: Path,
    *,
    skill_name: str,
    job_id: str,
    declared_writes: list[str],
    actual_writes: list[str],
) -> None:
    all_covered = all(
        any(fnmatch.fnmatch(f, pat) for pat in declared_writes)
        for f in actual_writes
    ) if actual_writes else True

    record = {
        "schema_version": 1,
        "event_type": "side_effect_audit",
        "timestamp": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "skill_name": skill_name,
        "job_id": job_id,
        "declared_writes": declared_writes,
        "actual_writes": actual_writes,
        "all_declared_covered": all_covered,
    }
    try:
        with audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"side_effect_audit: write failed: {e}", file=sys.stderr)


def _audit_stats_from_extra_context(extra_context: str | None) -> tuple[int, int]:
    """Compute knowledge paragraph count and memory bytes for audit from extra_context."""
    if not extra_context:
        return 0, 0
    knowledge_count = 0
    memory_bytes = 0
    remainder = extra_context
    mem_header = "### Memory (tail)\n\n"
    if mem_header in remainder:
        before, memory_text = remainder.split(mem_header, 1)
        memory_bytes = len(memory_text.encode("utf-8"))
        remainder = before.rstrip("\n")
    if remainder.startswith("### knowledge"):
        parts = remainder.split("\n\n", 1)
        if len(parts) == 2:
            knowledge_text = parts[1]
            knowledge_count = len([p for p in knowledge_text.split("\n\n") if p.strip()])
    return knowledge_count, memory_bytes


def _write_context_injection_audit(
    audit_path: Path,
    *,
    skill_name: str,
    job_id: str,
    knowledge_count: int,
    memory_bytes: int,
) -> None:
    record = {
        "schema_version": 1,
        "event_type": "context_injection",
        "timestamp": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "skill_name": skill_name,
        "job_id": job_id,
        "knowledge_count": knowledge_count,
        "memory_bytes": memory_bytes,
    }
    try:
        with audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"context_injection_audit: write failed: {e}", file=sys.stderr)


def _determine_exit_code(ok: bool, msg: str) -> int:
    if ok:
        if "PIPELINE_STATUS: ALREADY_APPLIED" in msg:
            return ExitStatus.ALREADY_APPLIED
        return ExitStatus.SUCCESS
    if "PIPELINE_STATUS: INVALID_STATE" in msg:
        return ExitStatus.INVALID_STATE
    return ExitStatus.USAGE_ERROR


def _extract_status_marker(
    msg: str, expected_markers: list[str]
) -> str | None:
    """Extract a status marker from the first 3 and last 3 lines of msg.

    Pass 1: ``PIPELINE_STATUS: <value>`` (prefer last when multiple).
    Pass 2: Only if Pass 1 misses, match declared bare marker lines (prefer first).
    """
    lines = msg.splitlines()
    if not lines:
        return None
    head = lines[:3]
    tail = lines[-3:] if len(lines) > 3 else []
    scan = head + tail

    found: str | None = None
    for line in scan:
        m = _STATUS_MARKER_RE.match(line)
        if m:
            found = m.group(1)
    if found is not None:
        return found

    if not expected_markers:
        return None
    for line in scan:
        stripped = line.strip()
        for decl in expected_markers:
            if decl.endswith(":"):
                if stripped.startswith(decl):
                    return stripped
            elif stripped == decl:
                return stripped
    return None


def _matches_expected(marker: str, expected_markers: list[str]) -> bool:
    """Whether the extracted marker matches any of expected_markers."""
    if marker == "SKIPPED":
        return True
    if marker == "REJECTED" or marker.startswith("REJECTED:"):
        return True
    for decl in expected_markers:
        if decl.endswith(":"):
            if marker.startswith(decl):
                return True
        elif marker == decl:
            return True
    return False


def _contract_violation_diagnostics(diagnostics: list[str]) -> bool:
    return any(d.startswith("contract_violation:") for d in diagnostics)


def _build_marker_repair_prompt(
    first_reply: str,
    diagnostics: list[str],
    expected_markers: list[str],
) -> str:
    violation_detail = ""
    got = "<absent>"
    for d in diagnostics:
        if d.startswith("contract_violation:"):
            violation_detail = d.removeprefix("contract_violation:").strip()
        elif d.startswith("violated_marker="):
            got = d.removeprefix("violated_marker=").strip()
        elif d.startswith("marker=<absent>"):
            got = "<absent>"
    lines = [
        "The scheduled skill reply below is missing a valid status marker.",
        f"PIPELINE_STATUS_VIOLATION: {violation_detail}",
        f"PIPELINE_STATUS_GOT: {got}",
        f"PIPELINE_STATUS_EXPECTED: {json.dumps(expected_markers, ensure_ascii=False)}",
        "",
        (
            "Choose exactly one marker from the expected list that fits the reply "
            "content. Return only that single line — nothing else."
        ),
        PIPELINE_STATUS_PLAIN_TOKEN_HINT,
        "",
        "<<<REPLY",
        first_reply.rstrip("\n"),
        "REPLY>>>",
    ]
    return "\n".join(lines) + "\n"


def _compose_repaired_reply(
    first_reply: str,
    repair_reply: str,
    expected_markers: list[str],
) -> str | None:
    marker = _extract_status_marker(repair_reply, expected_markers)
    if marker is None or not _matches_expected(marker, expected_markers):
        return None
    for line in repair_reply.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        line_marker = _extract_status_marker(stripped, expected_markers)
        if line_marker is not None and _matches_expected(line_marker, expected_markers):
            base = first_reply.rstrip("\n")
            return f"{base}\n{stripped}" if base else stripped
    return None


def _append_marker_repair_audit(
    diagnostics: list[str],
    first_attempt_diagnostics: list[str],
    repaired_marker: str | None,
) -> list[str]:
    out = list(diagnostics)
    out.append("marker_repair=1")
    for d in first_attempt_diagnostics:
        if (
            d.startswith("contract_violation:")
            or d.startswith("violated_marker=")
            or d.startswith("marker=<absent>")
        ):
            out.append(f"first_attempt: {d}")
    if repaired_marker is not None:
        out.append(f"repaired_marker={repaired_marker}")
    else:
        out.append("repaired_marker=<absent>")
    return out


def _resolve_exit_code(
    ok: bool,
    msg: str,
    expected_markers: list[str],
    *,
    enforce: bool = False,
) -> tuple[int, list[str]]:
    """If expected_markers is set, match markers. Enforce only when enforce=True."""
    if expected_markers:
        marker = _extract_status_marker(msg, expected_markers)
        if marker is None:
            exit_code = (
                ExitStatus.CONTRACT_VIOLATION
                if enforce
                else _determine_exit_code(ok, msg)
            )
            diagnostics = [
                f"exit_code={exit_code}",
                "marker=<absent>",
                "contract_violation: PIPELINE_STATUS marker missing",
                f"expected_markers={expected_markers}",
            ]
            return exit_code, diagnostics
        if not _matches_expected(marker, expected_markers):
            exit_code = (
                ExitStatus.CONTRACT_VIOLATION
                if enforce
                else _determine_exit_code(ok, msg)
            )
            diagnostics = [
                f"exit_code={exit_code}",
                f"violated_marker={marker}",
                "contract_violation: undeclared PIPELINE_STATUS marker",
                f"expected_markers={expected_markers}",
            ]
            return exit_code, diagnostics
        exit_code = _determine_exit_code(ok, msg)
        return exit_code, [
            f"exit_code={exit_code}",
            f"marker={marker}",
        ]

    exit_code = _determine_exit_code(ok, msg)
    marker = _extract_status_marker(msg, expected_markers)
    diagnostics = [f"exit_code={exit_code}"]
    if marker is not None:
        diagnostics.append(f"marker={marker}")
    return exit_code, diagnostics


def _write_fanout_audit(
    audit_path: Path,
    *,
    skill_name: str,
    job_id: str,
    children: int | None,
    ok: bool,
) -> None:
    record = {
        "schema_version": 1,
        "event_type": "skill_fanout",
        "timestamp": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "skill_name": skill_name,
        "job_id": job_id,
        "children": children,
        "ok": ok,
    }
    try:
        with audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"skill_fanout_audit: write failed: {e}", file=sys.stderr)


def _log_status_line_warning(
    *,
    meta: SkillMeta,
    msg: str,
    repo_root: Path,
    skill_name: str,
    job_id: str,
) -> None:
    from mltgnt.skill.declarations import split_declarations
    from mltgnt.skill.signals import split_status_lines, status_markers_of

    markers = status_markers_of(meta)
    if not markers:
        return
    body_for_status, _ = split_declarations(msg, {meta.name: meta})
    split = split_status_lines(body_for_status, markers)
    if split.status == "SKIPPED" or not split.violation:
        return
    print(f"scheduler skill status: {split.violation}", file=sys.stderr)
    diagnostics = [
        f"status_warning: {split.violation}",
        f"expected_markers={markers}",
    ]
    audit_path = repo_root / "jobs" / "audit.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    _write_skill_result_audit(
        audit_path,
        skill_name=skill_name,
        job_id=job_id,
        exit_code=ExitStatus.SUCCESS,
        diagnostics=diagnostics,
    )


def _write_skill_result_audit(
    audit_path: Path,
    *,
    skill_name: str,
    job_id: str,
    exit_code: int,
    diagnostics: list[str],
) -> None:
    record = {
        "schema_version": 1,
        "event_type": "skill_result",
        "timestamp": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(),
        "skill_name": skill_name,
        "job_id": job_id,
        "exit_code": exit_code,
        "diagnostics": diagnostics,
    }
    try:
        with audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"skill_result_audit: write failed: {e}", file=sys.stderr)


def _write_upstream_file(
    job: ScheduleJob,
    repo_root: Path,
    request_id: str,
) -> Path | None:
    """Write chained upstream output for script-only skills, or return None."""
    raw = job.upstream_output
    if raw is None or not str(raw).strip():
        return None
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", job.id)
    upstream_dir = repo_root / "jobs" / "upstream"
    upstream_dir.mkdir(parents=True, exist_ok=True)
    path = upstream_dir / f"{safe_id}-{request_id}.txt"
    text = raw if isinstance(raw, str) else str(raw)
    path.write_text(text, encoding="utf-8")
    return path


def _resolve_task_timeout_sec(job_id: str, raw: object) -> float | None:
    """Return a positive task timeout from action_args, or None."""
    if raw is None:
        return None
    if not isinstance(raw, bool) and isinstance(raw, (int, float)) and raw > 0:
        return float(raw)
    print(
        f"scheduler: job {job_id}: ignoring invalid action_args.task_timeout_sec={raw!r}",
        file=sys.stderr,
    )
    return None


@dataclass
class _SkillJobParts:
    skill_name: str
    meta: SkillMeta
    aa: dict[str, Any]
    task_timeout_sec: float | None


def _resolve_skill_job_parts(
    job: ScheduleJob,
    skill_registry: dict[str, Any],
) -> tuple[_SkillJobParts | None, str]:
    aa = job.action_args
    skill_name = aa.get("skill")
    if not skill_name:
        return None, f"job {job.id}: action_args.skill is not set"
    meta = skill_registry.get(skill_name)
    if meta is None:
        return None, f"Skill not found: {skill_name}"
    task_timeout_sec = _resolve_task_timeout_sec(job.id, aa.get("task_timeout_sec"))
    return _SkillJobParts(skill_name, meta, aa, task_timeout_sec), ""


@dataclass
class _SkillPersonaContext:
    persona: Any | None
    engine: str
    model: str | None
    context_persona_name: str
    chat_persona_name: str


def _resolve_skill_persona_context(
    job: ScheduleJob,
    aa: dict[str, Any],
    persona_dir: Path,
) -> tuple[_SkillPersonaContext | None, str]:
    from mltgnt.persona.schema import system_default_engine

    persona_name = aa.get("persona")
    if persona_name:
        from mltgnt.persona import load_persona

        try:
            persona = load_persona(persona_name, persona_dir=persona_dir)
        except FileNotFoundError as e:
            return None, f"Persona file not found: {e}"
        except Exception as e:
            return None, f"Persona load failed {persona_name}: {e}"
        engine = aa.get("engine") or (persona.fm.engine or None)
        model = aa.get("model") or (persona.fm.model or None)
        return (
            _SkillPersonaContext(persona, engine, model, persona_name, persona.name),
            "",
        )
    if aa.get("enable_pipeline", False):
        return (
            None,
            f"job {job.id}: action_args.enable_pipeline requires action_args.persona",
        )
    memory_max_raw = aa.get("memory_max_bytes", 0)
    if (
        not isinstance(memory_max_raw, bool)
        and isinstance(memory_max_raw, (int, float))
        and memory_max_raw > 0
    ):
        return (
            None,
            f"job {job.id}: action_args.memory_max_bytes requires action_args.persona",
        )
    return (
        _SkillPersonaContext(
            None,
            aa.get("engine") or system_default_engine(),
            aa.get("model") or None,
            "",
            "",
        ),
        "",
    )


def _build_script_skill_command(
    job: ScheduleJob,
    meta: SkillMeta,
    aa: dict[str, Any],
    repo_root: Path,
) -> tuple[tuple[str, str] | None, str]:
    """Return ((command, request_id), err) where err is \"\" on success."""
    from mltgnt.skill.declarations import build_run_command

    argv_raw = aa.get("argv")
    if argv_raw is None:
        argv_tuple: tuple[str, ...] = ()
    elif isinstance(argv_raw, list) and all(isinstance(x, str) for x in argv_raw):
        argv_tuple = tuple(argv_raw)
    else:
        return None, f"job {job.id}: action_args.argv must be a list of strings"
    try:
        command = build_run_command(meta.run, meta.path.parent, argv_tuple)
    except ValueError as e:
        return None, f"job {job.id}: {e}"
    request_id = str(uuid.uuid4())
    upstream_path = _write_upstream_file(job, repo_root, request_id)
    if upstream_path is not None:
        command = (
            f"MLTGNT_UPSTREAM_FILE={shlex.quote(str(upstream_path))} "
            f"{command}"
        )
    return (command, request_id), ""


@dataclass
class _LlmSkillPrep:
    skill_file: Any
    argv_str: str
    extra_context: str | None
    knowledge_count_audit: int
    memory_bytes_audit: int
    knowledge_count_cfg: int
    memory_max_bytes_cfg: int
    memory_exclude_source_tags_cfg: list[str] | None
    run_output: SkillRunResult
    prompt: str
    resolved_model: str | None
    decl_context: dict[str, Any] | None
    fired_at: datetime


def _prepare_llm_skill_run(
    job: ScheduleJob,
    *,
    meta: SkillMeta,
    skill_name: str,
    aa: dict[str, Any],
    persona_ctx: _SkillPersonaContext,
    repo_root: Path,
    default_tz: str,
    declaration_context: Callable[[ScheduleJob, datetime], dict[str, Any]] | None,
) -> tuple[_LlmSkillPrep | None, str]:
    from mltgnt.interfaces.types import ChatInput, Message
    from mltgnt.skill import load
    from mltgnt.skill import runner as skill_runner
    from mltgnt.skill.context import build_extra_context

    skill_file = load(meta)
    argv_str = _pipeline_argv(job)
    knowledge_count_cfg = aa.get("knowledge_count", 0)
    memory_max_bytes_cfg = aa.get("memory_max_bytes", 0)
    memory_exclude_source_tags_cfg = aa.get("memory_exclude_source_tags")
    extra_context = build_extra_context(
        meta,
        repo_root,
        persona_ctx.context_persona_name,
        knowledge_count=knowledge_count_cfg,
        memory_max_bytes=memory_max_bytes_cfg,
        memory_exclude_source_tags=memory_exclude_source_tags_cfg,
    )
    knowledge_count_audit, memory_bytes_audit = _audit_stats_from_extra_context(
        extra_context
    )
    chat_input = ChatInput(
        source="scheduler",
        session_key=job.id,
        messages=[Message(role="user", content=argv_str or "")],
        persona_name=persona_ctx.chat_persona_name,
        model=persona_ctx.model,
    )
    run_output = skill_runner.run(
        skill_file,
        persona_ctx.persona,
        argv_str,
        chat_input,
        extra_context=extra_context,
    )
    prompt = next(
        m["content"] for m in run_output.chat_input.messages if m["role"] == "system"
    )
    resolved_model = run_output.chat_input.model
    upstream_output = (getattr(job, "upstream_output", None) or "").strip()
    if upstream_output and not _ARGUMENTS_PLACEHOLDER_RE.search(skill_file.body):
        prompt = f"{prompt}\n\n## Upstream output\n\n{upstream_output}"

    permission = aa.get("permission")
    if aa.get("enable_fanout", False):
        perm_for_fanout = permission if isinstance(permission, str) else None
        prompt = prompt + fanout_prompt_suffix(perm_for_fanout)

    fired_at = datetime.now(ZoneInfo(default_tz))
    decl_context, err = _checked_declaration_context(
        job, skill_name, meta, fired_at, declaration_context
    )
    if err:
        return None, err

    return (
        _LlmSkillPrep(
            skill_file=skill_file,
            argv_str=argv_str,
            extra_context=extra_context,
            knowledge_count_audit=knowledge_count_audit,
            memory_bytes_audit=memory_bytes_audit,
            knowledge_count_cfg=knowledge_count_cfg,
            memory_max_bytes_cfg=memory_max_bytes_cfg,
            memory_exclude_source_tags_cfg=memory_exclude_source_tags_cfg,
            run_output=run_output,
            prompt=prompt,
            resolved_model=resolved_model,
            decl_context=decl_context,
            fired_at=fired_at,
        ),
        "",
    )


def _write_llm_skill_post_run_audits(
    *,
    repo_root: Path,
    skill_name: str,
    job_id: str,
    knowledge_count_audit: int,
    memory_bytes_audit: int,
    ok: bool,
    msg: str,
    expected_markers: list[str],
    enforce: bool,
    first_attempt_diagnostics: list[str] | None,
    repaired_marker_audit: str | None,
) -> tuple[int, list[str]]:
    exit_code, diagnostics = _resolve_exit_code(
        ok, msg, expected_markers, enforce=enforce
    )
    if first_attempt_diagnostics is not None:
        diagnostics = _append_marker_repair_audit(
            diagnostics, first_attempt_diagnostics, repaired_marker_audit
        )
    audit_path = repo_root / "jobs" / "audit.jsonl"
    if knowledge_count_audit > 0 or memory_bytes_audit > 0:
        _write_context_injection_audit(
            audit_path,
            skill_name=skill_name,
            job_id=job_id,
            knowledge_count=knowledge_count_audit,
            memory_bytes=memory_bytes_audit,
        )
    _write_skill_result_audit(
        audit_path,
        skill_name=skill_name,
        job_id=job_id,
        exit_code=exit_code,
        diagnostics=diagnostics,
    )
    return exit_code, diagnostics


def run_approved_declaration(
    job: ScheduleJob,
    line: Any,
    *,
    idempotency_key: str,
    repo_root: Path,
    default_tz: str,
    declaration_context: Callable[[ScheduleJob, datetime], dict[str, Any]] | None = None,
) -> Any:
    from mltgnt.skill.declarations import DeclarationResult, run_declaration

    fired_at = datetime.now(ZoneInfo(default_tz))
    context, err = _declaration_context(job, fired_at, declaration_context)
    if err:
        return DeclarationResult(status="failed", detail=err)
    return run_declaration(
        line,
        context=context,
        jobs_dir=repo_root / "jobs",
        exec_done_dir=repo_root / "jobs" / "done",
        timeout=float(job.timeout_seconds or 120),
        idempotency_key=idempotency_key,
        approved=True,
    )


def run_skill_action(
    job: ScheduleJob,
    *,
    persona_dir: Path,
    skill_registry: dict[str, Any],
    default_tz: str,
    repo_root: Path,
    declaration_context: Callable[[ScheduleJob, datetime], dict[str, Any]] | None = None,
    keep_approval_lines: bool = False,
) -> tuple[bool, str]:
    """Run the skill action; return (success, message).

    Chained upstream output (``ScheduleJob.upstream_output``): LLM skills —
    it fills ``$ARGUMENTS``; when the skill body has no ``$ARGUMENTS``, it goes
    into an ``## Upstream output`` section appended to the instruction.
    Script-only skills (``SkillMeta.run``) get a UTF-8 file under ``jobs/upstream/``
    and the path in ``MLTGNT_UPSTREAM_FILE`` prepended to the shell command (raw
    bytes, no stripping when writing).
    """
    parts, err = _resolve_skill_job_parts(job, skill_registry)
    if parts is None:
        return False, err
    skill_name, meta, aa, task_timeout_sec = (
        parts.skill_name,
        parts.meta,
        parts.aa,
        parts.task_timeout_sec,
    )

    if meta.run:
        from mltgnt.bridges.ghdag_bridge import enqueue_and_wait

        built, err = _build_script_skill_command(job, meta, aa, repo_root)
        if built is None:
            return False, err
        command, request_id = built
        ok, msg = enqueue_and_wait(
            command,
            "shell",
            "bash",
            job.timeout_seconds or 120,
            f"scheduler:{job.id}:{datetime.now(ZoneInfo(default_tz)).isoformat()}",
            repo_root / "jobs",
            repo_root / "jobs" / "done",
            request_id=request_id,
            task_timeout_sec=task_timeout_sec,
        )
        if ok:
            _log_status_line_warning(
                meta=meta,
                msg=msg,
                repo_root=repo_root,
                skill_name=skill_name,
                job_id=job.id,
            )
        return ok, msg

    persona_ctx, perr = _resolve_skill_persona_context(job, aa, persona_dir)
    if persona_ctx is None:
        return False, perr

    prep, perr = _prepare_llm_skill_run(
        job,
        meta=meta,
        skill_name=skill_name,
        aa=aa,
        persona_ctx=persona_ctx,
        repo_root=repo_root,
        default_tz=default_tz,
        declaration_context=declaration_context,
    )
    if prep is None:
        return False, perr

    run_output = prep.run_output
    decl_context = prep.decl_context
    fired_at = prep.fired_at
    permission = aa.get("permission")

    if aa.get("enable_pipeline", False):
        return _run_pipeline_action(
            job,
            argv_str=prep.argv_str,
            engine=persona_ctx.engine,
            resolved_model=prep.resolved_model,
            persona=persona_ctx.persona,
            skill_registry=skill_registry,
            repo_root=repo_root,
            default_tz=default_tz,
            knowledge_count_cfg=prep.knowledge_count_cfg,
            memory_max_bytes_cfg=prep.memory_max_bytes_cfg,
            memory_exclude_source_tags_cfg=prep.memory_exclude_source_tags_cfg,
            knowledge_count_audit=prep.knowledge_count_audit,
            memory_bytes_audit=prep.memory_bytes_audit,
            skill_name=skill_name,
            permission=permission,
            task_timeout_sec=task_timeout_sec,
        )

    from mltgnt.bridges.ghdag_bridge import enqueue_and_wait

    prompt = prep.prompt
    write_patterns = meta.side_effects.writes if meta.side_effects else []
    before = _snapshot_writes(write_patterns, repo_root) if write_patterns else {}

    enforce = bool(aa.get("enforce_status_markers", True))
    expected_markers = run_output.expected_markers
    base_idem = f"scheduler:{job.id}:{fired_at.isoformat()}"
    request_id = str(uuid.uuid4())
    ok, msg = enqueue_and_wait(
        prompt=prompt,
        engine=persona_ctx.engine,
        model=prep.resolved_model,
        timeout=job.timeout_seconds or 120,
        idempotency_key=base_idem,
        jobs_dir=repo_root / "jobs",
        exec_done_dir=repo_root / "jobs" / "done",
        request_id=request_id,
        permission=permission,
        run_result=run_output if aa.get("result_frontmatter", False) else None,
        task_timeout_sec=task_timeout_sec,
    )

    first_attempt_diagnostics: list[str] | None = None
    repaired_marker_audit: str | None = None
    _, first_diag = _resolve_exit_code(
        ok, msg, expected_markers, enforce=False
    )
    if (
        enforce
        and ok
        and expected_markers
        and _contract_violation_diagnostics(first_diag)
    ):
        first_attempt_diagnostics = first_diag
        first_reply = msg
        repair_prompt = _build_marker_repair_prompt(
            first_reply, first_diag, expected_markers
        )
        request_id = str(uuid.uuid4())
        repair_ok, repair_msg = enqueue_and_wait(
            prompt=repair_prompt,
            engine=persona_ctx.engine,
            model=prep.resolved_model,
            timeout=job.timeout_seconds or 120,
            idempotency_key=f"{base_idem}:marker_repair",
            jobs_dir=repo_root / "jobs",
            exec_done_dir=repo_root / "jobs" / "done",
            request_id=request_id,
            permission="text_only",
            run_result=None,
            task_timeout_sec=task_timeout_sec,
        )
        if repair_ok:
            composed = _compose_repaired_reply(
                first_reply, repair_msg, expected_markers
            )
            if composed is not None:
                repaired_marker_audit = _extract_status_marker(
                    repair_msg, expected_markers
                )
                msg = composed
            else:
                repaired_marker_audit = None
        else:
            repaired_marker_audit = None

    if write_patterns:
        after = _snapshot_writes(write_patterns, repo_root)
        actual = _compute_write_diff(before, after)
        _write_side_effect_audit(
            repo_root / "jobs" / "audit.jsonl",
            skill_name=skill_name,
            job_id=job.id,
            declared_writes=write_patterns,
            actual_writes=actual,
        )

    if aa.get("enable_fanout", False):
        audit_path = repo_root / "jobs" / "audit.jsonl"
        if ok:
            from mltgnt.bridges.ghdag_bridge import fanout_children_count

            children = fanout_children_count(msg)
            if children is not None:
                _write_fanout_audit(
                    audit_path,
                    skill_name=skill_name,
                    job_id=job.id,
                    children=children,
                    ok=True,
                )
        elif "FANOUT_CHILD_FAILED" in msg:
            _write_fanout_audit(
                audit_path,
                skill_name=skill_name,
                job_id=job.id,
                children=None,
                ok=False,
            )

    exit_code, diagnostics = _write_llm_skill_post_run_audits(
        repo_root=repo_root,
        skill_name=skill_name,
        job_id=job.id,
        knowledge_count_audit=prep.knowledge_count_audit,
        memory_bytes_audit=prep.memory_bytes_audit,
        ok=ok,
        msg=msg,
        expected_markers=expected_markers,
        enforce=enforce,
        first_attempt_diagnostics=first_attempt_diagnostics,
        repaired_marker_audit=repaired_marker_audit,
    )
    run_output.exit_code = exit_code
    run_output.diagnostics = diagnostics
    run_output.content = msg
    if run_output.exit_code == ExitStatus.SUCCESS:
        if meta.declarations:
            assert decl_context is not None
            ok_decl, msg = _process_scheduler_declarations(
                job,
                skill_name=skill_name,
                meta=meta,
                msg=msg,
                fired_at=fired_at,
                repo_root=repo_root,
                context=decl_context,
                keep_approval_lines=keep_approval_lines,
            )
            if not ok_decl:
                return False, msg
        return True, msg
    if run_output.exit_code == ExitStatus.ALREADY_APPLIED:
        return True, "already_applied"
    if run_output.exit_code == ExitStatus.INVALID_STATE:
        return False, "invalid_state"
    return False, msg


def _run_pipeline_action(
    job: ScheduleJob,
    *,
    argv_str: str,
    engine: str,
    resolved_model: str | None,
    persona: Any,
    skill_registry: dict[str, Any],
    repo_root: Path,
    default_tz: str,
    knowledge_count_cfg: int,
    memory_max_bytes_cfg: int,
    memory_exclude_source_tags_cfg: list[str] | None,
    knowledge_count_audit: int,
    memory_bytes_audit: int,
    skill_name: str,
    permission: str | None,
    task_timeout_sec: float | None = None,
) -> tuple[bool, str]:
    """enable_pipeline: match_pipeline -> compose -> typecheck -> enqueue_dag."""
    import asyncio

    from mltgnt.bridges.ghdag_bridge import compose_pipeline, enqueue_dag, typecheck_dag
    from mltgnt.interfaces.types import ChatInput, Message
    from mltgnt.skill import load
    from mltgnt.skill import runner as skill_runner
    from mltgnt.skill.context import build_extra_context
    from mltgnt.persona.schema import system_default_engine
    from mltgnt.skill.matcher import match_pipeline

    skills = skill_registry
    persona_skills = persona.fm.skills or None
    match_results = asyncio.run(
        match_pipeline(
            argv_str,
            skills,
            persona_skills=persona_skills,
            engine=engine or system_default_engine(),
        )
    )
    steps = compose_pipeline(
        match_results, engine=engine, model=resolved_model
    )

    # Compose each stage prompt from skill body + persona
    for step, mr in zip(steps, match_results):
        assert mr.decisive is not None
        skill_file = load(mr.decisive)
        extra_context = build_extra_context(
            mr.decisive,
            repo_root,
            persona.name,
            knowledge_count=knowledge_count_cfg,
            memory_max_bytes=memory_max_bytes_cfg,
            memory_exclude_source_tags=memory_exclude_source_tags_cfg,
        )
        chat_input = ChatInput(
            source="scheduler",
            session_key=job.id,
            messages=[Message(role="user", content=mr.arguments or "")],
            persona_name=persona.name,
            model=resolved_model,
        )
        run_out = skill_runner.run(
            skill_file, persona, mr.arguments, chat_input, extra_context=extra_context
        )
        step.prompt = next(
            m["content"] for m in run_out.chat_input.messages if m["role"] == "system"
        )
        if run_out.chat_input.model is not None:
            step.model = run_out.chat_input.model

    typecheck_dag(steps, skills)

    fired_at = datetime.now(ZoneInfo(default_tz))
    request_id = str(uuid.uuid4())
    dag_results = enqueue_dag(
        steps,
        timeout=job.timeout_seconds or 120,
        idempotency_key=f"scheduler:{job.id}:{fired_at.isoformat()}:pipeline",
        jobs_dir=repo_root / "jobs",
        exec_done_dir=repo_root / "jobs" / "done",
        request_id=request_id,
        skills=skills,
        permission=permission,
        task_timeout_sec=task_timeout_sec,
    )

    if knowledge_count_audit > 0 or memory_bytes_audit > 0:
        _write_context_injection_audit(
            repo_root / "jobs" / "audit.jsonl",
            skill_name=skill_name,
            job_id=job.id,
            knowledge_count=knowledge_count_audit,
            memory_bytes=memory_bytes_audit,
        )

    for i, (step_ok, step_msg) in enumerate(dag_results):
        if not step_ok:
            return False, f"pipeline: step '{steps[i].id}' failed: {step_msg}"
    final_msg = dag_results[-1][1] if dag_results else ""
    # Check against the job's own skill: the same declarations the scheduler
    # strips with in _spawn_job.
    job_meta = skill_registry.get(skill_name)
    if job_meta is not None:
        _log_status_line_warning(
            meta=job_meta,
            msg=final_msg,
            repo_root=repo_root,
            skill_name=skill_name,
            job_id=job.id,
        )
    return True, final_msg


def _append_pipeline_status_order_hint(prompt: str, meta: SkillMeta) -> str:
    from mltgnt.skill.signals import is_name_shape, status_markers_of

    markers = status_markers_of(meta)
    if not markers:
        return prompt
    if any(":" in m for m in markers):
        return prompt
    if not all(is_name_shape(m) for m in markers):
        return prompt
    if meta.run:
        return prompt
    decl_names = [d.name for d in meta.declarations]
    marker_lines = "\n".join(f"- {m}" for m in markers)
    sections = [
        "",
        "## Pipeline status",
        "End the reply with exactly one trailing line:",
        "PIPELINE_STATUS: <value>",
        "Allowed values:",
        marker_lines,
    ]
    if decl_names:
        decl_lines = "\n".join(f"- {name}: <payload>" for name in decl_names)
        sections.extend(
            [
                "",
                "Place each declaration on its own line before the status line:",
                decl_lines,
            ]
        )
    sections.append("")
    sections.append(PIPELINE_STATUS_PLAIN_TOKEN_HINT)
    return prompt.rstrip("\n") + "\n".join(sections) + "\n"


def _runless_declarations_from_text(
    text: str,
    meta: SkillMeta,
) -> tuple[str, tuple]:
    from mltgnt.skill.declarations import DeclaredLine, split_declarations

    if not text.strip():
        return text, ()
    body, found = split_declarations(text, {meta.name: meta})
    runless: list[DeclaredLine] = [
        line for line in found if not line.declaration.run and line.mark == "ok"
    ]
    return body, tuple(runless)


def _process_run_declarations_outcome(
    job: ScheduleJob,
    *,
    skill_name: str,
    meta: SkillMeta,
    body: str,
    run_lines: tuple,
    fired_at: datetime,
    repo_root: Path,
    context: dict[str, Any],
    keep_approval_lines: bool = False,
) -> Outcome:
    from mltgnt.skill.declarations import run_declaration

    jobs_dir = repo_root / "jobs"
    exec_done_dir = jobs_dir / "done"
    timeout = float(job.timeout_seconds or 120)
    extras: list[str] = []
    extra_decls: list = []

    for i, line in enumerate(run_lines):
        if keep_approval_lines and line.declaration.approval and line.mark == "ok":
            extra_decls.append(line)
            continue
        idem = f"scheduler:{job.id}:{fired_at.isoformat()}:decl:{i}"
        result = run_declaration(
            line,
            context=context,
            jobs_dir=jobs_dir,
            exec_done_dir=exec_done_dir,
            timeout=timeout,
            idempotency_key=idem,
        )
        if result.status == "failed":
            return Outcome.failed(
                "DECLARATION_FAILED",
                f"job {job.id}: declaration {line.declaration.name} "
                f"failed: {result.detail}",
            )
        if result.status == "needs_approval":
            if keep_approval_lines:
                extra_decls.append(line)
            else:
                extras.append(f"{line.declaration.name}: not run (approval required)")
                _write_declaration_approval_audit(
                    repo_root / "jobs" / "audit.jsonl",
                    skill_name=skill_name,
                    job_id=job.id,
                    declaration=line.declaration.name,
                )
        elif result.status == "unreadable":
            extras.append(f"{line.declaration.name}: unreadable payload")
        elif result.status == "done" and result.text:
            handler_body, nested = _runless_declarations_from_text(result.text, meta)
            extra_decls.extend(nested)
            if handler_body.strip():
                extras.append(handler_body.strip())

    out = body.rstrip()
    if extras:
        joined = "\n\n".join(extras)
        out = f"{out}\n\n{joined}" if out else joined
    return Outcome.ok(out, declarations=tuple(extra_decls))


def _outcome_from_output(
    job: ScheduleJob,
    *,
    skill_name: str,
    meta: SkillMeta,
    msg: str,
    decl_context: dict[str, Any] | None,
    fired_at: datetime,
    repo_root: Path,
    keep_approval_lines: bool = False,
) -> Outcome:
    from mltgnt.skill.signals import split_signals

    signal_split = split_signals(msg, meta)
    body = signal_split.body
    status = signal_split.status

    if status == "SKIPPED":
        return Outcome.skipped("SKIPPED")
    if status == "INVALID_STATE":
        return Outcome.failed("INVALID_STATE", body)
    if status == "ALREADY_APPLIED":
        return Outcome.ok(body, status="ALREADY_APPLIED")
    if status == "REJECTED":
        return Outcome.ok(body, status="REJECTED")

    run_lines = tuple(
        line for line in signal_split.declarations if line.declaration.run
    )
    runless_decls = tuple(
        line
        for line in signal_split.declarations
        if not line.declaration.run and line.mark == "ok"
    )

    if meta.declarations and decl_context is not None and run_lines:
        decl_outcome = _process_run_declarations_outcome(
            job,
            skill_name=skill_name,
            meta=meta,
            body=body,
            run_lines=run_lines,
            fired_at=fired_at,
            repo_root=repo_root,
            context=decl_context,
            keep_approval_lines=keep_approval_lines,
        )
        if decl_outcome.outcome != "ok":
            return decl_outcome
        body = decl_outcome.body
        runless_decls = runless_decls + decl_outcome.declarations

    return Outcome.ok(body, status=status, declarations=runless_decls)


def _contract_violation_detail(
    msg: str,
    meta: SkillMeta,
    expected_markers: list[str],
    *,
    enforce: bool,
) -> str | None:
    if not enforce or not expected_markers:
        return None
    _, diag = _resolve_exit_code(True, msg, expected_markers, enforce=True)
    if not _contract_violation_diagnostics(diag):
        return None
    from mltgnt.skill.signals import split_signals

    probe = split_signals(msg, meta)
    if probe.status is not None or probe.declarations:
        return None
    tail = msg[-2000:] if len(msg) > 2000 else msg
    violation = next(
        (d.removeprefix("contract_violation:").strip() for d in diag if d.startswith("contract_violation:")),
        "PIPELINE_STATUS marker missing",
    )
    return f"{tail}\nP3: status line missing" if "missing" in violation.lower() else f"{tail}\n{violation}"


def run_skill(
    job: ScheduleJob,
    *,
    persona_dir: Path,
    skill_registry: dict[str, Any],
    default_tz: str,
    repo_root: Path,
    declaration_context: Callable[[ScheduleJob, datetime], dict[str, Any]] | None = None,
    keep_approval_lines: bool = False,
) -> Outcome:
    """Run a scheduled skill job and return a structured Outcome (Issue #9705)."""

    parts, err = _resolve_skill_job_parts(job, skill_registry)
    if parts is None:
        return Outcome.failed("USAGE_ERROR", err)
    skill_name, meta, aa, task_timeout_sec = (
        parts.skill_name,
        parts.meta,
        parts.aa,
        parts.task_timeout_sec,
    )

    if meta.run:
        from mltgnt.bridges.ghdag_bridge import run_job_with_reply

        fired_at = datetime.now(ZoneInfo(default_tz))
        decl_context, derr = _checked_declaration_context(
            job, skill_name, meta, fired_at, declaration_context
        )
        if derr:
            return Outcome.failed("USAGE_ERROR", derr)
        built, err = _build_script_skill_command(job, meta, aa, repo_root)
        if built is None:
            return Outcome.failed("USAGE_ERROR", err)
        command, request_id = built
        job_outcome, _reply = run_job_with_reply(
            command,
            "shell",
            "bash",
            float(job.timeout_seconds or 120),
            f"scheduler:{job.id}:{fired_at.isoformat()}",
            repo_root / "jobs",
            repo_root / "jobs" / "done",
            request_id=request_id,
            task_timeout_sec=task_timeout_sec,
        )
        if job_outcome.outcome != "ok":
            return job_outcome
        _log_status_line_warning(
            meta=meta,
            msg=job_outcome.body,
            repo_root=repo_root,
            skill_name=skill_name,
            job_id=job.id,
        )
        return _outcome_from_output(
            job,
            skill_name=skill_name,
            meta=meta,
            msg=job_outcome.body,
            decl_context=decl_context,
            fired_at=fired_at,
            repo_root=repo_root,
            keep_approval_lines=keep_approval_lines,
        )

    persona_ctx, perr = _resolve_skill_persona_context(job, aa, persona_dir)
    if persona_ctx is None:
        return Outcome.failed("USAGE_ERROR", perr)

    prep, perr = _prepare_llm_skill_run(
        job,
        meta=meta,
        skill_name=skill_name,
        aa=aa,
        persona_ctx=persona_ctx,
        repo_root=repo_root,
        default_tz=default_tz,
        declaration_context=declaration_context,
    )
    if prep is None:
        return Outcome.failed("USAGE_ERROR", perr)

    run_output = prep.run_output
    decl_context = prep.decl_context
    fired_at = prep.fired_at
    permission = aa.get("permission")

    if aa.get("enable_pipeline", False):
        ok_pipe, msg_pipe = _run_pipeline_action(
            job,
            argv_str=prep.argv_str,
            engine=persona_ctx.engine,
            resolved_model=prep.resolved_model,
            persona=persona_ctx.persona,
            skill_registry=skill_registry,
            repo_root=repo_root,
            default_tz=default_tz,
            knowledge_count_cfg=prep.knowledge_count_cfg,
            memory_max_bytes_cfg=prep.memory_max_bytes_cfg,
            memory_exclude_source_tags_cfg=prep.memory_exclude_source_tags_cfg,
            knowledge_count_audit=prep.knowledge_count_audit,
            memory_bytes_audit=prep.memory_bytes_audit,
            skill_name=skill_name,
            permission=permission,
            task_timeout_sec=task_timeout_sec,
        )
        if not ok_pipe:
            return Outcome.failed("PIPELINE_FAILED", msg_pipe)
        return _outcome_from_output(
            job,
            skill_name=skill_name,
            meta=meta,
            msg=msg_pipe,
            decl_context=decl_context,
            fired_at=fired_at,
            repo_root=repo_root,
            keep_approval_lines=keep_approval_lines,
        )

    from mltgnt.bridges.ghdag_bridge import fanout_children_count, run_job_with_reply

    prompt = _append_pipeline_status_order_hint(prep.prompt, meta)
    write_patterns = meta.side_effects.writes if meta.side_effects else []
    before = _snapshot_writes(write_patterns, repo_root) if write_patterns else {}
    enforce = bool(aa.get("enforce_status_markers", True))
    expected_markers = run_output.expected_markers
    base_idem = f"scheduler:{job.id}:{fired_at.isoformat()}"
    job_outcome, job_reply = run_job_with_reply(
        prompt=prompt,
        engine=persona_ctx.engine,
        model=prep.resolved_model,
        timeout=float(job.timeout_seconds or 120),
        idempotency_key=base_idem,
        jobs_dir=repo_root / "jobs",
        exec_done_dir=repo_root / "jobs" / "done",
        request_id=str(uuid.uuid4()),
        permission=permission,
        task_timeout_sec=task_timeout_sec,
    )

    ok = job_outcome.outcome == "ok"
    msg = job_outcome.body if ok else ""
    first_attempt_diagnostics: list[str] | None = None
    repaired_marker_audit: str | None = None

    if not ok:
        _write_llm_skill_post_run_audits(
            repo_root=repo_root,
            skill_name=skill_name,
            job_id=job.id,
            knowledge_count_audit=prep.knowledge_count_audit,
            memory_bytes_audit=prep.memory_bytes_audit,
            ok=False,
            msg=job_outcome.detail or job_outcome.body,
            expected_markers=expected_markers,
            enforce=enforce,
            first_attempt_diagnostics=None,
            repaired_marker_audit=None,
        )
        if aa.get("enable_fanout", False) and "FANOUT_CHILD_FAILED" in (
            job_outcome.detail or ""
        ):
            _write_fanout_audit(
                repo_root / "jobs" / "audit.jsonl",
                skill_name=skill_name,
                job_id=job.id,
                children=None,
                ok=False,
            )
        return job_outcome

    _, first_diag = _resolve_exit_code(ok, msg, expected_markers, enforce=False)
    violation_detail = _contract_violation_detail(
        msg, meta, expected_markers, enforce=enforce
    )
    if violation_detail is not None:
        first_attempt_diagnostics = first_diag
        repair_prompt = _build_marker_repair_prompt(
            msg, first_diag, expected_markers
        )
        repair_outcome, _repair_reply = run_job_with_reply(
            prompt=repair_prompt,
            engine=persona_ctx.engine,
            model=prep.resolved_model,
            timeout=float(job.timeout_seconds or 120),
            idempotency_key=f"{base_idem}:marker_repair",
            jobs_dir=repo_root / "jobs",
            exec_done_dir=repo_root / "jobs" / "done",
            request_id=str(uuid.uuid4()),
            permission="text_only",
            task_timeout_sec=task_timeout_sec,
        )
        if repair_outcome.outcome == "ok":
            composed = _compose_repaired_reply(
                msg, repair_outcome.body, expected_markers
            )
            if composed is not None:
                repaired_marker_audit = _extract_status_marker(
                    repair_outcome.body, expected_markers
                )
                msg = composed
                violation_detail = _contract_violation_detail(
                    msg, meta, expected_markers, enforce=enforce
                )
        if violation_detail is not None:
            _write_llm_skill_post_run_audits(
                repo_root=repo_root,
                skill_name=skill_name,
                job_id=job.id,
                knowledge_count_audit=prep.knowledge_count_audit,
                memory_bytes_audit=prep.memory_bytes_audit,
                ok=True,
                msg=msg,
                expected_markers=expected_markers,
                enforce=enforce,
                first_attempt_diagnostics=first_attempt_diagnostics,
                repaired_marker_audit=repaired_marker_audit,
            )
            return Outcome.failed("CONTRACT_VIOLATION", violation_detail)

    if write_patterns:
        after = _snapshot_writes(write_patterns, repo_root)
        actual = _compute_write_diff(before, after)
        _write_side_effect_audit(
            repo_root / "jobs" / "audit.jsonl",
            skill_name=skill_name,
            job_id=job.id,
            declared_writes=write_patterns,
            actual_writes=actual,
        )

    if aa.get("enable_fanout", False):
        audit_path = repo_root / "jobs" / "audit.jsonl"
        # wait_result strips the reply block from the body; count from the reply.
        reply_children = getattr(job_reply, "children", None) or ()
        children = (
            len(reply_children) if reply_children else fanout_children_count(msg)
        )
        if children is not None:
            _write_fanout_audit(
                audit_path,
                skill_name=skill_name,
                job_id=job.id,
                children=children,
                ok=True,
            )

    _write_llm_skill_post_run_audits(
        repo_root=repo_root,
        skill_name=skill_name,
        job_id=job.id,
        knowledge_count_audit=prep.knowledge_count_audit,
        memory_bytes_audit=prep.memory_bytes_audit,
        ok=True,
        msg=msg,
        expected_markers=expected_markers,
        enforce=enforce,
        first_attempt_diagnostics=first_attempt_diagnostics,
        repaired_marker_audit=repaired_marker_audit,
    )

    return _outcome_from_output(
        job,
        skill_name=skill_name,
        meta=meta,
        msg=msg,
        decl_context=decl_context,
        fired_at=fired_at,
        repo_root=repo_root,
        keep_approval_lines=keep_approval_lines,
    )


def _pipeline_argv(job: ScheduleJob) -> str:
    aa = job.action_args
    argv_list = aa.get("argv", [])
    argv_str = " ".join(str(x) for x in argv_list) if argv_list else ""
    upstream_output = (getattr(job, "upstream_output", None) or "").strip()
    if upstream_output:
        argv_str = f"{argv_str}\n\n{upstream_output}".strip() if argv_str else upstream_output
    return argv_str

from __future__ import annotations

import fnmatch
import json
import logging
import re
import shlex
import tempfile
from contextlib import ExitStack
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from collections.abc import Callable, Collection
from typing import Any

from zoneinfo import ZoneInfo

from ghdag.dag import DONE_FANOUT_CHILD_FAILED
from ghdag.io import append_jsonl

from mltgnt._atomic_write import atomic_write_text
from mltgnt.bridges import notes_git
from mltgnt.config import default_records_path, get_host_roots, get_notes_commit_config
from mltgnt.scheduler.fanout import fanout_prompt_suffix
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.models import ExitStatus, SkillMeta, SkillRunResult
from mltgnt.skill.outcome import Outcome
from mltgnt.skill.signals import (
    format_status_line,
    status_line_instruction,
    status_repair_prompt,
)

_log = logging.getLogger(__name__)

_OUTPUT_TAIL_CHARS = 2000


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


def _merge_snapshot_skipped(
    before: list[tuple[str, str]],
    after: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    merged: list[tuple[str, str]] = []
    for item in before + after:
        if item in seen:
            continue
        seen.add(item)
        merged.append(item)
    return merged


def _snapshot_writes(
    patterns: list[str], repo_root: Path
) -> tuple[dict[str, float], list[tuple[str, str]]]:
    result: dict[str, float] = {}
    skipped: list[tuple[str, str]] = []
    scanned: set[Path] = set()
    root_resolved = repo_root.resolve()

    for pattern in patterns:
        if pattern.startswith("/") or pattern.startswith("~"):
            skipped.append((pattern, "absolute_path"))
            continue
        if "$" in pattern:
            skipped.append((pattern, "variable"))
            continue

        dir_parts: list[str] = []
        for part in Path(pattern).parts:
            if any(c in part for c in "*?["):
                break
            dir_parts.append(part)
        scan_dir = repo_root.joinpath(*dir_parts) if dir_parts else repo_root
        try:
            scan_resolved = scan_dir.resolve()
        except OSError:
            skipped.append((pattern, "unreadable"))
            continue

        if not scan_resolved.is_relative_to(root_resolved):
            skipped.append((pattern, "outside_repo_root"))
            continue

        if scan_dir in scanned or not scan_dir.is_dir():
            continue
        scanned.add(scan_dir)

        try:
            for p in scan_dir.iterdir():
                if not p.is_file():
                    continue
                try:
                    rel = str(p.relative_to(repo_root))
                except ValueError:
                    skipped.append((pattern, "outside_repo_root"))
                    break
                result[rel] = p.stat().st_mtime
        except OSError:
            skipped.append((pattern, "unreadable"))

    return result, skipped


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
        append_jsonl(audit_path, record)
    except OSError as e:
        _log.warning("declaration_approval_audit: write failed: %s", e)


def _write_side_effect_audit(
    audit_path: Path,
    *,
    skill_name: str,
    job_id: str,
    declared_writes: list[str],
    actual_writes: list[str],
    snapshot_skipped: list[tuple[str, str]],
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
        "snapshot_skipped": [
            {"pattern": pattern, "reason": reason}
            for pattern, reason in snapshot_skipped
        ],
    }
    try:
        append_jsonl(audit_path, record)
    except OSError as e:
        _log.warning("side_effect_audit: write failed: %s", e)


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
        append_jsonl(audit_path, record)
    except OSError as e:
        _log.warning("context_injection_audit: write failed: %s", e)


def _exit_code_for(outcome: Outcome) -> int:
    """Audit ``exit_code`` for the ``skill_result`` line, decided from the Outcome."""
    if outcome.outcome == "ok":
        if outcome.status == "ALREADY_APPLIED":
            return ExitStatus.ALREADY_APPLIED
        return ExitStatus.SUCCESS
    if outcome.outcome == "skipped":
        return ExitStatus.SUCCESS
    if outcome.code == "INVALID_STATE":
        return ExitStatus.INVALID_STATE
    if outcome.code == "CONTRACT_VIOLATION":
        return ExitStatus.CONTRACT_VIOLATION
    return ExitStatus.USAGE_ERROR


def _contract_failure(output: str, violation: str) -> Outcome:
    """CONTRACT_VIOLATION carrying the output tail and the P3/P4 violation text."""
    tail = output[-_OUTPUT_TAIL_CHARS:] if len(output) > _OUTPUT_TAIL_CHARS else output
    return Outcome.failed("CONTRACT_VIOLATION", f"{tail}\n{violation}")


def _reply_of(outcome: Outcome) -> tuple[str, str | None] | None:
    """Return ``(body, status)`` when *outcome* carries a reply, else ``None``.

    A reply is an ``ok`` outcome, or the outcome the bridge builds from a trailing
    ``SKIPPED`` / ``INVALID_STATE`` status line. Other non-``ok`` outcomes are real
    bridge or ghdag results.
    """
    if outcome.outcome == "ok":
        return outcome.body, outcome.status
    if outcome.outcome == "skipped" and outcome.code == "SKIPPED":
        return "", "SKIPPED"
    if outcome.outcome == "failed" and outcome.code == "INVALID_STATE":
        return outcome.detail or "", "INVALID_STATE"
    return None


def _status_check(meta: SkillMeta, status: str | None, *, enforce: bool) -> str:
    """Return the P3/P4 violation for *status* against the skill's markers.

    Empty when enforcement is off or the status word is acceptable.
    """
    from mltgnt.skill.signals import status_markers_of, status_violation

    if not enforce:
        return ""
    return status_violation(status, status_markers_of(meta))


def _text_for_contract(body: str, status: str | None) -> str:
    """Rebuild ``body`` + trailing status line for a CONTRACT_VIOLATION detail."""
    if status is None:
        return body
    line = format_status_line(status)
    return f"{body}\n{line}" if body else line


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
        append_jsonl(audit_path, record)
    except OSError as e:
        _log.warning("skill_fanout_audit: write failed: %s", e)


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
        append_jsonl(audit_path, record)
    except OSError as e:
        _log.warning("skill_result_audit: write failed: %s", e)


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
    atomic_write_text(path, text)
    return path


def _resolve_task_timeout_sec(job_id: str, raw: object) -> float | None:
    """Return a positive task timeout from action_args, or None."""
    if raw is None:
        return None
    if not isinstance(raw, bool) and isinstance(raw, (int, float)) and raw > 0:
        return float(raw)
    _log.warning(
        "scheduler: job %s: ignoring invalid action_args.task_timeout_sec=%r",
        job_id,
        raw,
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


def _job_tool_selection(
    persona_skills: Collection[str] | None, skill_name: str
) -> frozenset[str] | None:
    """Skills whose commands a scheduled job may use: the persona's list plus the running skill.

    ``None`` (key absent) means all skills. A list, also an empty one, means that
    list plus the running skill.
    """
    if persona_skills is None:
        return None
    return frozenset(persona_skills) | {skill_name}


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
    knowledge_count_audit: int
    memory_bytes_audit: int
    run_output: SkillRunResult
    prompt: str
    resolved_model: str | None
    decl_context: dict[str, Any] | None
    fired_at: datetime


def _persona_weight_arg(
    job: ScheduleJob, aa: dict[str, Any], *, has_persona: bool
) -> tuple[str | None, str]:
    from mltgnt.skill import runner as skill_runner

    raw = aa.get("persona_weight")
    if raw is None:
        return None, ""
    if not isinstance(raw, str) or raw != skill_runner.PERSONA_WEIGHT_LIGHT:
        return None, (
            f"job {job.id}: action_args.persona_weight must be "
            f"{skill_runner.PERSONA_WEIGHT_LIGHT!r} (got {raw!r})"
        )
    if not has_persona:
        return None, f"job {job.id}: action_args.persona_weight requires action_args.persona"
    return raw, ""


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

    persona_weight, weight_err = _persona_weight_arg(
        job, aa, has_persona=persona_ctx.persona is not None
    )
    if weight_err:
        return None, weight_err
    skill_file = load(meta)
    argv_str = _pipeline_argv(job)
    knowledge_count_cfg = aa.get("knowledge_count", 0)
    memory_max_bytes_cfg = aa.get("memory_max_bytes", 0)
    memory_exclude_source_tags_cfg = aa.get("memory_exclude_source_tags")
    built_context = build_extra_context(
        meta,
        repo_root,
        persona_ctx.context_persona_name,
        knowledge_count=knowledge_count_cfg,
        memory_max_bytes=memory_max_bytes_cfg,
        memory_exclude_source_tags=memory_exclude_source_tags_cfg,
    )
    extra_context = built_context.text if built_context is not None else None
    knowledge_count_audit = (
        built_context.knowledge_paragraphs if built_context is not None else 0
    )
    memory_bytes_audit = built_context.memory_bytes if built_context is not None else 0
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
        persona_weight=persona_weight,
    )
    prompt = next(
        m["content"] for m in run_output.chat_input.messages if m["role"] == "system"
    )
    resolved_model = run_output.chat_input.model
    argv_list = aa.get("argv") or []
    args_only = " ".join(str(x) for x in argv_list)
    if args_only.strip() and not skill_runner.has_any_arguments_placeholder(skill_file.body):
        prompt = f"{prompt}{skill_runner.arguments_section(args_only)}"
    upstream_output = (getattr(job, "upstream_output", None) or "").strip()
    if upstream_output and not skill_runner.has_arguments_placeholder(skill_file.body):
        from mltgnt.skill.runner import upstream_section

        prompt = f"{prompt}{upstream_section(upstream_output)}"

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
            knowledge_count_audit=knowledge_count_audit,
            memory_bytes_audit=memory_bytes_audit,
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
    records_path: Path,
    skill_name: str,
    job_id: str,
    knowledge_count_audit: int,
    memory_bytes_audit: int,
    outcome: Outcome,
    diagnostics: list[str],
) -> None:
    exit_code = _exit_code_for(outcome)
    audit_path = records_path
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
        diagnostics=[f"exit_code={exit_code}", *diagnostics],
    )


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


def _append_pipeline_status_order_hint(prompt: str, meta: SkillMeta) -> str:
    from mltgnt.skill.signals import status_markers_of

    markers = status_markers_of(meta)
    if not markers:
        return prompt
    if meta.run:
        return prompt
    decl_names = [d.name for d in meta.declarations]
    return (
        prompt.rstrip("\n")
        + "\n"
        + status_line_instruction(markers, decl_names)
    )


def _unreadable_line(name: str) -> str:
    return f"{name}: unreadable payload"


def _with_unreadable_lines(body: str, lines: list) -> str:
    """Append a reason line for each unreadable run-less line, in line order."""
    reasons = [_unreadable_line(line.declaration.name) for line in lines]
    if not reasons:
        return body
    joined = "\n\n".join(reasons)
    base = body.rstrip()
    return f"{base}\n\n{joined}" if base else joined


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
    unreadable = [
        line for line in found if not line.declaration.run and line.mark == "unreadable"
    ]
    return _with_unreadable_lines(body, unreadable), tuple(runless)


def _process_run_declarations_outcome(
    job: ScheduleJob,
    *,
    skill_name: str,
    meta: SkillMeta,
    body: str,
    run_lines: tuple,
    fired_at: datetime,
    repo_root: Path,
    records_path: Path,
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
                    records_path,
                    skill_name=skill_name,
                    job_id=job.id,
                    declaration=line.declaration.name,
                )
        elif result.status == "unreadable":
            extras.append(_unreadable_line(line.declaration.name))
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
    body: str,
    status: str | None,
    decl_context: dict[str, Any] | None,
    fired_at: datetime,
    repo_root: Path,
    records_path: Path,
    keep_approval_lines: bool = False,
) -> Outcome:
    from mltgnt.skill.declarations import split_declarations
    from mltgnt.skill.signals import RESERVED_STATUS_WORDS, outcome_for_status

    body, declarations = split_declarations(body, {meta.name: meta})
    if status is not None:
        body = body.rstrip("\n")

    if status in RESERVED_STATUS_WORDS:
        return outcome_for_status(body, status)

    run_lines = tuple(
        line for line in declarations if line.declaration.run
    )
    runless_decls = tuple(
        line
        for line in declarations
        if not line.declaration.run and line.mark == "ok"
    )

    unreadable_runless = [
        line
        for line in declarations
        if not line.declaration.run and line.mark == "unreadable"
    ]

    if meta.declarations and decl_context is not None and run_lines:
        decl_outcome = _process_run_declarations_outcome(
            job,
            skill_name=skill_name,
            meta=meta,
            body=body,
            run_lines=run_lines,
            fired_at=fired_at,
            repo_root=repo_root,
            records_path=records_path,
            context=decl_context,
            keep_approval_lines=keep_approval_lines,
        )
        if decl_outcome.outcome != "ok":
            return decl_outcome
        body = decl_outcome.body
        runless_decls = runless_decls + decl_outcome.declarations

    body = _with_unreadable_lines(body, unreadable_runless)
    return Outcome.ok(body, status=status, declarations=runless_decls)


_WRITE_DECL_PREFIX = "${" + "NOTE" + "S_ROOT" + "}/"


def _notes_relative_write_pattern(write: str) -> str | None:
    if not write.startswith(_WRITE_DECL_PREFIX):
        return None
    return write[len(_WRITE_DECL_PREFIX) :]


def _skill_notes_write_patterns(meta: SkillMeta) -> list[str]:
    writes = meta.side_effects.writes if meta.side_effects else []
    patterns: list[str] = []
    for item in writes:
        rel = _notes_relative_write_pattern(item)
        if rel is not None:
            patterns.append(rel)
    return patterns


def _skill_notes_commit_allow(patterns: list[str]) -> Callable[[str], bool]:
    def allow(path: str) -> bool:
        for pat in patterns:
            if fnmatch.fnmatch(path, pat):
                return True
            if pat.endswith("/") and path.startswith(pat):
                return True
        return False

    return allow


def run_skill(
    job: ScheduleJob,
    *,
    persona_dir: Path,
    skill_registry: dict[str, Any],
    default_tz: str,
    repo_root: Path,
    declaration_context: Callable[[ScheduleJob, datetime], dict[str, Any]] | None = None,
    keep_approval_lines: bool = False,
    records_path: Path | None = None,
) -> Outcome:
    """Run a scheduled skill job and return a structured Outcome (Issue #9705).

    Chained upstream output (``ScheduleJob.upstream_output``): LLM skills —
    it fills ``$ARGUMENTS``; when the skill body has no ``$ARGUMENTS``, it goes
    into an ``## Upstream output`` section appended to the instruction.
    When the body has no ``$ARGUMENTS`` and no ``$N``, a non-empty
    ``action_args.argv`` goes into an ``## Arguments`` section placed before the
    upstream section.
    Script-only skills (``SkillMeta.run``) get a UTF-8 file under ``jobs/upstream/``
    and the path in ``MLTGNT_UPSTREAM_FILE`` prepended to the shell command (raw
    bytes, no stripping when writing).

    P3/P4 (status line missing / unknown status) fail every path with
    ``CONTRACT_VIOLATION`` unless ``action_args.enforce_status_markers`` is false.
    Only LLM skills get one repair attempt.
    """

    parts, err = _resolve_skill_job_parts(job, skill_registry)
    if parts is None:
        return Outcome.failed("USAGE_ERROR", err)

    patterns = _skill_notes_write_patterns(parts.meta)
    cfg = get_notes_commit_config()
    roots = get_host_roots()
    before: dict[str, tuple[str, int, int]] | None = None
    if cfg is not None and roots is not None and patterns:
        before = notes_git.snapshot(roots.notes)

    try:
        return _run_skill_job(
            job,
            parts,
            persona_dir=persona_dir,
            skill_registry=skill_registry,
            default_tz=default_tz,
            repo_root=repo_root,
            declaration_context=declaration_context,
            keep_approval_lines=keep_approval_lines,
            records_path=records_path,
        )
    finally:
        if before is not None and cfg is not None and roots is not None:
            skill_name = parts.skill_name

            def subject_for(count: int) -> str:
                return (
                    f"{cfg.subject_prefix}: skill {skill_name} job {job.id} "
                    f"({count} files)"
                )

            notes_git.commit_written(
                roots.notes,
                before,
                config=cfg,
                host=roots.host,
                subject_for=subject_for,
                allow=_skill_notes_commit_allow(patterns),
            )


def _run_skill_job(
    job: ScheduleJob,
    parts: _SkillJobParts,
    *,
    persona_dir: Path,
    skill_registry: dict[str, Any],
    default_tz: str,
    repo_root: Path,
    declaration_context: Callable[[ScheduleJob, datetime], dict[str, Any]] | None = None,
    keep_approval_lines: bool = False,
    records_path: Path | None = None,
) -> Outcome:
    skill_name, meta, aa, task_timeout_sec = (
        parts.skill_name,
        parts.meta,
        parts.aa,
        parts.task_timeout_sec,
    )
    enforce = bool(aa.get("enforce_status_markers", True))
    if records_path is None:
        records_path = default_records_path(repo_root)

    if meta.run:
        if aa.get("persona_weight") is not None:
            return Outcome.failed(
                "USAGE_ERROR",
                f"job {job.id}: action_args.persona_weight applies only to LLM skills",
            )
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
        from mltgnt.skill.command_tools import named_command_tools, write_command_shims

        named = named_command_tools({skill_name: meta}, None)
        roots = get_host_roots()
        shim_cwd = roots.host if roots is not None else None
        with ExitStack() as stack:
            if named:
                shim_parent = stack.enter_context(tempfile.TemporaryDirectory())
                shim_dir = Path(shim_parent)
                write_command_shims(named, shim_dir, cwd=shim_cwd)
                run_command = (
                    f'export PATH={shlex.quote(str(shim_dir))}:"$PATH"; ' + command
                )
            else:
                run_command = command
            job_outcome, _reply = run_job_with_reply(
                run_command,
                "shell",
                "bash",
                float(job.timeout_seconds or 120),
                f"scheduler:{job.id}:{fired_at.isoformat()}",
                repo_root / "jobs",
                repo_root / "jobs" / "done",
                request_id=request_id,
                task_timeout_sec=task_timeout_sec,
                env_passthrough=meta.env_passthrough,
            )
        reply = _reply_of(job_outcome)
        if reply is None:
            return job_outcome
        body, status = reply
        violation = _status_check(meta, status, enforce=enforce)
        if violation:
            return _contract_failure(_text_for_contract(body, status), violation)
        return _outcome_from_output(
            job,
            skill_name=skill_name,
            meta=meta,
            body=body,
            status=status,
            decl_context=decl_context,
            fired_at=fired_at,
            repo_root=repo_root,
            records_path=records_path,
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
    from mltgnt.bridges.ghdag_bridge import (
        Permission,
        fanout_children_count,
        run_job_with_reply,
    )
    from mltgnt.bridges.permission import assemble_job_permission_if_roots, uses_command_tools
    from mltgnt.skill.command_tools import run_tool_loop, skill_command_tools

    persona_skills = None
    if persona_ctx.persona is not None:
        persona_skills = persona_ctx.persona.fm.skills
    tool_selection = _job_tool_selection(persona_skills, skill_name)

    roots = get_host_roots()
    use_command_tools = (
        "permission" not in aa
        and roots is not None
        and uses_command_tools(persona_ctx.engine)
    )

    if "permission" in aa:
        permission = aa.get("permission")
    elif not use_command_tools:
        permission = assemble_job_permission_if_roots(
            persona_ctx.engine,
            skill_registry,
            tool_selection,
        )
    else:
        permission = None
    from mltgnt.skill.signals import status_violation

    prompt = _append_pipeline_status_order_hint(prep.prompt, meta)
    write_patterns = meta.side_effects.writes if meta.side_effects else []
    before_writes: dict[str, float] = {}
    before_skipped: list[tuple[str, str]] = []
    if write_patterns:
        before_writes, before_skipped = _snapshot_writes(write_patterns, repo_root)
    expected_markers = run_output.expected_markers
    base_idem = f"scheduler:{job.id}:{fired_at.isoformat()}"
    audit_ctx: dict[str, Any] = {
        "records_path": records_path,
        "skill_name": skill_name,
        "job_id": job.id,
        "knowledge_count_audit": prep.knowledge_count_audit,
        "memory_bytes_audit": prep.memory_bytes_audit,
    }
    if use_command_tools:
        assert roots is not None
        tools = skill_command_tools(skill_registry, tool_selection)
        last_job: tuple[Outcome, Any] | None = None

        def call_llm(working_prompt: str, round_no: int) -> tuple[bool, str]:
            nonlocal last_job
            idem = base_idem if round_no == 1 else f"{base_idem}:t{round_no}"
            outcome, reply = run_job_with_reply(
                prompt=working_prompt,
                engine=persona_ctx.engine,
                model=prep.resolved_model,
                timeout=float(job.timeout_seconds or 120),
                idempotency_key=idem,
                jobs_dir=repo_root / "jobs",
                exec_done_dir=repo_root / "jobs" / "done",
                request_id=str(uuid.uuid4()),
                permission=Permission(),
                task_timeout_sec=task_timeout_sec,
                skip_if_paused=job.chain_every_run,
            )
            last_job = (outcome, reply)
            return _reply_of(outcome) is not None, outcome.body

        ok, text = run_tool_loop(
            prompt,
            tools,
            call_llm,
            cwd=roots.host,
        )
        if not ok and text == "COMMAND_TOOL_ROUNDS_EXCEEDED":
            job_outcome = Outcome.failed(
                "COMMAND_TOOL_ROUNDS_EXCEEDED",
                f"job {job.id}: command tool rounds exceeded",
            )
            job_reply = None
        else:
            assert last_job is not None
            job_outcome, job_reply = last_job
    else:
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
            skip_if_paused=job.chain_every_run,
        )

    reply = _reply_of(job_outcome)
    if reply is None:
        if job_outcome.outcome == "skipped":
            return job_outcome
        _write_llm_skill_post_run_audits(**audit_ctx, outcome=job_outcome, diagnostics=[])
        if aa.get("enable_fanout", False) and DONE_FANOUT_CHILD_FAILED in (
            job_outcome.detail or ""
        ):
            _write_fanout_audit(
                records_path,
                skill_name=skill_name,
                job_id=job.id,
                children=None,
                ok=False,
            )
        return job_outcome

    msg, status = reply
    repair_diagnostics: list[str] = []
    violation = _status_check(meta, status, enforce=enforce)
    if violation:
        first_violation = violation
        repair_outcome, _repair_reply = run_job_with_reply(
            prompt=status_repair_prompt(
                msg, first_violation, status, expected_markers
            ),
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
        repaired_status: str | None = None
        repair_reply = _reply_of(repair_outcome)
        if repair_reply is not None:
            # Only the status word of the repair reply is used; the body and the
            # declarations stay those of the first reply.
            repaired_status = repair_reply[1]
        if repaired_status is not None:
            status = repaired_status
            violation = status_violation(repaired_status, expected_markers)
        repair_diagnostics = [
            "marker_repair=1",
            f"first_attempt: contract_violation: {first_violation}",
            f"repaired_marker={repaired_status or '<absent>'}",
        ]
        if violation:
            failure = _contract_failure(_text_for_contract(msg, status), violation)
            _write_llm_skill_post_run_audits(
                **audit_ctx,
                outcome=failure,
                diagnostics=[f"contract_violation: {violation}", *repair_diagnostics],
            )
            return failure

    if write_patterns:
        after_writes, after_skipped = _snapshot_writes(write_patterns, repo_root)
        actual = _compute_write_diff(before_writes, after_writes)
        snapshot_skipped = _merge_snapshot_skipped(before_skipped, after_skipped)
        _write_side_effect_audit(
            records_path,
            skill_name=skill_name,
            job_id=job.id,
            declared_writes=write_patterns,
            actual_writes=actual,
            snapshot_skipped=snapshot_skipped,
        )

    if aa.get("enable_fanout", False):
        audit_path = records_path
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

    final = _outcome_from_output(
        job,
        skill_name=skill_name,
        meta=meta,
        body=msg,
        status=status,
        decl_context=decl_context,
        fired_at=fired_at,
        repo_root=repo_root,
        records_path=records_path,
        keep_approval_lines=keep_approval_lines,
    )
    marker_diagnostics = [f"marker={final.status}"] if final.status else []
    _write_llm_skill_post_run_audits(
        **audit_ctx,
        outcome=final,
        diagnostics=[*marker_diagnostics, *repair_diagnostics],
    )
    return final


def _pipeline_argv(job: ScheduleJob) -> str:
    aa = job.action_args
    argv_list = aa.get("argv", [])
    argv_str = " ".join(str(x) for x in argv_list) if argv_list else ""
    upstream_output = (getattr(job, "upstream_output", None) or "").strip()
    if upstream_output:
        argv_str = f"{argv_str}\n\n{upstream_output}".strip() if argv_str else upstream_output
    return argv_str

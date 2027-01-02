"""Scheduler memory_reflect action: per-persona reflection via DAG jobs."""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ghdag.io import append_jsonl

from mltgnt.config import default_records_path
from mltgnt.exceptions import MltgntError, PersonaNotFoundError
from mltgnt.memory import DEFAULT_COMMIT_DEBOUNCE_SEC, format_timestamp, serialize_entry, to_storage_datetime
from mltgnt.memory.archive import archive_episodes
from mltgnt.memory.reflect_job import (
    advance_state,
    collect_new_episodes,
    load_reflect_state,
    persona_stems,
    record_failure,
    save_reflect_state,
    select_batch,
)
from mltgnt.memory import reflection as reflection_rules
from mltgnt.memory.core_render import mandatory_bytes
from mltgnt.memory.reflection import (
    ReflectionParseError,
    ReflectionResult,
    ApplyReport,
    apply_reflection,
    check_reflection,
    parse_reflection,
)
from mltgnt.memory.semantic import SemanticStore
from mltgnt.persona import load_persona
from mltgnt.persona.schema import system_default_engine
from mltgnt.scheduler.models import ScheduleJob, _unknown_keys_message
from mltgnt.skill.outcome import Outcome

_log = logging.getLogger(__name__)

_DEFAULT_PERMISSION = "text_only"
_DEFAULT_MAX_CHARS = 100_000
_DEFAULT_FAILURE_THRESHOLD = 3

_EPISODE_DROP_KEYS = frozenset({"key", "ref", "peer", "source"})
_MEMORY_DROP_KEYS = frozenset({"status", "source"})

_REFLECT_ARG_KEYS: frozenset[str] = frozenset({
    "engine",
    "model",
    "permission",
    "personas",
    "exclude",
    "max_chars",
    "failure_threshold",
    "active_days",
})


def _validate_reflect_args(job: ScheduleJob) -> str | None:
    unknown = sorted(k for k in job.action_args if k not in _REFLECT_ARG_KEYS)
    if unknown:
        return _unknown_keys_message(f"job {job.id}", unknown, _REFLECT_ARG_KEYS)
    aa = job.action_args
    for key in ("engine", "model", "permission"):
        if key in aa and (not isinstance(aa[key], str) or not aa[key]):
            return f"action_args.{key} must be a non-empty string"
    for key in ("personas", "exclude"):
        if key not in aa:
            continue
        raw = aa[key]
        if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
            return f"action_args.{key} must be a list of strings"
    for key in ("max_chars", "failure_threshold", "active_days"):
        if key not in aa:
            continue
        raw = aa[key]
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            return f"action_args.{key} must be a positive integer"
    return None


def _resolve_targets(job: ScheduleJob, memory_dir: Path) -> list[str]:
    stems = persona_stems(memory_dir)
    aa = job.action_args
    if "personas" in aa:
        want = set(aa["personas"])
        stems = [s for s in stems if s in want]
    if "exclude" in aa:
        banned = set(aa["exclude"])
        stems = [s for s in stems if s not in banned]
    return stems


def _unknown_persona_message(job: ScheduleJob, stems: Sequence[str]) -> str | None:
    known = set(stems)
    for key in ("personas", "exclude"):
        names = job.action_args.get(key)
        if not names:
            continue
        unknown = sorted(set(names) - known)
        if unknown:
            return (
                f"action_args.{key} names unknown personas: {', '.join(unknown)}; "
                f"known personas: {', '.join(sorted(known))}"
            )
    return None


class _StoreWriteError(Exception):
    """The semantic store could not be written while applying a reply."""


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def _engine_model(
    job: ScheduleJob,
    *,
    persona_dir: Path,
    stem: str,
) -> tuple[str, str | None]:
    aa = job.action_args
    if aa.get("engine"):
        return str(aa["engine"]), aa.get("model") or None
    try:
        persona = load_persona(stem, persona_dir=persona_dir)
        engine = persona.fm.engine or system_default_engine()
        model = persona.fm.model or aa.get("model") or None
    except PersonaNotFoundError:
        _log.debug("persona %s has no persona file; using the default engine", stem)
        engine = system_default_engine()
        model = aa.get("model") or None
    return engine, model


def _json_lines(rows: Sequence[dict[str, Any]], drop: frozenset[str]) -> str:
    return "\n".join(
        json.dumps(
            {k: v for k, v in row.items() if k not in drop},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for row in rows
    )


def _build_reflect_prompt(
    *,
    stem: str,
    episodes: Sequence[dict[str, Any]],
    active: Sequence[dict[str, Any]],
    mandatory_bytes: int,
) -> str:
    episode_block = _json_lines(episodes, _EPISODE_DROP_KEYS)
    active_block = _json_lines(active, _MEMORY_DROP_KEYS)
    budget = reflection_rules.MANDATORY_BUDGET_BYTES
    return (
        "You are reviewing recent conversation episodes for a persona and updating "
        "long-term semantic memory.\n\n"
        f"Persona: {stem}\n\n"
        "Recent episodes (oldest first), one JSON object per line:\n"
        f"{episode_block}\n\n"
        "Currently active semantic memories, one JSON object per line:\n"
        f"{active_block}\n\n"
        "Respond with a single JSON object (no markdown fence) with:\n"
        '- "reflection": string summary of what you learned\n'
        '- "add": array of {"kind", "content", "subject"} objects to append\n'
        '- "supersede": array of memory ids to mark superseded\n'
        '- "procedure_notes": optional array of strings for runbook-only warnings\n\n'
        "Use memory kinds and subjects that the store accepts. "
        "Write reflection and add content in the same language as the episodes.\n\n"
        f"You may append at most {reflection_rules.MAX_ADDS} items in \"add\". "
        "If you exceed that limit, you will be asked once to choose again.\n"
        "Caveat and commitment entries always load into the memory core. Their "
        f"combined budget is {budget} bytes (count `- [<kind>] <content>` lines). "
        f"You are using {mandatory_bytes} bytes now. If applying your reply would "
        "exceed the budget, you will be asked once to choose again.\n"
        "A caveat is a rule for how to act or not act in a recurring situation — "
        "not a one-day event (episodes already record those).\n"
        "Semantic memory is for what will still matter in a month: lessons, "
        "preferences, stable facts, commitments, and caveats. Do not copy that day's "
        "events or in-progress work updates; episodes already record those.\n"
        "Close memories that no longer apply, repeat what you are adding, or are "
        "merged into a newer entry via \"supersede\" — for caveat, commitment, self, "
        "and fact alike.\n"
        "Warnings that apply only to a specific tool or procedure belong in "
        "\"procedure_notes\", not semantic memory; you do not edit runbooks.\n"
        "Do not put the reflection summary in \"add\" with kind \"reflection\"; "
        "use the \"reflection\" field only.\n"
    )


def _build_retry_prompt(base: str, violations: Sequence[str]) -> str:
    lines = [base.rstrip(), "", "Previous reply violated the contract:"]
    lines.extend(f"- {v}" for v in violations)
    lines.append("Fix the JSON and respond again.")
    return "\n".join(lines) + "\n"


def append_reflect_audit(
    audit_path: Path,
    *,
    job_id: str,
    persona: str,
    outcome: str,
    episodes: int,
    chars: int,
    remaining: int,
    truncated: int,
    reason: str,
    timestamp: datetime,
    mandatory_bytes: int = 0,
    over_budget: bool = False,
    procedure_notes: list[str] | None = None,
) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "kind": "memory_reflect",
        "job_id": job_id,
        "persona": persona,
        "outcome": outcome,
        "episodes": episodes,
        "chars": chars,
        "remaining": remaining,
        "truncated": truncated,
        "reason": reason,
        "mandatory_bytes": mandatory_bytes,
        "over_budget": over_budget,
        "procedure_notes": procedure_notes if procedure_notes is not None else [],
        "ts": format_timestamp(timestamp),
    }
    append_jsonl(audit_path, entry)


def _default_reflect_enqueue(
    body: str,
    engine: str,
    model: str | None,
    timeout: float,
    key: str,
    jobs_dir: Path,
    exec_done_dir: Path,
    **kwargs: object,
) -> Outcome:
    from mltgnt.bridges import ghdag_bridge

    kwargs.pop("persona_name", None)
    kwargs.pop("persona_dir", None)
    permission = kwargs.pop("permission", None)
    return ghdag_bridge.run_job(
        body,
        engine,
        model,
        timeout,
        key,
        jobs_dir,
        exec_done_dir,
        permission=permission,  # type: ignore[arg-type]
    )


def run_reflect_action(
    job: ScheduleJob,
    *,
    memory_dir: Path,
    persona_dir: Path,
    repo_root: Path,
    commit_debounce_sec: float | None = DEFAULT_COMMIT_DEBOUNCE_SEC,
    now: datetime | None = None,
    enqueue: Callable[..., Outcome] | None = None,
    records_path: Path | None = None,
) -> Outcome:
    enqueue_fn = enqueue or _default_reflect_enqueue

    arg_err = _validate_reflect_args(job)
    if arg_err is not None:
        return Outcome.failed("USAGE_ERROR", arg_err)

    resolved_now = now or datetime.now(ZoneInfo(job.timezone))
    if resolved_now.tzinfo is None:
        return Outcome.failed(
            "USAGE_ERROR",
            f"job {job.id}: memory_reflect requires timezone-aware clock",
        )

    aa = job.action_args
    max_chars = int(aa.get("max_chars", _DEFAULT_MAX_CHARS))
    failure_threshold = int(aa.get("failure_threshold", _DEFAULT_FAILURE_THRESHOLD))
    permission = aa.get("permission", _DEFAULT_PERMISSION)
    active_days: int | None = int(aa["active_days"]) if "active_days" in aa else None
    timeout = float(job.timeout_seconds or 600)
    jobs_dir = repo_root / "jobs"
    exec_done_dir = jobs_dir / "done"
    audit_path = records_path if records_path is not None else default_records_path(repo_root)
    state_file = memory_dir / ".reflect-state.json"
    fired_iso = format_timestamp(resolved_now)
    unknown_msg = _unknown_persona_message(job, persona_stems(memory_dir))
    if unknown_msg is not None:
        return Outcome.failed("USAGE_ERROR", unknown_msg)
    targets = _resolve_targets(job, memory_dir)

    state = load_reflect_state(state_file)
    applied = 0
    skipped = 0
    failed_lines: list[str] = []
    remaining_lines: list[str] = []
    truncated_lines: list[str] = []
    over_budget_lines: list[str] = []
    procedure_notes_lines: list[str] = []
    procedure_note_detail_lines: list[str] = []
    job_ok = True
    persona_error = False

    for stem in targets:
        persona_state = state.get(stem) or {"last_ts": None, "last_keys": [], "failures": 0}
        prior_state = persona_state
        try:
            persona_memory_dir = memory_dir / stem
            archive_episodes(persona_memory_dir, now=resolved_now)
            last_ts = persona_state.get("last_ts")
            last_keys = persona_state.get("last_keys") or []
            episodes = collect_new_episodes(
                persona_memory_dir, last_ts, seen_keys=last_keys,
            )
            if not episodes:
                skipped += 1
                append_reflect_audit(
                    audit_path,
                    job_id=job.id,
                    persona=stem,
                    outcome="no_episodes",
                    episodes=0,
                    chars=0,
                    remaining=0,
                    truncated=0,
                    reason="",
                    timestamp=resolved_now,
                    mandatory_bytes=0,
                    over_budget=False,
                    procedure_notes=[],
                )
                continue

            taken, remaining_count = select_batch(episodes, max_chars)
            if not taken:
                skipped += 1
                continue

            episode_rows = [json.loads(serialize_entry(e)) for e in taken]
            chars = sum(len(e.content) for e in taken)
            store = SemanticStore(
                persona_memory_dir / "semantic.jsonl",
                persona_stem=stem,
                commit_debounce_sec=commit_debounce_sec,
            )
            all_active = store.active()
            if active_days is None:
                prompt_active = all_active
            else:
                cutoff = resolved_now - timedelta(days=active_days)
                prompt_active = [
                    a for a in all_active
                    if a.kind not in ("fact", "preference") or a.ts >= cutoff
                ]
            active = [a.to_dict() for a in prompt_active]
            mb_before = mandatory_bytes(all_active)
            prompt = _build_reflect_prompt(
                stem=stem,
                episodes=episode_rows,
                active=active,
                mandatory_bytes=mb_before,
            )
            engine, model = _engine_model(job, persona_dir=persona_dir, stem=stem)
            idem_base = f"reflect:{job.id}:{fired_iso}:{stem}"

            def _call_llm(body: str, *, retry: bool) -> Outcome:
                key = f"{idem_base}:retry" if retry else idem_base
                agent_dir = persona_dir / stem
                return enqueue_fn(
                    body,
                    engine,
                    model,
                    timeout,
                    key,
                    jobs_dir,
                    exec_done_dir,
                    persona_name=stem,
                    persona_dir=agent_dir if agent_dir.is_dir() else persona_dir,
                    permission=permission,
                )

            def _try_apply(
                body: str,
                *,
                enforce_limit: bool,
            ) -> tuple[ApplyReport | None, ReflectionResult | None, list[str]]:
                try:
                    reflection = parse_reflection(body)
                except ReflectionParseError as exc:
                    return None, None, [str(exc).splitlines()[0]]
                violations = check_reflection(
                    reflection, active=store.active(), enforce_limit=enforce_limit,
                )
                if violations:
                    return None, reflection, violations
                ts = to_storage_datetime(resolved_now)
                run_id = f"{ts.strftime('%Y%m%dT%H%M')}-{stem}"
                try:
                    report = apply_reflection(store, reflection, run_id=run_id, ts=ts)
                except MltgntError as exc:  # store errors such as MemoryFormatError, not reply problems
                    raise _StoreWriteError(
                        f"semantic store {store.path}: {_first_line(exc)}"
                    ) from exc
                except ValueError as exc:
                    return None, reflection, [_first_line(exc)]
                except Exception as exc:
                    raise _StoreWriteError(
                        f"semantic store {store.path}: {_first_line(exc)}"
                    ) from exc
                return report, reflection, []

            llm_outcome = _call_llm(prompt, retry=False)
            reason = ""
            outcome = "failed"
            audit_truncated = 0
            applied_procedure_notes: list[str] = []

            if llm_outcome.outcome != "ok":
                reason = llm_outcome.code or "enqueue failed"
                persona_state = record_failure(persona_state)
                failed_lines.append(f"{stem}: {reason}")
            else:
                raw = llm_outcome.body
                report, reflection, problems = _try_apply(raw, enforce_limit=True)
                if report is not None:
                    persona_state = advance_state(persona_state, taken)
                    applied += 1
                    outcome = "applied"
                    audit_truncated = report.truncated
                    applied_procedure_notes = list(reflection.procedure_notes) if reflection else []
                    if report.truncated > 0:
                        truncated_lines.append(f"{stem}: {report.truncated}")
                else:
                    llm_outcome2 = _call_llm(
                        _build_retry_prompt(prompt, problems), retry=True,
                    )
                    if llm_outcome2.outcome != "ok":
                        reason = llm_outcome2.code or "retry enqueue failed"
                        persona_state = record_failure(persona_state)
                        failed_lines.append(f"{stem}: {reason}")
                    else:
                        raw2 = llm_outcome2.body
                        report2, reflection2, problems2 = _try_apply(raw2, enforce_limit=False)
                        if report2 is not None:
                            persona_state = advance_state(persona_state, taken)
                            applied += 1
                            outcome = "applied"
                            audit_truncated = report2.truncated
                            applied_procedure_notes = (
                                list(reflection2.procedure_notes) if reflection2 else []
                            )
                            if report2.truncated > 0:
                                truncated_lines.append(f"{stem}: {report2.truncated}")
                        else:
                            reason = problems2[0]
                            persona_state = record_failure(persona_state)
                            failed_lines.append(f"{stem}: {reason}")

            if int(persona_state.get("failures", 0)) >= failure_threshold:
                job_ok = False

            state[stem] = persona_state
            save_reflect_state(state_file, state, commit_debounce_sec=commit_debounce_sec)

            if remaining_count > 0:
                remaining_lines.append(f"{stem}: {remaining_count}")

            mb_after = mandatory_bytes(store.active())
            audit_over_budget = mb_after > reflection_rules.MANDATORY_BUDGET_BYTES
            if outcome == "applied" and audit_over_budget:
                over_budget_lines.append(f"{stem}: {mb_after} bytes")
            if outcome == "applied" and applied_procedure_notes:
                procedure_notes_lines.append(f"{stem}: {len(applied_procedure_notes)}")
                for note in applied_procedure_notes:
                    normalized = (
                        note.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
                    )
                    procedure_note_detail_lines.append(f"- {stem}: {normalized}")

            append_reflect_audit(
                audit_path,
                job_id=job.id,
                persona=stem,
                outcome=outcome,
                episodes=len(taken),
                chars=chars,
                remaining=remaining_count,
                truncated=audit_truncated,
                reason=reason,
                timestamp=resolved_now,
                mandatory_bytes=mb_after,
                over_budget=audit_over_budget,
                procedure_notes=applied_procedure_notes,
            )

        except Exception as exc:
            line = _first_line(exc)
            _log.exception(
                "memory_reflect job %s: persona %s failed: %s", job.id, stem, line,
            )
            try:
                state[stem] = record_failure(prior_state)
                save_reflect_state(
                    state_file, state, commit_debounce_sec=commit_debounce_sec,
                )
            except Exception:
                _log.exception(
                    "memory_reflect job %s: persona %s: cannot save state", job.id, stem,
                )
            try:
                append_reflect_audit(
                    audit_path,
                    job_id=job.id,
                    persona=stem,
                    outcome="failed",
                    episodes=0,
                    chars=0,
                    remaining=0,
                    truncated=0,
                    reason=line,
                    timestamp=resolved_now,
                )
            except Exception:
                _log.exception(
                    "memory_reflect job %s: persona %s: cannot write audit", job.id, stem,
                )
            failed_lines.append(f"{stem}: {line}")
            persona_error = True

    parts: list[str] = [
        f"applied {applied}",
        f"no new episodes {skipped}",
    ]
    if failed_lines:
        parts.append("failed: " + "; ".join(failed_lines))
    if remaining_lines:
        parts.append("remaining: " + "; ".join(remaining_lines))
    if truncated_lines:
        parts.append("truncated: " + "; ".join(truncated_lines))
    if over_budget_lines:
        parts.append("over budget: " + "; ".join(over_budget_lines))
    if procedure_notes_lines:
        parts.append("procedure notes: " + "; ".join(procedure_notes_lines))
    summary = ", ".join(parts)
    if persona_error:
        job_ok = False
    if not job_ok:
        detail = "; ".join(failed_lines) if failed_lines else summary
        return Outcome.failed("REFLECT_FAILED", detail)
    if procedure_note_detail_lines:
        summary = summary + "\n" + "\n".join(procedure_note_detail_lines)
    return Outcome.ok(summary)

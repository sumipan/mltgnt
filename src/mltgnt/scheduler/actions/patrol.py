"""Scheduler patrol action: observe, decide, speak, post."""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ghdag.io import append_jsonl

from mltgnt.ask.service import expire_asks, post_ask
from mltgnt.ask.store import AskOption, AskStore, AskStoreError
from mltgnt.config.language import get_language_pack
from mltgnt.interfaces import id_map
from mltgnt.interfaces.media import MediaClient
from mltgnt.memory import format_timestamp
from mltgnt.memory.turn_records import PATROL_SOURCE_TAG, patrol_dedupe_key
from mltgnt.patrol.contract import Reply, Violation, parse_reply
from mltgnt.patrol.rules import (
    Observation,
    PatrolApproval,
    PostTargetSnapshot,
    QuietConfig,
    compute_ack_until,
    decide,
    is_active_time,
)
from mltgnt.patrol.state import (
    PatrolPosts,
    ack_inbox_replies,
    expire_approvals,
    load_approvals,
    load_state,
    new_approval_id,
    record_approval,
    record_post,
    set_approval_status,
)
from mltgnt.exceptions import ScheduleConfigError
from mltgnt.scheduler.models import ScheduleJob, check_patrol_approvers
from mltgnt.skill.declarations import DeclaredLine, DeclarationResult
from mltgnt.skill.models import SkillMeta
from mltgnt.skill.outcome import Outcome

SkillRunner = Callable[[ScheduleJob], Outcome]
PostFn = Callable[[ScheduleJob, str, str | None], str | None]
MemoryFn = Callable[..., bool]

_log = logging.getLogger(__name__)


def _chargeable_count(posts: PatrolPosts) -> int:
    return sum(1 for p in posts.posts if not p.urgent_only)


def _truncate_detail(detail: str, *, limit: int = 300) -> str:
    if len(detail) <= limit:
        return detail
    return detail[:limit]


_VIOLATION_GUIDANCE: dict[str, str] = {
    "empty": (
        "Reply must start with PATROL_TARGETS: on its own line and include post text."
    ),
    "targets_count": (
        "Include exactly one PATROL_TARGETS: line in the reply."
    ),
    "targets_json": (
        "PATROL_TARGETS value must be a JSON string array or only list eligible ids."
    ),
    "targets_duplicate": "Each target id may appear only once in PATROL_TARGETS.",
    "silent_with_text": (
        "Use PATROL_TARGETS: [] only when the reply has no body text."
    ),
    "target_not_allowed": (
        "Every id in PATROL_TARGETS must be one of the eligible candidate ids."
    ),
    "targets_incomplete": (
        "When cover_all is enabled, PATROL_TARGETS must list every eligible id."
    ),
    "text_empty": "Add non-empty post text after the PATROL_TARGETS line.",
    "text_too_long": (
        "Shorten the post text to fit within the configured character limit."
    ),
    "approval_count": (
        "Declare at most one approval-required action per reply."
    ),
    "approval_silent": (
        "Do not declare an approval-required action when PATROL_TARGETS is empty."
    ),
}


def _violation_example_targets(
    violation: Violation,
    eligible_ids: tuple[str, ...],
    *,
    cover_all: bool,
) -> list[str]:
    if violation.code == "silent_with_text":
        return []
    if cover_all:
        return list(eligible_ids)
    if eligible_ids:
        return [eligible_ids[0]]
    return []


def _build_speak_retry_input(
    upstream: str,
    violation: Violation,
    eligible_ids: tuple[str, ...],
    *,
    cover_all: bool,
) -> str:
    code = violation.code
    guidance = _VIOLATION_GUIDANCE.get(
        code,
        "Fix the PATROL_TARGETS line and body to satisfy the patrol reply contract.",
    )
    example_ids = _violation_example_targets(
        violation, eligible_ids, cover_all=cover_all
    )
    example = (
        "PATROL_EXAMPLE: PATROL_TARGETS: "
        + json.dumps(example_ids, ensure_ascii=False)
    )
    lines = [
        upstream,
        "",
        f"PATROL_VIOLATION: {code}",
        f"PATROL_GUIDANCE: {guidance}",
        example,
    ]
    if violation.code == "targets_incomplete" and violation.missing:
        lines.append(
            "PATROL_MISSING_TARGETS: "
            + json.dumps(list(violation.missing), ensure_ascii=False)
        )
    return "\n".join(lines) + "\n"


def append_patrol_audit(
    audit_path: Path,
    *,
    job_id: str,
    allowed: bool,
    reason: str,
    eligible_ids: tuple[str, ...],
    selected_ids: tuple[str, ...],
    chargeable_posts_today: int,
    permission: str,
    timestamp: datetime,
    violations: tuple[str, ...] = (),
    detail: str | None = None,
) -> None:
    entry: dict[str, object] = {
        "event_type": "patrol_decision",
        "job_id": job_id,
        "allowed": allowed,
        "reason": reason,
        "eligible_target_ids": list(eligible_ids),
        "selected_target_ids": list(selected_ids),
        "chargeable_posts_today": chargeable_posts_today,
        "permission": permission,
        "timestamp": timestamp.isoformat(),
    }
    if violations:
        entry["violation"] = list(violations)
    if detail is not None:
        entry["detail"] = detail
    try:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        append_jsonl(audit_path, entry)
    except OSError as exc:
        _log.warning("audit append failed: %s", exc)


def append_patrol_approval_audit(
    audit_path: Path,
    *,
    job_id: str,
    action: str,
    declaration: str,
    target_ids: tuple[str, ...],
    post_id: str,
    approval_id: str,
    timestamp: datetime,
) -> None:
    entry: dict[str, object] = {
        "event_type": "patrol_approval",
        "job_id": job_id,
        "action": action,
        "approval_id": approval_id,
        "declaration": declaration,
        "target_ids": list(target_ids),
        "post_id": post_id,
        "timestamp": timestamp.isoformat(),
    }
    try:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        append_jsonl(audit_path, entry)
    except OSError as exc:
        _log.warning("approval audit append failed: %s", exc)


def _run_approved_proposals(
    job: ScheduleJob,
    *,
    state_dir: Path,
    audit_path: Path,
    skill_registry: dict[str, SkillMeta],
    post: PostFn,
    run_approved: Callable[[ScheduleJob, DeclaredLine, str], DeclarationResult],
    now: datetime,
    ask_client: MediaClient | None = None,
    ask_store: AskStore | None = None,
) -> None:
    expired = expire_approvals(state_dir, job.id, now)
    for appr in expired:
        append_patrol_approval_audit(
            audit_path,
            job_id=job.id,
            action="expired",
            declaration=appr.declaration,
            target_ids=tuple(t.id for t in appr.targets),
            post_id=appr.post_id,
            approval_id=appr.approval_id,
            timestamp=now,
        )

    if ask_client is not None and ask_store is not None:
        try:
            expire_asks(
                client=ask_client,
                store=ask_store,
                receivers=(),
                now=now,
            )
        except AskStoreError as exc:
            _log.warning("patrol ask expire failed: %s", exc)

    def audit(appr: PatrolApproval, action: str) -> None:
        append_patrol_approval_audit(
            audit_path,
            job_id=job.id,
            action=action,
            declaration=appr.declaration,
            target_ids=tuple(t.id for t in appr.targets),
            post_id=appr.post_id,
            approval_id=appr.approval_id,
            timestamp=now,
        )

    def post_result(appr: PatrolApproval, text: str) -> None:
        _post_result(job, post, text, appr)

    approvals = load_approvals(state_dir, job.id, now)
    for appr in approvals:
        label = f"[{appr.approval_id}] "
        if appr.status == "running":
            # A process stopped while the action ran; never run it again.
            if (
                set_approval_status(
                    state_dir, job.id, appr.post_id, "failed", now, expect="running"
                )
                is None
            ):
                continue
            audit(appr, "failed")
            post_result(
                appr,
                f"{label}{appr.declaration}: interrupted; it may or may not have run",
            )
            continue
        if appr.status != "approved":
            continue
        meta = skill_registry.get(appr.skill)
        decl = None
        if meta is not None:
            for candidate_decl in meta.declarations:
                if candidate_decl.name == appr.declaration:
                    decl = candidate_decl
                    break
        if meta is None or decl is None:
            if (
                set_approval_status(
                    state_dir, job.id, appr.post_id, "failed", now, expect="approved"
                )
                is None
            ):
                continue
            audit(appr, "failed")
            post_result(appr, f"{label}{appr.declaration}: failed")
            continue

        if (
            set_approval_status(
                state_dir, job.id, appr.post_id, "running", now, expect="approved"
            )
            is None
        ):
            continue
        line = DeclaredLine(
            skill=appr.skill,
            skill_dir=meta.path.parent,
            declaration=decl,
            payload=appr.payload,
            raw="",
        )
        idem = f"patrol:{job.id}:approval:{appr.post_id}"
        result = run_approved(job, line, idem)
        if result.status == "done":
            set_approval_status(state_dir, job.id, appr.post_id, "done", now)
            audit(appr, "done")
            post_result(appr, label + (result.text or f"{appr.declaration}: done"))
        else:
            set_approval_status(state_dir, job.id, appr.post_id, "failed", now)
            audit(appr, "failed")
            post_result(appr, f"{label}{appr.declaration}: failed")


def _post_result(
    job: ScheduleJob, post: PostFn, text: str, appr: PatrolApproval
) -> None:
    """Post an approval result once; a failed post is logged, never retried."""
    try:
        posted = post(job, text, appr.thread_id)
    except Exception as exc:  # noqa: BLE001 - the post is a unit of work; log and go on
        _log.error(
            "patrol: result post raised for job=%s approval=%s (%s); "
            "the result is not posted again",
            job.id,
            appr.approval_id,
            exc,
        )
        return
    if posted is None:
        _log.error(
            "patrol: result post returned no id for job=%s approval=%s; "
            "the result is not posted again",
            job.id,
            appr.approval_id,
        )


def _eligible_speak_payload(
    observation: Observation, eligible_ids: tuple[str, ...]
) -> str:
    by_id = {c.id: c for c in observation.candidates}
    selected = [by_id[cid] for cid in eligible_ids if cid in by_id]
    payload = {
        "candidates": [
            {
                "id": c.id,
                "title": c.title,
                "urgent": c.urgent,
                "signature": c.signature,
                "detail": dict(c.detail),
            }
            for c in selected
        ],
        "context": dict(observation.context),
    }
    return json.dumps(payload, ensure_ascii=False)


_DEFAULT_SPEAK_PERMISSION = "text_only"
_SPEAK_ONLY_KEYS = ("engine", "model", "permission")


def _validate_speak_overrides(job: ScheduleJob) -> str | None:
    for key in _SPEAK_ONLY_KEYS:
        if key not in job.action_args:
            continue
        value = job.action_args[key]
        if not isinstance(value, str) or not value:
            return f"action_args.{key} must be a non-empty string"
    return None


def _validate_skills(
    job: ScheduleJob,
    skill_registry: dict[str, SkillMeta],
) -> tuple[str, str] | str:
    aa = job.action_args
    observe = aa.get("observe_skill")
    speak = aa.get("speak_skill")
    if not observe or not speak:
        return "observe_skill and speak_skill are required"
    if not isinstance(observe, str) or not isinstance(speak, str):
        return "observe_skill and speak_skill must be strings"
    obs_meta = skill_registry.get(observe)
    sp_meta = skill_registry.get(speak)
    if obs_meta is None or sp_meta is None:
        return "observe_skill and speak_skill must be registered skills"
    if not obs_meta.run:
        return f"observe_skill {observe} must be a run skill"
    if sp_meta.run:
        return f"speak_skill {speak} must not be a run skill"
    for label, sm in (("observe_skill", obs_meta), ("speak_skill", sp_meta)):
        for decl in sm.declarations:
            if not decl.run:
                return (
                    f"{label} {sm.name} declares run-less "
                    f"declaration {decl.name!r}"
                )
    return (observe, speak)


def run_patrol_action(
    job: ScheduleJob,
    *,
    skill_runner: SkillRunner,
    post: PostFn,
    record_memory: MemoryFn | None,
    state_dir: Path,
    audit_path: Path,
    skill_registry: dict[str, SkillMeta],
    default_tz: str,
    space_for_job: Callable[[ScheduleJob], str],
    run_approved: Callable[[ScheduleJob, DeclaredLine, str], DeclarationResult],
    now: datetime | None = None,
    inbox_dir: Path | None = None,
    ask_client: MediaClient | None = None,
    ask_store: AskStore | None = None,
) -> Outcome:
    resolved_now = now or datetime.now(ZoneInfo(job.timezone))
    tz = resolved_now.tzinfo
    if tz is None:
        return Outcome.failed(
            "USAGE_ERROR",
            f"job {job.id}: patrol requires timezone-aware clock",
        )

    try:
        quiet = QuietConfig.from_mapping(job.action_args.get("quiet"))
    except ValueError as exc:
        return Outcome.failed("USAGE_ERROR", f"job {job.id}: {exc}")

    skill_check = _validate_skills(job, skill_registry)
    if isinstance(skill_check, str):
        return Outcome.failed("USAGE_ERROR", f"job {job.id}: {skill_check}")
    observe_skill, speak_skill = skill_check

    override_err = _validate_speak_overrides(job)
    if override_err is not None:
        return Outcome.failed("USAGE_ERROR", f"job {job.id}: {override_err}")

    if "cover_all" in job.action_args and not isinstance(
        job.action_args["cover_all"], bool
    ):
        return Outcome.failed(
            "USAGE_ERROR",
            f"job {job.id}: action_args.cover_all must be a boolean",
        )
    cover_all = bool(job.action_args.get("cover_all", False))

    try:
        approvers = check_patrol_approvers(job.id, job.action_args)
    except ScheduleConfigError as exc:
        return Outcome.failed("USAGE_ERROR", f"job {job.id}: {exc}")

    speak_permission: str = job.action_args.get(
        "permission", _DEFAULT_SPEAK_PERMISSION
    )

    if inbox_dir is not None:
        ack_inbox_replies(state_dir, job.id, inbox_dir, resolved_now)

    _run_approved_proposals(
        job,
        state_dir=state_dir,
        audit_path=audit_path,
        skill_registry=skill_registry,
        post=post,
        run_approved=run_approved,
        now=resolved_now,
        ask_client=ask_client,
        ask_store=ask_store,
    )

    state = load_state(state_dir, job.id, resolved_now)
    chargeable = _chargeable_count(state.posts)

    if not is_active_time(resolved_now, quiet):
        append_patrol_audit(
            audit_path,
            job_id=job.id,
            allowed=False,
            reason="outside_active_hours",
            eligible_ids=(),
            selected_ids=(),
            chargeable_posts_today=chargeable,
            permission=speak_permission,
            timestamp=resolved_now,
        )
        return Outcome.ok()

    observe_job = replace(
        job,
        action="skill",
        action_args={
            **{
                k: v
                for k, v in job.action_args.items()
                if k not in _SPEAK_ONLY_KEYS
            },
            "skill": observe_skill,
        },
    )
    obs_outcome = skill_runner(observe_job)
    if obs_outcome.outcome != "ok":
        code = obs_outcome.code or "FAILED"
        if obs_outcome.detail:
            obs_detail = _truncate_detail(f"{code}: {obs_outcome.detail}")
        else:
            obs_detail = code
        append_patrol_audit(
            audit_path,
            job_id=job.id,
            allowed=False,
            reason="observation_error",
            eligible_ids=(),
            selected_ids=(),
            chargeable_posts_today=chargeable,
            permission=speak_permission,
            timestamp=resolved_now,
            detail=obs_detail,
        )
        return Outcome.ok()

    obs_raw = obs_outcome.body
    try:
        observation = Observation.from_json(obs_raw, tz=tz)  # type: ignore[arg-type]
    except ValueError as exc:
        append_patrol_audit(
            audit_path,
            job_id=job.id,
            allowed=False,
            reason="observation_error",
            eligible_ids=(),
            selected_ids=(),
            chargeable_posts_today=chargeable,
            permission=speak_permission,
            timestamp=resolved_now,
            detail=_truncate_detail(f"invalid_json: {exc}"),
        )
        return Outcome.ok()

    if observation.error:
        append_patrol_audit(
            audit_path,
            job_id=job.id,
            allowed=False,
            reason="observation_error",
            eligible_ids=(),
            selected_ids=(),
            chargeable_posts_today=chargeable,
            permission=speak_permission,
            timestamp=resolved_now,
            detail=_truncate_detail(observation.error),
        )
        return Outcome.ok()

    approvals = load_approvals(state_dir, job.id, resolved_now)
    decision = decide(
        observation,
        quiet,
        state.posts,
        state.acks,
        resolved_now,
        approvals,
    )
    if not decision.allowed:
        append_patrol_audit(
            audit_path,
            job_id=job.id,
            allowed=False,
            reason=decision.reason,
            eligible_ids=decision.eligible_ids,
            selected_ids=(),
            chargeable_posts_today=chargeable,
            permission=speak_permission,
            timestamp=resolved_now,
        )
        return Outcome.ok()

    speak_payload = _eligible_speak_payload(observation, decision.eligible_ids)
    speak_args = {
        **job.action_args,
        "skill": speak_skill,
        "permission": speak_permission,
    }
    if job.persona and not speak_args.get("persona"):
        speak_args["persona"] = job.persona
    speak_job = replace(
        job,
        action="skill",
        action_args=speak_args,
        upstream_output=speak_payload,
    )

    def _run_speak(
        upstream: str,
    ) -> tuple[Reply | Violation | Outcome, DeclaredLine | None]:
        sj = replace(speak_job, upstream_output=upstream)
        speak_outcome = skill_runner(sj)
        if speak_outcome.outcome != "ok":
            return speak_outcome, None
        proposals = tuple(
            line
            for line in speak_outcome.declarations
            if line.declaration.approval
        )
        parsed = parse_reply(
            speak_outcome.body,
            decision.eligible_ids,
            quiet.text_max_chars,
            cover_all=cover_all,
            proposal_count=len(proposals),
        )
        proposal_line = proposals[0] if len(proposals) == 1 else None
        return parsed, proposal_line

    def _speak_failed(
        failed: Outcome, violations: tuple[str, ...] = ()
    ) -> Outcome:
        code = failed.code or "FAILED"
        detail = (
            _truncate_detail(f"{code}: {failed.detail}") if failed.detail else code
        )
        append_patrol_audit(
            audit_path,
            job_id=job.id,
            allowed=False,
            reason="speak_error",
            eligible_ids=decision.eligible_ids,
            selected_ids=(),
            chargeable_posts_today=chargeable,
            permission=speak_permission,
            timestamp=resolved_now,
            violations=violations,
            detail=detail,
        )
        return Outcome.failed(
            code, f"job {job.id}: speak skill failed: {failed.detail}"
        )

    first_reply, first_proposal = _run_speak(speak_payload)
    if isinstance(first_reply, Outcome):
        return _speak_failed(first_reply)
    reply: Reply | None = None
    proposal_line: DeclaredLine | None = None
    retry_violations: tuple[str, ...] = ()
    if isinstance(first_reply, Reply):
        reply = first_reply
        proposal_line = first_proposal
    else:
        retry_input = _build_speak_retry_input(
            speak_payload,
            first_reply,
            decision.eligible_ids,
            cover_all=cover_all,
        )
        second_reply, second_proposal = _run_speak(retry_input)
        if isinstance(second_reply, Outcome):
            return _speak_failed(second_reply, (first_reply.code,))
        if isinstance(second_reply, Reply):
            reply = second_reply
            proposal_line = second_proposal
            retry_violations = (first_reply.code,)
        else:
            append_patrol_audit(
                audit_path,
                job_id=job.id,
                allowed=False,
                reason="reply_invalid",
                eligible_ids=decision.eligible_ids,
                selected_ids=(),
                chargeable_posts_today=chargeable,
                permission=speak_permission,
                timestamp=resolved_now,
                violations=(first_reply.code, second_reply.code),
            )
            return Outcome.ok()

    if not reply.targets:
        append_patrol_audit(
            audit_path,
            job_id=job.id,
            allowed=False,
            reason="speaker_silent",
            eligible_ids=decision.eligible_ids,
            selected_ids=(),
            chargeable_posts_today=chargeable,
            permission=speak_permission,
            timestamp=resolved_now,
            violations=retry_violations,
        )
        return Outcome.ok()

    by_id = {c.id: c for c in observation.candidates}
    selected = [by_id[tid] for tid in reply.targets]
    urgent_only = all(c.urgent for c in selected)

    thread: str | None = None
    if len(reply.targets) == 1:
        only_id = reply.targets[0]
        for post_rec in reversed(state.posts.posts):
            if any(t.id == only_id for t in post_rec.targets):
                thread = post_rec.thread_id
                break

    space = space_for_job(job)
    post_text = reply.text
    approval_id = ""
    if proposal_line is not None:
        approval_id = new_approval_id(state_dir, job.id, resolved_now)
        hint = get_language_pack().patrol_approval_hint.replace(
            "{approval_id}", approval_id
        )
        post_text = f"{reply.text}\n\n{hint}"
    post_id = post(job, post_text, thread)
    if post_id is None:
        return Outcome.failed("POST_FAILED", f"job {job.id}: patrol post failed")
    if thread is not None:
        thread_id = thread
    else:
        try:
            _, thread_id = id_map.resolve_message_id(post_id)
        except ValueError:
            _log.warning(
                "patrol: post succeeded but message id lacks space separator "
                "(expected '<space>:<message>'); job=%s post_id=%s",
                job.id,
                post_id,
            )
            thread_id = post_id

    snapshots = tuple(
        PostTargetSnapshot(id=c.id, signature=c.signature) for c in selected
    )
    ack_until = compute_ack_until(resolved_now, quiet)
    if proposal_line is not None:
        record_approval(
            state_dir,
            job.id,
            PatrolApproval(
                approval_id=approval_id,
                post_id=post_id,
                thread_id=thread_id,
                space=space,
                skill=speak_skill,
                declaration=proposal_line.declaration.name,
                payload=proposal_line.payload,
                targets=snapshots,
                created_at=resolved_now,
                expires_at=ack_until,
                status="pending",
                approvers=approvers,
            ),
            resolved_now,
        )
        append_patrol_approval_audit(
            audit_path,
            job_id=job.id,
            action="proposed",
            declaration=proposal_line.declaration.name,
            target_ids=reply.targets,
            post_id=post_id,
            approval_id=approval_id,
            timestamp=resolved_now,
        )
        if ask_client is not None and ask_store is not None:
            react = getattr(ask_client, "react", None)
            if callable(react):
                lang = get_language_pack()
                ask_text = lang.patrol_ask_text.replace(
                    "{declaration}", proposal_line.declaration.name
                ).replace("{approval_id}", approval_id)
                try:
                    post_ask(
                        ask_client,
                        ask_store,
                        space=space,
                        thread=thread_id,
                        text=ask_text,
                        options=(
                            AskOption("approve", lang.patrol_ask_approve_label),
                        ),
                        now=resolved_now,
                        expires_at=ack_until,
                        audience=approvers or (),
                        payload={
                            "kind": "patrol_approval",
                            "job_id": job.id,
                            "approval_id": approval_id,
                            "post_id": post_id,
                        },
                    )
                except Exception as exc:
                    _log.warning("patrol ask post failed: %s", exc)

    updated = record_post(
        state_dir,
        job.id,
        space=space,
        post_id=post_id,
        thread_id=thread_id,
        posted_at=resolved_now,
        targets=snapshots,
        urgent_only=urgent_only,
        config=quiet,
        now=resolved_now,
    )

    if record_memory is not None and job.persona:
        ts = format_timestamp(resolved_now)
        try:
            record_memory(
                job.persona,
                "assistant",
                f"[patrol] {reply.text}",
                ts,
                source_tag=PATROL_SOURCE_TAG,
                dedupe_key=patrol_dedupe_key(job.id, post_id),
            )
        except Exception as exc:
            _log.warning("memory append failed: %s", exc)

    append_patrol_audit(
        audit_path,
        job_id=job.id,
        allowed=True,
        reason="ok",
        eligible_ids=decision.eligible_ids,
        selected_ids=reply.targets,
        chargeable_posts_today=_chargeable_count(updated.posts),
        permission=speak_permission,
        timestamp=resolved_now,
        violations=retry_violations,
    )
    return Outcome.ok()

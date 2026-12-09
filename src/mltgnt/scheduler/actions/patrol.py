"""Scheduler patrol action: observe, decide, speak, post."""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from mltgnt.patrol.contract import Reply, Violation, parse_reply
from mltgnt.patrol.rules import (
    Observation,
    PostTargetSnapshot,
    QuietConfig,
    decide,
    is_active_time,
)
from mltgnt.patrol.state import PatrolPosts, load_state, record_post
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.models import SkillMeta

SkillRunner = Callable[[ScheduleJob], tuple[bool, str]]
PostFn = Callable[[ScheduleJob, str, str | None], str | None]
MemoryFn = Callable[..., bool]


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
        with audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"[patrol] audit append failed: {exc}", file=sys.stderr)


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
    return (observe, speak)


def run_patrol_action(
    job: ScheduleJob,
    *,
    run_skill: SkillRunner,
    post: PostFn,
    record_memory: MemoryFn | None,
    state_dir: Path,
    audit_path: Path,
    skill_registry: dict[str, SkillMeta],
    default_tz: str,
    space_for_job: Callable[[ScheduleJob], str],
    now: datetime | None = None,
) -> tuple[bool, str]:
    resolved_now = now or datetime.now(ZoneInfo(job.timezone or default_tz))
    tz = resolved_now.tzinfo
    if tz is None:
        return False, f"job {job.id}: patrol requires timezone-aware clock"

    try:
        quiet = QuietConfig.from_mapping(job.action_args.get("quiet"))
    except ValueError as exc:
        return False, f"job {job.id}: {exc}"

    skill_check = _validate_skills(job, skill_registry)
    if isinstance(skill_check, str):
        return False, f"job {job.id}: {skill_check}"
    observe_skill, speak_skill = skill_check

    override_err = _validate_speak_overrides(job)
    if override_err is not None:
        return False, f"job {job.id}: {override_err}"

    if "cover_all" in job.action_args and not isinstance(
        job.action_args["cover_all"], bool
    ):
        return (
            False,
            f"job {job.id}: action_args.cover_all must be a boolean",
        )
    cover_all = bool(job.action_args.get("cover_all", False))

    speak_permission: str = job.action_args.get(
        "permission", _DEFAULT_SPEAK_PERMISSION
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
        return True, ""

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
    ok, obs_raw = run_skill(observe_job)
    if not ok:
        if not obs_raw or not obs_raw.strip():
            obs_detail = "exit_nonzero"
        else:
            obs_detail = _truncate_detail(f"exit_nonzero: {obs_raw}")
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
        return True, ""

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
        return True, ""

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
        return True, ""

    decision = decide(
        observation, quiet, state.posts, state.acks, resolved_now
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
        return True, ""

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

    def _run_speak(upstream: str) -> Reply | Violation:
        sj = replace(speak_job, upstream_output=upstream)
        ok_speak, raw_reply = run_skill(sj)
        if not ok_speak:
            return Violation("empty")
        return parse_reply(
            raw_reply,
            decision.eligible_ids,
            quiet.text_max_chars,
            cover_all=cover_all,
        )

    first = _run_speak(speak_payload)
    reply: Reply | None = None
    retry_violations: tuple[str, ...] = ()
    if isinstance(first, Reply):
        reply = first
    else:
        retry_input = _build_speak_retry_input(
            speak_payload,
            first,
            decision.eligible_ids,
            cover_all=cover_all,
        )
        second = _run_speak(retry_input)
        if isinstance(second, Reply):
            reply = second
            retry_violations = (first.code,)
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
                violations=(first.code, second.code),
            )
            return True, ""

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
        return True, ""

    by_id = {c.id: c for c in observation.candidates}
    selected = [by_id[tid] for tid in reply.targets]
    urgent_only = all(c.urgent for c in selected)

    thread: str | None = None
    if len(reply.targets) == 1:
        only_id = reply.targets[0]
        for post_rec in reversed(state.posts.posts):
            if any(t.id == only_id for t in post_rec.targets):
                thread = post_rec.post_id
                break

    space = space_for_job(job)
    post_id = post(job, reply.text, thread)
    if post_id is None:
        return False, f"job {job.id}: patrol post failed"

    snapshots = tuple(
        PostTargetSnapshot(id=c.id, signature=c.signature) for c in selected
    )
    updated = record_post(
        state_dir,
        job.id,
        space=space,
        post_id=post_id,
        posted_at=resolved_now,
        targets=snapshots,
        urgent_only=urgent_only,
        config=quiet,
        now=resolved_now,
    )

    if record_memory is not None and job.persona:
        ts = resolved_now.strftime("%Y-%m-%d %H:%M")
        try:
            record_memory(
                job.persona,
                "assistant",
                f"[patrol] {reply.text}",
                ts,
                source_tag="[scheduled]",
                dedupe_key=f"patrol:{job.id}:{post_id}",
            )
        except Exception as exc:
            print(f"[patrol] memory append failed: {exc}", file=sys.stderr)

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
    return True, ""

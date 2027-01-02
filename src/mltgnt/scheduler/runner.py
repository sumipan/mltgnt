from __future__ import annotations

import json
import logging
import os
import random
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from uuid import uuid4
from zoneinfo import ZoneInfo

from mltgnt.config import default_records_path
from mltgnt.exceptions import ConfigError, MltgntError
from mltgnt.interfaces.events import EventReceiver, RunEvent, emit_event
from mltgnt.interfaces.id_map import resolve_message_id, to_conversation_id
from mltgnt.interfaces.media import adapt_client
from mltgnt.scheduler.actions.skill import _exit_code_for, run_skill
from mltgnt.skill.declarations import DeclaredLine, DeclarationError
from mltgnt.skill.outcome import Outcome
from mltgnt.scheduler.base_runner import BaseRunner
from mltgnt.scheduler.loader import (
    _check_dependency_targets,
    _DependencyTargetError,
    load_schedule_jobs,
)
from mltgnt.scheduler.models import (
    check_patrol_approvers,
    DAY_NAMES,
    ActionFn,
    SCHEDULE_ACTIONS,
    ScheduleJob,
    _parse_hhmm,
    _to_minutes_since_midnight,
)
from mltgnt.memory import format_timestamp
from mltgnt.memory.turn_records import SCHEDULED_SOURCE_TAG, scheduled_dedupe_base
from mltgnt.scheduler.state import (
    _PROCESS_TOKEN,
    DailyMark,
    KnownJob,
    RunningMarker,
    SchedulePaths,
    _hash_offset,
    atomic_write_text,
    marker_is_live,
)

from mltgnt._turn_display import persona_post_options

_log = logging.getLogger(__name__)

_APPEND_MEMORY_FN_REMOVED: Any = object()
_REMOVED_ARG_HINTS: dict[str, str] = {
    "default_slack_post_kwargs": "Pass default_post_kwargs={...} instead.",
    "persona_post_kwargs_resolver": "Pass persona_post_display=True instead.",
    "notify_channel_resolver": "Pass persona_channels={...} and default_channel=... instead.",
    "declaration_context": "Pass declaration_values={...} instead.",
    "actions": (
        "Write a script-only skill and run it with action: skill. "
        f"Available actions: {', '.join(SCHEDULE_ACTIONS)}."
    ),
}


def exit_code_for_outcome(outcome: Outcome) -> int:
    """Map a skill ``Outcome`` to the process exit code used by scheduled skill runs."""
    return _exit_code_for(outcome)


class _ChainWait:
    """Tracks chained jobs started by one ``run_once`` call so it can wait for them."""

    def __init__(self, jobs: Sequence[ScheduleJob], notify: bool) -> None:
        self.jobs = list(jobs)
        self.notify = notify
        self._cond = threading.Condition()
        self._count = 0

    def add(self) -> None:
        with self._cond:
            self._count += 1

    def done(self) -> None:
        with self._cond:
            self._count -= 1
            self._cond.notify_all()

    def wait(self) -> None:
        with self._cond:
            self._cond.wait_for(lambda: self._count <= 0)


def _writes_daily_marks(job: ScheduleJob) -> bool:
    return job.mode != "interval" and not job.chain_every_run


@dataclass(frozen=True)
class DependsResult:
    """Outcome of ``_resolve_depends``.

    ``dates`` maps each upstream id that has a mark to the date that mark is
    filed under (it can differ from the dependent's own date).
    """

    status: str
    dates: dict[str, date] = field(default_factory=dict)


if TYPE_CHECKING:
    from mltgnt.config import MemoryConfig, SchedulerConfig
    from mltgnt.interfaces.media import MediaClient
    from mltgnt.interfaces.turn import TurnHandler
    from mltgnt.skill.models import SkillMeta

class PersonaScheduler(BaseRunner):
    """
    Intended to tick every 1 second. Started as a daemon thread from main.

    Persona-related callbacks are injected via __init__ (OSS split).
    Scheduled application work runs as a skill (action: skill).
    """

    def __init__(
        self,
        slack: "MediaClient | None",
        *,
        config: Optional["SchedulerConfig"] = None,
        state_dir: Optional[Path] = None,
        yaml_path: Optional[Path] = None,
        salt: str = "",
        timezone: str | None = None,
        jobs: Optional[list[ScheduleJob]] = None,
        notify_channel_resolver: object = _APPEND_MEMORY_FN_REMOVED,
        persona_channels: Mapping[str, str] | None = None,
        default_channel: str | None = None,
        record_memory: bool = False,
        repo_root: Optional[Path] = None,
        persona_dir: Optional[Path] = None,
        actions: object = _APPEND_MEMORY_FN_REMOVED,
        memory_config: Optional["MemoryConfig"] = None,
        turn_handler: Optional["TurnHandler"] = None,
        state_keep_days: int = 30,
        declaration_context: object = _APPEND_MEMORY_FN_REMOVED,
        declaration_values: Mapping[str, str] | None = None,
        persona_post_display: bool = False,
        default_post_kwargs: Mapping[str, str] | None = None,
        declaration_receivers: dict[str, Callable[[ScheduleJob, DeclaredLine], None]] | None = None,
        patrol_inbox_dir: Path | None = None,
        event_receivers: Sequence[EventReceiver] = (),
        append_memory_fn: Any = _APPEND_MEMORY_FN_REMOVED,
        default_slack_post_kwargs: object = _APPEND_MEMORY_FN_REMOVED,
        persona_post_kwargs_resolver: object = _APPEND_MEMORY_FN_REMOVED,
    ) -> None:
        for _name, _value in (
            ("default_slack_post_kwargs", default_slack_post_kwargs),
            ("persona_post_kwargs_resolver", persona_post_kwargs_resolver),
            ("notify_channel_resolver", notify_channel_resolver),
            ("declaration_context", declaration_context),
            ("actions", actions),
        ):
            if _value is not _APPEND_MEMORY_FN_REMOVED:
                raise ConfigError(
                    f"{_name} was removed from PersonaScheduler",
                    hint=_REMOVED_ARG_HINTS[_name],
                )
        if append_memory_fn is not _APPEND_MEMORY_FN_REMOVED:
            raise ConfigError(
                "append_memory_fn was removed from PersonaScheduler",
                hint="Pass record_memory=True together with memory_config=MemoryConfig(...) instead.",
            )
        if state_dir is not None:
            resolved_state_dir = state_dir
        elif config is not None:
            resolved_state_dir = config.state_dir
        else:
            resolved_state_dir = None

        if resolved_state_dir is None:
            raise ConfigError(
                "PersonaScheduler needs a state directory: pass "
                "config=SchedulerConfig(...) or state_dir=...",
                hint="Pass state_dir=Path(...) or config=SchedulerConfig(state_dir=...).",
            )

        if yaml_path is not None:
            resolved_yaml_path = yaml_path
        elif config is not None:
            resolved_yaml_path = config.schedule_yaml
        else:
            resolved_yaml_path = None

        if resolved_yaml_path is None and jobs is None:
            raise ConfigError(
                "PersonaScheduler needs a schedule: pass config=SchedulerConfig(...), "
                "yaml_path=..., or jobs=[...]",
                hint=(
                    "Pass yaml_path=Path(...), jobs=[...], or "
                    "config=SchedulerConfig(schedule_yaml=...)."
                ),
            )

        if timezone is not None:
            resolved_tz = timezone
        elif config is not None:
            resolved_tz = config.timezone
        else:
            raise ConfigError(
                "PersonaScheduler needs a time zone (SchedulerConfig.timezone): pass "
                "config=SchedulerConfig(..., timezone=...) or timezone=...",
                hint=(
                    'Pass timezone="UTC" (an IANA time zone name) or '
                    "config=SchedulerConfig(..., timezone=...)."
                ),
            )
        try:
            if not resolved_tz:
                raise ValueError("empty time zone")
            ZoneInfo(resolved_tz)
        except (ValueError, KeyError) as exc:
            raise ConfigError(
                f"PersonaScheduler: invalid time zone {resolved_tz!r} (SchedulerConfig.timezone)",
                hint='Use an IANA time zone name for timezone=: "UTC" or the "Area/City" form.',
            ) from exc

        self._state_dir = resolved_state_dir
        self._yaml_path = resolved_yaml_path

        if config is not None:
            self._salt = salt or config.salt
        else:
            self._salt = salt

        self._default_tz = resolved_tz
        self.slack = slack
        self._media: Optional["MediaClient"] = adapt_client(slack) if slack is not None else None
        self.state_dir = self._state_dir
        self.yaml_path = self._yaml_path
        self.salt = self._salt
        self.repo_root = repo_root or Path(".")
        self.persona_dir = persona_dir or (self.repo_root / "agents")
        self._records_path = (
            config.records_path
            if config is not None and config.records_path is not None
            else default_records_path(self.repo_root)
        )
        self.paths = SchedulePaths(self._state_dir)
        self._state_keep_days = state_keep_days
        for _job in jobs or ():
            if _job.action == "patrol":
                check_patrol_approvers(_job.id, _job.action_args)
        self._jobs_override = jobs
        self._open_approval_warned: set[str] = set()
        self._reload_counter = 0
        self._jobs: list[ScheduleJob] = []
        self._jobs_lock = threading.Lock()
        self._daily_thread_lock = threading.Lock()
        self._calendar_date: Optional[date] = None
        self._scheduled_fired_slot: dict[str, tuple[date, int, int]] = {}
        self._fuzzy_last_dispatch_slot: dict[str, tuple[date, int, int]] = {}
        self._interval_last_fired: dict[str, datetime] = self.paths.load_all_interval_last_fired()
        self._running: set[str] = set()
        self._known_cache: dict[str, KnownJob] = {}
        self._run_lock = threading.Lock()
        self._busy_logged: dict[str, int] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        if record_memory and memory_config is None:
            raise ConfigError(
                "record_memory requires memory_config",
                hint="Pass memory_config=MemoryConfig(...) together with record_memory=True.",
            )

        self._memory_config = memory_config
        # Injected callbacks for OSS separation
        self._persona_channels = persona_channels
        self._default_channel = default_channel
        self._record_memory = record_memory
        self._persona_post_display = persona_post_display
        self._default_post_kwargs = (
            dict(default_post_kwargs) if default_post_kwargs is not None else None
        )
        self._patrol_memory_fn: Callable[..., bool] | None
        if record_memory:
            from functools import partial

            from mltgnt.memory import append_memory_entry

            self._patrol_memory_fn = partial(
                append_memory_entry, self._memory_config
            )
        else:
            self._patrol_memory_fn = None
        resolved_declaration_context: Callable[[ScheduleJob, datetime], dict[str, Any]] | None = None
        if declaration_values is not None:
            values = dict(declaration_values)

            def _values_declaration_context(
                _job: ScheduleJob, fired_at: datetime, /, *, _values=values
            ) -> dict[str, Any]:
                return {k: fired_at.strftime(v) for k, v in _values.items()}

            resolved_declaration_context = _values_declaration_context
        self._declaration_context = resolved_declaration_context
        self._declaration_receivers = dict(declaration_receivers or {})
        self._patrol_inbox_dir = patrol_inbox_dir
        self._event_receivers = tuple(event_receivers)
        self._actions: dict[str, ActionFn] = {}

        self._skill_registry = self._discover_skills()

        self._actions["skill"] = lambda job: run_skill(
            job,
            persona_dir=self.persona_dir,
            skill_registry=self._skill_registry,
            default_tz=self._default_tz,
            repo_root=self.repo_root,
            declaration_context=self._declaration_context,
            records_path=self._records_path,
        )

        if memory_config is not None and memory_config.use_dream_summary:
            from mltgnt.scheduler.actions.dream import run_dream_action

            def _memory_dream_action(job: ScheduleJob) -> Outcome:
                persona_stem = job.persona or str(job.action_args.get("persona", "")).strip()
                if not persona_stem:
                    return Outcome.failed(
                        "USAGE_ERROR",
                        f"job {job.id}: persona is not set",
                    )
                target_dir = self.persona_dir / persona_stem
                return run_dream_action(
                    job,
                    persona_dir=target_dir,
                    memory_config=memory_config,
                    timezone=self._default_tz,
                )

            self._actions["memory_dream"] = _memory_dream_action

        if memory_config is not None and memory_config.chat_memory_dir is not None:
            from mltgnt.scheduler.actions.reflect import run_reflect_action

            def _memory_reflect_action(job: ScheduleJob) -> Outcome:
                return run_reflect_action(
                    job,
                    memory_dir=memory_config.chat_memory_dir,
                    persona_dir=self.persona_dir,
                    repo_root=self.repo_root,
                    commit_debounce_sec=memory_config.commit_debounce_sec,
                    records_path=self._records_path,
                )

            self._actions["memory_reflect"] = _memory_reflect_action

        if turn_handler is not None:
            from mltgnt.scheduler.actions.turn import run_turn_action

            def _turn_action(job: ScheduleJob) -> Outcome:
                return run_turn_action(
                    job,
                    turn_handler=turn_handler,
                    channel=self.notify_channel(job),
                )

            self._actions["turn"] = _turn_action

        from mltgnt.patrol.asks import patrol_ask_store
        from mltgnt.scheduler.actions.patrol import run_patrol_action
        from mltgnt.scheduler.actions.skill import run_approved_declaration

        def _patrol_action(job: ScheduleJob) -> Outcome:
            return run_patrol_action(
                job,
                skill_runner=lambda skill_job: run_skill(
                    skill_job,
                    persona_dir=self.persona_dir,
                    skill_registry=self._skill_registry,
                    default_tz=self._default_tz,
                    repo_root=self.repo_root,
                    declaration_context=self._declaration_context,
                    keep_approval_lines=True,
                    records_path=self._records_path,
                ),
                post=self._post_with_id,
                record_memory=self._patrol_memory_fn,
                state_dir=self._state_dir,
                audit_path=self._records_path,
                skill_registry=self._skill_registry,
                default_tz=self._default_tz,
                space_for_job=self.notify_channel,
                run_approved=lambda j, line, idem: run_approved_declaration(
                    j,
                    line,
                    idempotency_key=idem,
                    repo_root=self.repo_root,
                    default_tz=self._default_tz,
                    declaration_context=self._declaration_context,
                ),
                inbox_dir=self._patrol_inbox_dir,
                ask_client=self._media,
                ask_store=patrol_ask_store(self._state_dir),
            )

        self._actions["patrol"] = _patrol_action

    def register_action(self, name: str, fn: "ActionFn") -> None:
        raise ConfigError(
            "PersonaScheduler.register_action was removed",
            hint="Write a script-only skill and run it with action: skill.",
        )

    def _discover_skills(self) -> dict[str, "SkillMeta"]:
        from mltgnt.skill import discover

        return discover(paths=[self.repo_root / "skills"])

    def _load_all_jobs(self) -> list[ScheduleJob]:
        if self._jobs_override is not None:
            jobs = list(self._jobs_override)
            _check_dependency_targets(jobs)
            return jobs
        try:
            return load_schedule_jobs(self._yaml_path, default_timezone=self._default_tz)
        except MltgntError:
            raise
        except Exception as e:
            raise ConfigError(
                f"YAML load error: {e}",
                hint=f"Fix the YAML syntax in {self._yaml_path}.",
            ) from e

    def _load_jobs(self) -> list[ScheduleJob]:
        return [j for j in self._load_all_jobs() if j.enabled]

    def _detect_cycles(self, jobs: list[ScheduleJob]) -> list[str]:
        """Return job IDs that participate in a cycle."""
        dep_map = {j.id: j.depends_on for j in jobs}

        def has_cycle(start: str, path: set[str]) -> bool:
            if start in path:
                return True
            path.add(start)
            for dep in dep_map.get(start, []):
                if dep in dep_map and has_cycle(dep, path):
                    return True
            path.discard(start)
            return False

        cycled = []
        for jid in dep_map:
            if has_cycle(jid, set()):
                cycled.append(jid)
        return cycled

    def _missing_declaration_receivers(
        self,
        jobs: list[ScheduleJob],
        registry: dict[str, "SkillMeta"],
    ) -> list[str]:
        reasons: list[str] = []
        for job in jobs:
            if job.action != "skill":
                continue
            skill_name = job.action_args.get("skill")
            if not skill_name or not isinstance(skill_name, str):
                continue
            meta = registry.get(skill_name)
            if meta is None:
                continue
            for decl in meta.declarations:
                if decl.run or decl.memory:
                    continue
                if decl.name not in self._declaration_receivers:
                    reasons.append(
                        f"job {job.id!r} skill {skill_name!r} "
                        f"declaration {decl.name!r} has no receiver"
                    )
        return reasons

    def _unchecked_requires(
        self,
        jobs: list[ScheduleJob],
        registry: dict[str, "SkillMeta"],
    ) -> list[str]:
        from mltgnt.config import get_skill_config

        if get_skill_config().provided_capabilities is not None:
            return []
        reasons: list[str] = []
        for job in jobs:
            if job.action != "skill":
                continue
            skill_name = job.action_args.get("skill")
            if not skill_name or not isinstance(skill_name, str):
                continue
            meta = registry.get(skill_name)
            if meta is None or not meta.requires:
                continue
            reasons.append(
                f"job {job.id!r} skill {skill_name!r} has requires but "
                "SkillConfig(provided_capabilities=...) is not set"
            )
        return reasons

    def _never_firing_chains(self, jobs: list[ScheduleJob]) -> list[str]:
        by_id = {j.id: j for j in jobs}
        reasons: list[str] = []
        for job in jobs:
            if job.mode != "chained" or job.chain_every_run or job.every_day_at:
                continue
            for dep_id in job.depends_on:
                dep = by_id.get(dep_id)
                if dep is None or _writes_daily_marks(dep):
                    continue
                if dep.mode == "interval":
                    dep_detail = "(mode: interval)"
                else:
                    dep_detail = "(chain_every_run: true)"
                reasons.append(
                    f"job {job.id!r} depends on {dep_id!r} {dep_detail}, "
                    f"which writes no daily done mark, so {job.id!r} never fires; "
                    f"add chain_every_run: true to {job.id!r}"
                )
        return reasons

    def missing_declaration_receivers(self) -> list[str]:
        jobs = self._load_jobs()
        registry = self._discover_skills()
        return self._missing_declaration_receivers(jobs, registry)

    def reload_jobs(self) -> None:
        with self._jobs_lock:
            try:
                jobs = self._load_jobs()
            except ConfigError as e:
                _log.error(
                    "schedule reload failed: %s; continuing with previous jobs",
                    e,
                )
                return
            cycled = self._detect_cycles(jobs)
            if cycled:
                _log.error(
                    "job dependency cycle; fix depends_on. Disabling: %s",
                    cycled,
                )
                jobs = [j for j in jobs if j.id not in cycled]
            never = self._never_firing_chains(jobs)
            if never:
                _log.error("chained jobs never fire: %s", "; ".join(never))
                return
            try:
                registry = self._discover_skills()
            except Exception as exc:
                _log.error(
                    "skill discovery failed: %s; continuing with previous jobs and skills",
                    exc,
                )
                return
            missing = self._missing_declaration_receivers(jobs, registry)
            if missing:
                _log.error("declaration receivers missing: %s", "; ".join(missing))
                return
            unchecked = self._unchecked_requires(jobs, registry)
            if unchecked:
                _log.error(
                    "skill requires unchecked: %s",
                    "; ".join(unchecked),
                )
                return
            self._warn_open_patrol_approvals(jobs, registry)
            self._skill_registry = registry
            self._jobs = jobs

    def _warn_open_patrol_approvals(
        self,
        jobs: list[ScheduleJob],
        registry: dict[str, "SkillMeta"],
    ) -> None:
        for job in jobs:
            if job.action != "patrol" or "approvers" in job.action_args:
                continue
            if job.id in self._open_approval_warned:
                continue
            speak = job.action_args.get("speak_skill")
            meta = registry.get(speak) if isinstance(speak, str) else None
            if meta is None or not any(d.approval for d in meta.declarations):
                continue
            self._open_approval_warned.add(job.id)
            _log.warning(
                "patrol job %r: anyone in the space can approve or cancel "
                "actions of speak skill %r; set action_args.approvers to the "
                "author ids allowed to answer",
                job.id,
                speak,
            )

    def notify_channel(self, job: ScheduleJob) -> str:
        if job.space:
            return job.space
        if (
            self._persona_channels is not None
            and job.persona
            and job.persona in self._persona_channels
        ):
            return self._persona_channels[job.persona]
        if self._default_channel is not None:
            return self._default_channel
        return ""

    def _should_notify_slack(self, job: ScheduleJob) -> bool:
        return job.notify == "post"

    def _post_expected(self, job: ScheduleJob) -> bool:
        return self._should_notify_slack(job) and self._media is not None

    def _settle_post_failure(
        self,
        job: ScheduleJob,
        d: date,
        msg: str,
        fired_at: datetime,
        *,
        marks_state: bool,
        notify: bool,
    ) -> Outcome:
        try:
            kept: Path | None = self.paths.save_unsent(job.id, d, msg)
            detail = f"job {job.id}: report not posted; text kept in {kept}"
        except OSError as exc:
            kept = None
            detail = f"job {job.id}: report not posted; text not kept: {exc}"
            _log.error(
                "report text (%d chars) of %s could not be kept: %s",
                len(msg),
                job.id,
                exc,
            )
        _log.error("report post failed: %s; report text kept in %s", job.id, kept)
        if marks_state:
            self._mark_failed(job, d, reason=f"POST_FAILED {detail}"[:400])
        fail_text = (
            f"[schedule] Job failed `{job.id}`\n"
            f"```\nPOST_FAILED\n{detail[-400:]}\n```"
        )
        if self._post_with_id(job, fail_text) is None:
            _log.error(
                "failure notice of %s was not posted either; "
                "check the media client and channel",
                job.id,
            )
        self._record_to_memory(job, fail_text, False, fired_at)
        return Outcome.failed("POST_FAILED", detail)

    def _record_to_memory(
        self,
        job: ScheduleJob,
        post_text: str,
        success: bool,
        fired_at: datetime,
        *,
        memory_text: str = "",
    ) -> None:
        """Record schedule-task results into memory.

        Condition: job.memory is True AND job.notify is not silent.
        Absorb exceptions as warnings so Slack-posted state is not corrupted.
        """
        if job.action == "turn":
            return
        if not job.memory:
            return
        if not self._should_notify_slack(job):
            return
        if not self._record_memory:
            return
        persona_stem = job.persona or ""
        if not persona_stem:
            return
        if success and memory_text:
            post_text = memory_text
        if success and not post_text:
            # Nothing was posted, so there is nothing to remember either.
            return
        ts = format_timestamp(fired_at)
        dedupe_base = scheduled_dedupe_base(job.id, fired_at)
        content_assistant = ("[FAILED] " if not success else "") + (
            post_text or "Failed"
        )
        try:
            from mltgnt.memory import append_memory_entry

            assert self._memory_config is not None
            append_memory_entry(
                self._memory_config,
                persona_stem,
                "user",
                f"[schedule task: {job.id}]",
                ts,
                source_tag=SCHEDULED_SOURCE_TAG,
                dedupe_key=f"{dedupe_base}:user",
            )
            append_memory_entry(
                self._memory_config,
                persona_stem,
                "assistant",
                content_assistant,
                ts,
                source_tag=SCHEDULED_SOURCE_TAG,
                dedupe_key=f"{dedupe_base}:assistant",
            )
        except Exception as e:
            _log.warning(
                "Memory record failed %s: %s; fix append_memory_entry write",
                job.id,
                e,
            )


    def _fallback_post_kwargs(self) -> dict[str, Any]:
        if self._default_post_kwargs is not None:
            return dict(self._default_post_kwargs)
        return {}

    def _post_with_id(
        self,
        job: ScheduleJob,
        text: str,
        thread: str | None = None,
    ) -> str | None:
        if not self._should_notify_slack(job):
            return None
        if self.slack is None:
            _log.warning(
                "Slack not initialized; skip notify for job %s; "
                "pass Slack or set notify: silent",
                job.id,
            )
            return None
        if job.persona and self._persona_post_display:
            try:
                from mltgnt.persona import load_persona

                fm = load_persona(job.persona, persona_dir=self.persona_dir).fm
                post_kwargs = persona_post_options(fm)
            except Exception as e:
                _log.warning(
                    "Persona load failed %s: %s; fix the persona file",
                    job.persona,
                    e,
                )
                post_kwargs = self._fallback_post_kwargs()
        else:
            post_kwargs = self._fallback_post_kwargs()
        if self._media is not None:
            channel = self.notify_channel(job)
            thread_arg = thread if thread is not None else post_kwargs.get("thread_ts")
            extra: dict[str, Any] = {k: v for k, v in post_kwargs.items() if k != "thread_ts"}
            if job.notify_silent:
                extra["silent"] = True
            if job.daily_thread and thread_arg is None:
                result, parent = self._post_in_daily_thread(job, text, channel, extra)
                self._emit_scheduled_post(job, text, channel, parent, result)
                return result
            result = self._media.post(text, channel, thread_arg, extra=extra or None)
            self._emit_scheduled_post(job, text, channel, thread_arg, result)
            return result
        return None

    def _emit_scheduled_post(
        self,
        job: ScheduleJob,
        text: str,
        channel: str,
        thread: str | None,
        result: str | None,
    ) -> None:
        if not self._event_receivers or not result:
            return
        if thread is not None:
            thread_id = thread
        else:
            try:
                thread_id = resolve_message_id(result)[1]
            except ValueError:
                thread_id = result
        try:
            conversation_id = to_conversation_id(channel, thread_id)
        except ValueError:
            conversation_id = ""
        emit_event(
            self._event_receivers,
            RunEvent(
                kind="scheduled_post",
                phase="finished",
                run_id=uuid4().hex,
                conversation_id=conversation_id,
                persona=job.persona or "",
                at=datetime.now(ZoneInfo(job.timezone)),
                text=text,
                job_id=job.id,
            ),
        )

    def _daily_thread_date(self, job: ScheduleJob) -> date:
        return datetime.now(ZoneInfo(job.timezone)).date()

    def _post_in_daily_thread(
        self,
        job: ScheduleJob,
        text: str,
        channel: str,
        extra: dict[str, Any],
    ) -> tuple[str | None, str | None]:
        group = job.daily_thread or ""
        assert self._media is not None
        with self._daily_thread_lock:
            d = self._daily_thread_date(job)
            broken = False
            try:
                parents = self.paths.load_daily_thread(group, d)
            except ValueError as e:
                _log.warning(
                    "daily thread state %s is unusable (%s); posting without a thread",
                    self.paths.daily_thread_path(group, d),
                    e,
                )
                parents = {}
                broken = True
            parent = parents.get(channel)
            result = self._media.post(text, channel, parent, extra=extra or None)
            if parent is None and result:
                try:
                    _, native_id = resolve_message_id(result)
                except ValueError:
                    return result, parent
                new_parents = {channel: native_id} if broken else {**parents, channel: native_id}
                try:
                    self.paths.save_daily_thread(group, d, new_parents)
                except OSError as e:
                    _log.warning(
                        "cannot save daily thread state %s: %s",
                        self.paths.daily_thread_path(group, d),
                        e,
                    )
            return result, parent

    def _post(self, job: ScheduleJob, text: str) -> None:
        self._post_with_id(job, text)

    def _mark_done(self, job: ScheduleJob, d: date) -> None:
        p = self.paths.done_path(job.id, d)
        atomic_write_text(p, f"ok\t{datetime.now().isoformat(timespec='seconds')}\n")

    def _is_done(self, job: ScheduleJob, d: date) -> bool:
        return self.paths.done_path(job.id, d).is_file()

    def _mark_failed(self, job: ScheduleJob, d: date, reason: str = "") -> None:
        p = self.paths.failed_path(job.id, d)
        line = f"failed\t{datetime.now().isoformat(timespec='seconds')}"
        if reason:
            line += f"\t{reason}"
        atomic_write_text(p, line + "\n")

    def _is_failed(self, job: ScheduleJob, d: date) -> bool:
        return self.paths.failed_path(job.id, d).is_file()

    def _mark_skipped(self, job: ScheduleJob, d: date) -> None:
        p = self.paths.skipped_path(job.id, d)
        atomic_write_text(p, f"skipped\t{datetime.now().isoformat(timespec='seconds')}\n")

    def _is_skipped(self, job: ScheduleJob, d: date) -> bool:
        return self.paths.skipped_path(job.id, d).is_file()

    def _read_failed_reason(self, job_id: str, d: date) -> str:
        """Read the failure reason from a failed marker. Empty string if none."""
        p = self.paths.failed_path(job_id, d)
        try:
            parts = p.read_text(encoding="utf-8").strip().split("\t", 2)
            return parts[2] if len(parts) >= 3 else ""
        except OSError:
            return ""

    def _resolve_depends(
        self,
        job: ScheduleJob,
        d: date,
        due_at: datetime,
        now: datetime | None = None,
    ) -> DependsResult:
        """Find the upstream marks ``job`` waits for on ``d``.

        Status is ``ok``, ``pending``, ``failed`` or ``skipped``. An upstream
        writes its mark under its own local start date, so when no mark exists
        under ``d`` the mark of the day before counts if it was settled within
        24 hours before ``due_at`` and either the zones differ or it settled
        after local midnight of ``d`` (a run that crossed midnight).
        """
        with self._jobs_lock:
            by_id = {j.id: j for j in self._jobs}
        job_tz = ZoneInfo(job.timezone)
        midnight = datetime(d.year, d.month, d.day, tzinfo=job_tz)
        dates: dict[str, date] = {}
        marks: dict[str, DailyMark | None] = {}
        for dep_id in job.depends_on:
            mark = self.paths.read_mark(dep_id, d)
            if mark is not None:
                dates[dep_id] = d
                marks[dep_id] = mark
                continue
            prev = d - timedelta(days=1)
            mark = self.paths.read_mark(dep_id, prev)
            if mark is not None:
                upstream = by_id.get(dep_id)
                other_zone = upstream is not None and upstream.timezone != job.timezone
                s_at = mark.settled_at
                if (
                    s_at > due_at - timedelta(hours=24)
                    and (now is None or s_at <= now)
                    and (other_zone or s_at >= midnight)
                ):
                    dates[dep_id] = prev
                    marks[dep_id] = mark
                    continue
            marks[dep_id] = None
        return DependsResult(self._status_of(job, marks), dates)

    @staticmethod
    def _status_of(job: ScheduleJob, marks: Mapping[str, DailyMark | None]) -> str:
        for dep_id in job.depends_on:
            mark = marks.get(dep_id)
            if mark is None:
                return "pending"
            if mark.status == "failed":
                return "failed"
            if mark.status == "skipped":
                return "skipped"
        return "ok"

    def _chain_failure_text(self, job: ScheduleJob, result: DependsResult) -> str:
        """Text for chain-failure notify. Include dependency failure reason when present."""
        reasons: list[str] = []
        for dep_id, dep_date in result.dates.items():
            if self.paths.failed_path(dep_id, dep_date).is_file():
                r = self._read_failed_reason(dep_id, dep_date)
                if r:
                    reasons.append(f"{dep_id}: {r[:200]}")
        text = f"[schedule] Skipped due to dependency failure: `{job.id}` (chain failure)"
        if reasons:
            detail = "\n".join(reasons)
            text += f"\n```\n{detail}\n```"
        return text

    def _read_planned_minute(self, job: ScheduleJob, d: date) -> Optional[int]:
        path = self.paths.planned_path(job.id, d)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return int(data["run_minute"])
        except Exception:
            return None

    def _write_planned_minute(self, job: ScheduleJob, d: date, run_minute: int) -> None:
        path = self.paths.planned_path(job.id, d)
        atomic_write_text(path, json.dumps({"run_minute": run_minute}, ensure_ascii=False))

    def _ensure_planned_fuzzy(self, job: ScheduleJob, d: date, z: ZoneInfo) -> int:
        existing = self._read_planned_minute(job, d)
        if existing is not None:
            return existing
        start_m, end_m, span = job.window_minutes()
        salt = self.salt or "default_salt"
        if job.fuzzy_method == "hash":
            off = _hash_offset(job.id, d.isoformat(), salt, span)
        else:
            off = random.randrange(span)
        run_minute = start_m + off
        self._write_planned_minute(job, d, run_minute)
        return run_minute

    def _maybe_handle_missed_fuzzy(
        self,
        job: ScheduleJob,
        d: date,
        now_min: int,
        end_m: int,
    ) -> None:
        if now_min <= end_m:
            return
        if self._is_done(job, d):
            return
        if self._is_failed(job, d):
            return
        missed_p = self.paths.missed_path(job.id, d)
        if missed_p.is_file():
            return
        atomic_write_text(missed_p, "missed\n")
        self._apply_missed_policy(
            job,
            d,
            f"[schedule] Did not finish within window (missed): `{job.id}` {d.isoformat()}",
        )

    def _apply_missed_policy(self, job: ScheduleJob, d: date, text: str) -> None:
        """Apply ``on_window_missed`` after the ``missed/`` mark has been written."""
        if job.on_window_missed == "notify":
            self._post(job, text)
        elif job.on_window_missed == "silent":
            _log.info("missed (silent): %s %s", job.id, d.isoformat())
        if job.on_window_missed == "mark_done":
            self._mark_done(job, d)

    def _ensure_known(self, job: ScheduleJob, now: datetime) -> datetime:
        """Return when this scheduler first saw ``job`` with its current time settings."""
        cached = self._known_cache.get(job.id)
        if cached is None:
            cached = self.paths.read_known(job.id)
        if (
            cached is not None
            and cached.every_day_at == job.every_day_at
            and cached.timezone == job.timezone
        ):
            self._known_cache[job.id] = cached
            return cached.since
        known = KnownJob(
            every_day_at=job.every_day_at,
            timezone=job.timezone,
            since=now,
            job_id=job.id,
        )
        try:
            self.paths.write_known(known)
        except OSError as exc:
            _log.warning(
                "cannot write known-job record for %s: %s; "
                "check state directory permissions",
                job.id,
                exc,
            )
        self._known_cache[job.id] = known
        return now

    def _report_missed_scheduled(
        self, job: ScheduleJob, now: datetime, since: datetime
    ) -> None:
        """Record and handle the due minutes of ``job`` that passed without a start."""
        z = ZoneInfo(job.timezone)
        th, tm = job.target_hhmm_scheduled()
        today = now.astimezone(z).date()
        for d in (today - timedelta(days=1), today):
            if job.every_week_on and DAY_NAMES[d.weekday()] not in job.every_week_on:
                continue
            due = datetime(d.year, d.month, d.day, th, tm, tzinfo=z)
            if now < due + timedelta(minutes=1):
                continue
            if now - due > timedelta(hours=24):
                continue
            if due < since:
                continue
            if self.paths.read_mark(job.id, d) is not None:
                continue
            if self.paths.missed_path(job.id, d).is_file():
                continue
            if self._busy_reason(job.id) is not None:
                continue
            atomic_write_text(self.paths.missed_path(job.id, d), "missed\n")
            _log.warning(
                "missed run: %s did not start on %s at %s (%s); not run late",
                job.id,
                d.isoformat(),
                job.every_day_at,
                job.timezone,
            )
            self._apply_missed_policy(
                job,
                d,
                f"[schedule] Did not run at its scheduled time (missed): "
                f"`{job.id}` {d.isoformat()} {job.every_day_at}",
            )

    def build_command(self, job: ScheduleJob) -> list[str]:
        if job.action in ("noop", "skill"):
            return []
        raise ValueError(f"Unsupported action: {job.action}")

    def execute_action(self, job: ScheduleJob) -> Outcome:
        if job.action == "noop":
            _log.debug("noop: %s", job.id)
            return Outcome.ok()

        if job.action in self._actions:
            return self._actions[job.action](job)

        raise ValueError(f"Unsupported action: {job.action}")

    def _fire_chain_every_run(
        self,
        upstream: ScheduleJob,
        d: date,
        output: str,
        chain_wait: Optional[_ChainWait] = None,
    ) -> None:
        """Spawn every ``chain_every_run`` job that depends on ``upstream``.

        Unlike date-marked chains, these fire after *each* successful run of the
        upstream job and receive its output text as ``upstream_output``.
        """
        if chain_wait is not None:
            candidates = chain_wait.jobs
        else:
            with self._jobs_lock:
                candidates = list(self._jobs)
        dependents = [
            j
            for j in candidates
            if j.chain_every_run and j.enabled and upstream.id in j.depends_on
        ]
        for dep in dependents:
            _log.info("chain_every_run: %s -> %s", upstream.id, dep.id)
            self._spawn_job(dep, d, upstream_output=output, chain_wait=chain_wait)

    def _write_running(
        self, job_id: str, run_date: date | None, daily: bool | None
    ) -> Optional[RunningMarker]:
        """Claim the running marker; return the holder when another process owns it."""
        try:
            started_at = datetime.now(ZoneInfo(self._default_tz))
            return self.paths.claim_running(
                RunningMarker(
                    job_id=job_id,
                    pid=os.getpid(),
                    started_at=started_at,
                    token=_PROCESS_TOKEN,
                    run_date=run_date,
                    daily=daily,
                )
            )
        except OSError as exc:
            _log.warning(
                "failed to write running file for %s: %s; "
                "check state directory permissions",
                job_id,
                exc,
            )
            return None

    def _remove_running(self, job_id: str) -> None:
        try:
            self.paths.release_running(job_id, os.getpid(), _PROCESS_TOKEN)
        except OSError as exc:
            _log.warning(
                "failed to remove running file for %s: %s; "
                "check state directory permissions",
                job_id,
                exc,
            )

    def _busy_reason(self, job_id: str) -> Optional[str]:
        with self._run_lock:
            if job_id in self._running:
                return "running in this scheduler"
        marker = self.paths.read_running(job_id)
        if (
            marker is not None
            and marker_is_live(marker)
            and not (marker.pid == os.getpid() and marker.token == _PROCESS_TOKEN)
        ):
            return f"running in process {marker.pid} since {marker.started_at.isoformat()}"
        return None

    def _is_busy(self, job: ScheduleJob) -> bool:
        reason = self._busy_reason(job.id)
        if reason is None:
            return False
        marker = self.paths.read_running(job.id)
        holder = marker.pid if marker is not None else 0
        if self._busy_logged.get(job.id) != holder:
            self._busy_logged[job.id] = holder
            _log.info("skip %s: %s", job.id, reason)
        return True

    def _clear_stale_running(self) -> None:
        running_dir = self.paths.running_dir
        if not running_dir.is_dir():
            return
        jobs_by_id: dict[str, ScheduleJob] | None = None
        jobs_loaded = False
        for path in sorted(running_dir.glob("*.json")):
            marker = self.paths.read_running(path.stem)
            if marker is not None and marker_is_live(marker):
                continue
            if marker is None:
                _log.warning(
                    "removing unreadable running file %s; the run it belonged to "
                    "(if any) left no result, check its job",
                    path,
                )
                self._unlink_running(path)
                continue
            if not jobs_loaded:
                jobs_loaded = True
                try:
                    jobs_by_id = {j.id: j for j in self._load_all_jobs()}
                except Exception as exc:
                    jobs_by_id = None
                    stale_ids = sorted(
                        p.stem
                        for p in running_dir.glob("*.json")
                        if (m := self.paths.read_running(p.stem)) is not None
                        and not marker_is_live(m)
                    )
                    _log.warning(
                        "cannot load the schedule to settle ended runs of %s: %s; "
                        "removing their running files, fix the schedule file",
                        ", ".join(stale_ids),
                        exc,
                    )
            if jobs_by_id is None:
                self._unlink_running(path)
                continue
            try:
                self._settle_dead_run(path, marker, jobs_by_id.get(path.stem))
            except Exception:
                _log.exception(
                    "cannot settle the ended run of %s; removing %s", path.stem, path
                )
                self._unlink_running(path)

    def _unlink_running(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            _log.warning(
                "failed to remove stale running file %s: %s; "
                "check state directory permissions",
                path,
                exc,
            )

    def _settle_dead_run(
        self, path: Path, marker: RunningMarker, job: ScheduleJob | None
    ) -> None:
        if job is None:
            _log.error(
                "run of %s ended: process %d is gone and the job is not in the "
                "schedule; removing %s",
                marker.job_id,
                marker.pid,
                path,
            )
            self._unlink_running(path)
            return
        daily = marker.daily if marker.daily is not None else _writes_daily_marks(job)
        run_date = marker.run_date
        if daily and run_date is None:
            run_date = marker.started_at.astimezone(ZoneInfo(job.timezone)).date()
        if (
            daily
            and run_date is not None
            and self.paths.read_mark(job.id, run_date) is not None
        ):
            _log.info(
                "run of %s ended after it wrote its mark; removing %s",
                job.id,
                path,
            )
            self._unlink_running(path)
            return
        detail = (
            f"process {marker.pid} ended during the run started at "
            f"{marker.started_at.isoformat(timespec='seconds')}"
        )
        if daily and run_date is not None:
            self._mark_failed(job, run_date, reason=f"PROCESS_ENDED {detail}"[:400])
        self._unlink_running(path)
        _log.error(
            "run of %s ended: %s; %s",
            job.id,
            detail,
            "marked failed" if daily else "no result was recorded",
        )
        text = f"[schedule] Job failed `{job.id}`\n```\nPROCESS_ENDED\n{detail}\n```"
        try:
            self._post(job, text)
        except Exception as exc:
            _log.error(
                "failure notice of %s was not posted: %s; check the media client and channel",
                job.id,
                exc,
            )

    def _settle(
        self,
        job: ScheduleJob,
        job_run: ScheduleJob,
        d: date,
        fired_at: datetime,
        *,
        marks_state: bool,
        notify: bool,
        fire_chain: bool,
        chain_wait: Optional[_ChainWait] = None,
    ) -> Outcome:
        try:
            if job_run.action == "skill":
                skill_name = job_run.action_args.get("skill")
                if skill_name:
                    meta = self._skill_registry.get(skill_name)
                    if meta is not None:
                        from mltgnt.skill.requires import (
                            requires_skip_message,
                            unmet_requires,
                        )

                        missing = unmet_requires(meta)
                        if missing:
                            if marks_state:
                                self._mark_skipped(job, d)
                            _log.info("skip (requires): %s", job.id)
                            skip_text = requires_skip_message(
                                skill_name, missing
                            )
                            if skip_text is not None and notify:
                                self._post(job, skip_text)
                            return Outcome.skipped("REQUIRES_UNMET")
            action_result = self.execute_action(job_run)
            if isinstance(action_result, Outcome):
                outcome = action_result
            else:
                outcome = Outcome.failed(
                    "CONTRACT_VIOLATION",
                    f"P5: action returned {type(action_result).__name__}",
                )
            if outcome.outcome == "ok":
                msg = outcome.body
                memory_note = "\n".join(
                    ln.payload.strip()
                    for ln in outcome.declarations
                    if ln.declaration.memory
                    and ln.mark == "ok"
                    and isinstance(ln.payload, str)
                    and ln.payload.strip()
                )
                for line in outcome.declarations:
                    if line.declaration.run or line.mark != "ok":
                        continue
                    receiver = self._declaration_receivers.get(
                        line.declaration.name
                    )
                    if receiver is None:
                        continue
                    try:
                        receiver(job_run, line)
                    except Exception as exc:
                        fail_detail = (
                            f"job {job.id}: declaration "
                            f"{line.declaration.name} failed: {exc}"
                        )
                        if marks_state:
                            self._mark_failed(job, d, reason=fail_detail[:400])
                        fail_text = (
                            f"[schedule] Job failed `{job.id}`\n"
                            f"```\nDECLARATION_FAILED\n{fail_detail[-400:]}\n```"
                        )
                        if notify:
                            self._post(job, fail_text)
                            self._record_to_memory(
                                job, fail_text, False, fired_at
                            )
                        return Outcome.failed("DECLARATION_FAILED", fail_detail)
                if notify and msg:
                    posted = self._post_with_id(job, msg)
                    if posted is None and self._post_expected(job):
                        return self._settle_post_failure(
                            job,
                            d,
                            msg,
                            fired_at,
                            marks_state=marks_state,
                            notify=notify,
                        )
                if marks_state:
                    self._mark_done(job, d)
                _log.info("success: %s", job.id)
                if notify:
                    self._record_to_memory(
                        job, msg, True, fired_at, memory_text=memory_note
                    )
                if fire_chain:
                    self._fire_chain_every_run(job, d, msg, chain_wait=chain_wait)
                return outcome
            if outcome.outcome == "skipped":
                if marks_state:
                    self._mark_skipped(job, d)
                _log.info("skip (outcome): %s", job.id)
                return outcome
            code = outcome.code or "FAILED"
            detail = outcome.detail or ""
            if marks_state:
                self._mark_failed(job, d, reason=detail[:400])
            _log.error("failure: %s: %s", job.id, code)
            snippet = detail.strip()[-400:] if detail.strip() else "(no details)"
            if len(detail.strip()) > 400:
                snippet = "…" + snippet
            fail_text = (
                f"[schedule] Job failed `{job.id}`\n"
                f"```\n{code}\n{snippet}\n```"
            )
            if notify:
                self._post(job, fail_text)
                self._record_to_memory(job, fail_text, False, fired_at)
            return outcome
        except Exception as exc:
            _log.exception("exception: %s", job.id)
            reason = f"{type(exc).__name__}: {exc}"
            if marks_state:
                self._mark_failed(job, d, reason=reason[:400])
            fail_text = (
                f"[schedule] Job raised `{job.id}`\n"
                f"```\n{reason[-400:]}\n```"
            )
            if notify:
                self._post(job, fail_text)
                self._record_to_memory(job, fail_text, False, fired_at)
            return Outcome.failed("UNHANDLED_EXCEPTION", reason)

    def run_once(
        self, job_id: str, *, notify: bool = False, chain: bool = False
    ) -> Outcome:
        jobs = self._load_all_jobs()
        job = next((j for j in jobs if j.id == job_id), None)
        if job is None:
            ids = ", ".join(sorted(j.id for j in jobs))
            hint = f"Valid job ids: {ids}." if ids else "No jobs are defined."
            if self._yaml_path is not None:
                hint += f" Defined in {self._yaml_path}."
            raise MltgntError(
                f"schedule job not found: {job_id!r}",
                code="SCHEDULE_JOB_NOT_FOUND",
                hint=hint,
            )
        registry = self._discover_skills()
        missing = self._missing_declaration_receivers([job], registry)
        if missing:
            raise DeclarationError(missing)
        unchecked = self._unchecked_requires([job], registry)
        if unchecked:
            raise ConfigError(
                "; ".join(unchecked),
                code="SKILL_REQUIRES_UNCHECKED",
                hint=(
                    "Set SkillConfig(provided_capabilities=...) to the "
                    "capability names your host provides."
                ),
            )
        running_path = self.paths.running_path(job_id)
        with self._run_lock:
            if job_id in self._running:
                raise MltgntError(
                    f"job is already running in this scheduler "
                    f"(process {os.getpid()}; marker file: {running_path})",
                    code="SCHEDULE_JOB_RUNNING",
                    hint="Wait for the running job to finish, then run it again.",
                )
            self._running.add(job_id)
        try:
            holder = self.paths.claim_running(
                RunningMarker(
                    job_id=job_id,
                    pid=os.getpid(),
                    started_at=datetime.now(ZoneInfo(self._default_tz)),
                    token=_PROCESS_TOKEN,
                    run_date=None,
                    daily=False,
                )
            )
        except OSError as exc:
            with self._run_lock:
                self._running.discard(job_id)
            raise MltgntError(
                f"cannot create running marker {running_path}: {exc}",
                code="SCHEDULE_STATE_UNWRITABLE",
                hint=f"Check that the state directory is writable: "
                f"{self.paths.running_dir}",
            ) from exc
        except BaseException:
            with self._run_lock:
                self._running.discard(job_id)
            raise
        if holder is not None:
            with self._run_lock:
                self._running.discard(job_id)
            raise MltgntError(
                f"job is already running in process {holder.pid} "
                f"since {holder.started_at.isoformat()} "
                f"(marker file: {running_path})",
                code="SCHEDULE_JOB_RUNNING",
                hint="Wait for the running job to finish, then run it again.",
            )
        waiter = _ChainWait(jobs, notify) if chain else None
        try:
            fired_at = datetime.now(ZoneInfo(self._default_tz))
            d = datetime.now(ZoneInfo(job.timezone)).date()
            outcome = self._settle(
                job,
                job,
                d,
                fired_at,
                marks_state=False,
                notify=notify,
                fire_chain=chain,
                chain_wait=waiter,
            )
        finally:
            with self._run_lock:
                self._running.discard(job_id)
            self._remove_running(job_id)
        if waiter is not None:
            waiter.wait()
        return outcome

    def _spawn_job(
        self,
        job: ScheduleJob,
        d: date,
        on_finish: Optional[Callable[[], None]] = None,
        upstream_output: Optional[str] = None,
        chain_wait: Optional[_ChainWait] = None,
    ) -> None:
        # chain_every_run jobs behave like interval jobs for state marks:
        # they may run many times per day, so never write done/skipped/failed.
        marks_state = _writes_daily_marks(job)
        job_run = replace(job, upstream_output=upstream_output) if upstream_output is not None else job

        def runner() -> None:
            fired_at = datetime.now(ZoneInfo(self._default_tz))
            try:
                self._settle(
                    job,
                    job_run,
                    d,
                    fired_at,
                    marks_state=marks_state,
                    notify=chain_wait.notify if chain_wait is not None else True,
                    fire_chain=True,
                    chain_wait=chain_wait,
                )
            finally:
                with self._run_lock:
                    self._running.discard(job.id)
                self._remove_running(job.id)
                if on_finish:
                    on_finish()
                if chain_wait is not None:
                    chain_wait.done()

        def refuse(reason: str) -> None:
            if upstream_output is not None:
                _log.error(
                    "chain_every_run dropped: %s is %s; "
                    "upstream output discarded (%d chars); "
                    "lengthen upstream interval or shorten downstream",
                    job.id,
                    reason,
                    len(upstream_output),
                )
            else:
                _log.info("not starting %s: %s", job.id, reason)

        with self._run_lock:
            if job.id in self._running:
                refuse("still running")
                return
            self._running.add(job.id)
        holder = self._write_running(job.id, d, marks_state)
        if holder is not None:
            with self._run_lock:
                self._running.discard(job.id)
            refuse(f"running in process {holder.pid} since {holder.started_at.isoformat()}")
            return
        self._busy_logged.pop(job.id, None)
        if chain_wait is not None:
            chain_wait.add()
        threading.Thread(target=runner, name=f"sec-sched-{job.id}", daemon=True).start()

    def tick(self, now: Optional[datetime] = None) -> None:
        if now is None:
            now = datetime.now(ZoneInfo(self._default_tz))
        elif now.tzinfo is None:
            now = now.replace(tzinfo=ZoneInfo(self._default_tz))

        self._reload_counter += 1
        if self._reload_counter >= 60:
            self._reload_counter = 0
            self.reload_jobs()

        with self._jobs_lock:
            jobs = list(self._jobs)

        tick_date = now.astimezone(ZoneInfo(self._default_tz)).date()
        if self._calendar_date != tick_date:
            self._calendar_date = tick_date
            self._scheduled_fired_slot.clear()
            self._fuzzy_last_dispatch_slot.clear()
            try:
                removed = self.paths.prune(tick_date, self._state_keep_days)
            except Exception as exc:
                _log.warning(
                    "state prune failed: %s; check state directory permissions",
                    exc,
                )
            else:
                if removed:
                    _log.info("state prune removed %d file(s)", removed)

        for job in jobs:
            if job.chain_every_run:
                # fired only by _fire_chain_every_run after the upstream job succeeds
                continue
            z = ZoneInfo(job.timezone)
            local = now.astimezone(z)
            d = local.date()
            now_min = _to_minutes_since_midnight(local.hour, local.minute)

            since: datetime = now
            if job.mode in ("scheduled", "chained"):
                try:
                    since = self._ensure_known(job, now)
                    if job.mode == "scheduled":
                        self._report_missed_scheduled(job, now, since)
                except Exception:
                    _log.exception("missed-run check failed for %s", job.id)

            if job.every_week_on and DAY_NAMES[d.weekday()] not in job.every_week_on:
                continue

            if job.mode not in ("interval", "chained"):
                if self._is_done(job, d):
                    continue
                if self._is_failed(job, d):
                    continue
                if self._is_skipped(job, d):
                    continue

            if job.mode == "scheduled":
                th, tm = job.target_hhmm_scheduled()
                if local.hour != th or local.minute != tm:
                    continue
                slot = (d, th, tm)
                if self._scheduled_fired_slot.get(job.id) == slot:
                    continue
                th_due = datetime(d.year, d.month, d.day, th, tm, tzinfo=z)
                depends = self._resolve_depends(job, d, th_due, now)
                dep_status = depends.status
                if dep_status == "failed":
                    if not self._is_failed(job, d):
                        self._mark_failed(job, d)
                        if job.on_chain_failure == "abort_notify":
                            self._post(job, self._chain_failure_text(job, depends))
                    continue
                if dep_status == "skipped":
                    self._mark_skipped(job, d)
                    continue
                if dep_status == "pending":
                    continue
                if self._is_busy(job):
                    continue
                self._scheduled_fired_slot[job.id] = slot
                self._spawn_job(job, d)
                continue

            if job.mode == "interval":
                assert job.interval_minutes
                last = self._interval_last_fired.get(job.id)
                if last is not None:
                    elapsed = (now - last).total_seconds() / 60
                    if elapsed < job.interval_minutes:
                        continue
                if self._is_busy(job):
                        continue
                self._interval_last_fired[job.id] = now
                self.paths.write_interval_last_fired(job.id, now)
                self._spawn_job(job, d)
                continue

            if job.mode == "fuzzy_window":
                start_m, end_m, _span = job.window_minutes()
                self._maybe_handle_missed_fuzzy(job, d, now_min, end_m)
                if self._is_done(job, d):
                    continue
                if now_min < start_m or now_min > end_m:
                    continue
                run_minute = self._ensure_planned_fuzzy(job, d, z)
                if now_min < run_minute:
                    continue
                run_due = datetime(
                    d.year, d.month, d.day, run_minute // 60, run_minute % 60, tzinfo=z
                )
                depends = self._resolve_depends(job, d, run_due, now)
                dep_status = depends.status
                if dep_status == "failed":
                    if not self._is_failed(job, d):
                        self._mark_failed(job, d)
                        if job.on_chain_failure == "abort_notify":
                            self._post(job, self._chain_failure_text(job, depends))
                    continue
                if dep_status == "skipped":
                    self._mark_skipped(job, d)
                    continue
                if dep_status == "pending":
                    continue
                if self._is_busy(job):
                    continue
                slot = (d, local.hour, local.minute)
                if self._fuzzy_last_dispatch_slot.get(job.id) == slot:
                    continue
                self._fuzzy_last_dispatch_slot[job.id] = slot
                self._spawn_job(job, d)
                continue

            if job.mode == "chained":
                self._tick_chained(job, now, since)
                continue

    def _tick_chained(self, job: ScheduleJob, now: datetime, since: datetime) -> None:
        """Settle or start a ``chained`` job once per upstream run.

        An upstream writes its mark under its own local date, so each candidate
        key date is checked: the local dates of today and yesterday of the job
        and of every upstream. The job's own marks are filed under the key date
        it ran for, so a key date that was settled is never run again.
        """
        z = ZoneInfo(job.timezone)
        local = now.astimezone(z)
        d = local.date()
        with self._jobs_lock:
            by_id = {j.id: j for j in self._jobs}
        zones = {job.timezone}
        for dep_id in job.depends_on:
            upstream = by_id.get(dep_id)
            if upstream is not None:
                zones.add(upstream.timezone)
        keys: set[date] = set()
        for tz_name in zones:
            today = now.astimezone(ZoneInfo(tz_name)).date()
            keys.add(today)
            keys.add(today - timedelta(days=1))
        for key in sorted(keys):
            if job.every_week_on and DAY_NAMES[key.weekday()] not in job.every_week_on:
                continue
            if (
                self._is_done(job, key)
                or self._is_failed(job, key)
                or self._is_skipped(job, key)
            ):
                continue
            marks: dict[str, DailyMark | None] = {}
            for dep_id in job.depends_on:
                mark = self.paths.read_mark(dep_id, key)
                # Marks under the job's own current date count as they always did;
                # older key dates must come from a run after the job was known.
                if mark is not None and key != d and mark.settled_at < since:
                    mark = None
                marks[dep_id] = mark
            dep_status = self._status_of(job, marks)
            if dep_status == "pending":
                continue
            if dep_status == "failed":
                self._mark_failed(job, key)
                if job.on_chain_failure == "abort_notify":
                    dates = {dep: key for dep, m in marks.items() if m is not None}
                    self._post(
                        job,
                        self._chain_failure_text(job, DependsResult("failed", dates)),
                    )
                return
            if dep_status == "skipped":
                self._mark_skipped(job, key)
                return
            if self._is_busy(job):
                return
            slot = (d, local.hour, local.minute)
            if self._fuzzy_last_dispatch_slot.get(job.id) == slot:
                return
            self._fuzzy_last_dispatch_slot[job.id] = slot
            self._spawn_job(job, key)
            return
        # every upstream is pending: fall back to every_day_at if defined
        if job.every_day_at:
            th, tm = _parse_hhmm(job.every_day_at)
            if local.hour == th and local.minute == tm:
                if (
                    self._is_done(job, d)
                    or self._is_failed(job, d)
                    or self._is_skipped(job, d)
                ):
                    return
                slot = (d, th, tm)
                if self._scheduled_fired_slot.get(job.id) != slot:
                    if self._is_busy(job):
                        return
                    self._scheduled_fired_slot[job.id] = slot
                    self._spawn_job(job, d)

    def loop(self) -> None:
        self.reload_jobs()
        _log.info(
            "Thread started jobs=%d yaml=%s",
            len(self._jobs),
            self.yaml_path,
        )
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:
                _log.exception("tick exception")
            self._stop.wait(1.0)

    def start_background(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        try:
            self._load_all_jobs()
        except _DependencyTargetError:
            raise
        except ConfigError:
            pass
        try:
            missing = self.missing_declaration_receivers()
        except ConfigError:
            missing = []
        except Exception as exc:
            _log.error(
                "skill discovery failed: %s; start checks of skills are skipped",
                exc,
            )
            missing = []
        if missing:
            raise DeclarationError(missing)
        try:
            jobs = self._load_jobs()
            registry = self._discover_skills()
        except ConfigError:
            pass
        except Exception as exc:
            _log.error(
                "skill discovery failed: %s; start checks of skills are skipped",
                exc,
            )
        else:
            unchecked = self._unchecked_requires(jobs, registry)
            if unchecked:
                raise ConfigError(
                    "; ".join(unchecked),
                    code="SKILL_REQUIRES_UNCHECKED",
                    hint=(
                        "Set SkillConfig(provided_capabilities=...) to the "
                        "capability names your host provides."
                    ),
                )
            never = self._never_firing_chains(jobs)
            if never:
                raise ConfigError(
                    "; ".join(never),
                    hint="Add chain_every_run: true to the downstream chained job.",
                )
        self._stop.clear()
        self._clear_stale_running()

        def _run() -> None:
            self.loop()

        self._thread = threading.Thread(target=_run, name="mltgnt-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None

"""Standard one-turn persona conversation flow (#7434).

``PersonaTurnHandler`` loads a persona, assembles memory and history into a
prompt, runs the LLM via DAG ``run_job``, optionally records episodes,
and returns a ``TurnResult``. Routing comes from ``PersonaTurnConfig(persona=..., persona_by_space=...)``;
hosts inject
static instructions, per-turn extensions, and reply post-processing.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from ghdag.config import load_project_config
from ghdag.dag import DONE_RESUME_FAILED

from mltgnt._turn_display import announce_display, persona_post_options
from mltgnt.agent import turn_session
from mltgnt.bridges.ghdag_bridge import RESUME_UNAVAILABLE, Permission, ResumeRun
from mltgnt.bridges import ghdag_bridge
from mltgnt.conversation.session_store import (
    TurnSessionRecord,
    drop_turn_session,
    load_turn_session,
    save_turn_session,
)
from mltgnt.bridges.permission import assemble_job_permission_if_roots, uses_command_tools
from mltgnt.skill.command_tools import (
    CommandTool,
    run_tool_loop,
    skill_command_tools,
)
from mltgnt.bridges import notes_git
from mltgnt.config import MemoryConfig, get_host_roots, get_notes_commit_config
from mltgnt.exceptions import ConfigError, MltgntError
from mltgnt.interfaces.events import EventReceiver, RunEvent, emit_event
from mltgnt.skill import discover
from mltgnt.skill.turn_context import collect_turn_context
from mltgnt.interfaces import id_map
from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.memory import append_turn_episodes, build_memory_context, format_timestamp
from mltgnt.memory.context import fit_newest
from mltgnt.memory.api import memory_file_path
from mltgnt.persona import load_persona
from mltgnt.persona.loader import Persona, load as load_persona_path
from mltgnt.persona.schema import system_default_engine

_log = logging.getLogger(__name__)

_HISTORY_MAX_CHARS = 6000


@dataclass(frozen=True)
class _TurnPersona:
    persona: Persona
    enqueue_persona_dir: Path | None
    mem_dir: Path | None


def _run_turn_job(
    prompt: str,
    engine: str,
    model: str | None,
    timeout: float,
    idempotency_key: str,
    jobs_dir: Path,
    exec_done_dir: Path,
    *,
    persona_name: str | None = None,
    persona_dir: Path | None = None,
    permission: str | Permission | None = None,
    **_: object,
) -> tuple[bool, str]:
    """Wrap :func:`run_job` for :class:`PersonaTurnHandler` (host-compatible tuple API)."""
    del persona_name, persona_dir
    job_outcome = ghdag_bridge.run_job(
        prompt,
        engine,
        model,
        timeout,
        idempotency_key,
        jobs_dir,
        exec_done_dir,
        permission=permission,
    )
    if job_outcome.outcome == "ok":
        return True, job_outcome.body
    if job_outcome.outcome == "skipped":
        return True, ""
    if job_outcome.detail:
        _log.error(
            "[persona_turn] job failed code=%s detail=%s",
            job_outcome.code,
            job_outcome.detail,
        )
    return False, job_outcome.code or "FAILED"


__all__ = [
    "PersonaTurnConfig",
    "PersonaTurnHandler",
    "RewriteRequest",
]

ExtendPromptFn = Callable[[TurnInput], str]
NowFn = Callable[[], datetime]
BeforeLlmFn = Callable[[TurnInput], TurnResult | None]
OnErrorFn = Callable[[TurnInput, str], TurnResult | None]
ResolveSpaceFn = Callable[[TurnInput], tuple[str, str]]
_REMOVED = object()
_REMOVED_ARG_HINTS: dict[str, str] = {
    "resolve_persona": (
        "Set PersonaTurnConfig(persona=...) and/or "
        "PersonaTurnConfig(persona_by_space={...}) instead."
    ),
    "memory_dir": (
        "Set PersonaTurnConfig(memory=MemoryConfig(...)); pass "
        "TurnInput(record=False) for a turn that must not be recorded."
    ),
    "episode_id": "Pass TurnInput(message_id=...) instead.",
    "enqueue": "Do not pass enqueue; mltgnt runs the turn job itself.",
}
FallbackFn = Callable[[], TurnResult | str]


@dataclass(frozen=True)
class RewriteRequest:
    """Ask the handler to rerun the LLM with an extra prompt suffix."""

    addendum: str
    fallback: TurnResult | str | FallbackFn
    then: "PostprocessFn | None" = None


PostprocessFn = Callable[[TurnInput, str], TurnResult | str | RewriteRequest]
PostprocessOut = TurnResult | str | RewriteRequest


@dataclass(frozen=True)
class PersonaTurnConfig:
    """Paths and memory/LLM options for :class:`PersonaTurnHandler`."""

    persona_dir: Path
    jobs_dir: Path
    exec_done_dir: Path
    memory: MemoryConfig | None = None
    timeout_sec: float = 300
    history_turns: int = 20
    core_max_bytes: int = 4096
    thread_tail_entries: int = 0
    recent_scope: Literal["thread", "peer", "persona"] = "thread"
    recent_hours: int = 48
    recent_entries: int = 12
    recent_per_thread_entries: int = 4
    permission: str | Permission | None = None
    max_rewrites: int = 0
    core_heading: str | None = None
    thread_tail_heading: str | None = None
    recent_heading: str | None = None
    session_mode: Literal["fresh", "resume"] = "fresh"
    session_idle_max_sec: int = 3300
    session_turns_max: int = 8
    persona: str | Path | None = None
    persona_by_space: Mapping[str, str] = field(default_factory=dict, hash=False)


class PersonaTurnHandler:
    """TurnHandler that runs load → memory → LLM (DAG) → record for one turn.

    Minimal wiring::

        handler = PersonaTurnHandler(
            PersonaTurnConfig(
                persona_dir=..., jobs_dir=..., exec_done_dir=..., persona="persona-a"
            ),
            instruction="Reply briefly.",
        )
        result = handler.handle(turn)

    Host hooks (use these instead of overriding ``handle`` or ``_*`` methods):
    ``instruction``, ``extend_prompt``, ``postprocess``,
    ``before_llm``, ``on_error``, ``resolve_space``, ``now``,
    ``event_receivers``, ``turn_context_skills`` (allow list of skill names for
    ``turn_context`` text); and on each
    :class:`RewriteRequest`, ``fallback`` and optional ``then``.

    ``recent_scope`` controls cross-thread episodic context: ``thread`` (default)
    omits other threads; ``peer`` includes the same ``author_id`` only; ``persona``
    includes all recent threads. For multi-user channels use ``peer``; for a
    single user, ``persona`` is often enough.
    """

    def __init__(
        self,
        config: PersonaTurnConfig,
        *,
        instruction: str | None = None,
        extend_prompt: ExtendPromptFn | None = None,
        postprocess: PostprocessFn | None = None,
        before_llm: BeforeLlmFn | None = None,
        on_error: OnErrorFn | None = None,
        resolve_space: ResolveSpaceFn | None = None,
        now: NowFn | None = None,
        event_receivers: Sequence[EventReceiver] = (),
        turn_context_skills: Collection[str] | None = None,
        should_record: object = _REMOVED,
        resolve_persona: object = _REMOVED,
        memory_dir: object = _REMOVED,
        episode_id: object = _REMOVED,
        enqueue: object = _REMOVED,
    ) -> None:
        removed_args = {
            "resolve_persona": resolve_persona,
            "memory_dir": memory_dir,
            "episode_id": episode_id,
            "enqueue": enqueue,
        }
        for _name, _value in removed_args.items():
            if _value is not _REMOVED:
                raise ConfigError(
                    f"PersonaTurnHandler no longer accepts {_name}=",
                    hint=_REMOVED_ARG_HINTS[_name],
                )
        if should_record is not _REMOVED:
            raise ConfigError(
                "PersonaTurnHandler no longer accepts should_record=",
                hint="Drop should_record= and pass TurnInput(record=False) for turns that must not be recorded.",
            )
        if isinstance(turn_context_skills, str):
            raise ConfigError(
                "turn_context_skills must be a collection of skill names, not a str",
                hint="Pass a list or set of skill names, e.g. turn_context_skills={'name'}.",
            )
        self._turn_context_skills = (
            None if turn_context_skills is None else frozenset(turn_context_skills)
        )
        has_value = config.persona is not None or bool(config.persona_by_space)
        if not has_value:
            raise ConfigError(
                "PersonaTurnHandler needs persona (or persona_by_space)",
                hint="Set PersonaTurnConfig(persona=...) or persona_by_space={...}.",
            )
        self._config = config
        self._event_receivers = tuple(event_receivers)
        self._instruction = instruction
        self._extend_prompt = extend_prompt
        self._postprocess = postprocess
        self._before_llm = before_llm
        self._on_error = on_error
        self._resolve_space = resolve_space
        self._now = now or (lambda: datetime.now(UTC))

    def handle(self, turn: TurnInput) -> TurnResult:
        if self._before_llm is not None:
            early = self._before_llm(turn)
            if early is not None:
                return early

        tp = self._resolve_turn_persona(turn)
        announce_display(persona_post_options(tp.persona.fm))
        receivers = self._event_receivers
        turn_run_id: str | None = None
        if receivers:
            turn_run_id = uuid4().hex
        cfg = None
        roots = None
        before: dict[str, tuple[str, int, int]] | None = None

        try:
            if receivers and turn_run_id is not None:
                self._emit_run_event(
                    RunEvent(
                        kind="turn",
                        phase="started",
                        run_id=turn_run_id,
                        conversation_id=turn.conversation_id,
                        persona=tp.persona.name,
                        at=self._now(),
                    )
                )
            cfg = get_notes_commit_config()
            roots = get_host_roots()
            if cfg is not None and roots is not None:
                before = notes_git.snapshot(roots.notes)
            if self._config.session_mode == "resume":
                result = self._handle_resume(turn, tp)
            else:
                result = self._handle_fresh(turn, tp)
        except Exception as exc:
            if receivers and turn_run_id is not None:
                self._emit_run_event(
                    RunEvent(
                        kind="turn",
                        phase="failed",
                        run_id=turn_run_id,
                        conversation_id=turn.conversation_id,
                        persona=tp.persona.name,
                        at=self._now(),
                        code=type(exc).__name__,
                    )
                )
            raise
        else:
            if receivers and turn_run_id is not None:
                self._emit_run_event(
                    RunEvent(
                        kind="turn",
                        phase="finished",
                        run_id=turn_run_id,
                        conversation_id=turn.conversation_id,
                        persona=tp.persona.name,
                        at=self._now(),
                        text=result.text,
                    )
                )
        finally:
            if before is not None and cfg is not None and roots is not None:
                conv = (turn.conversation_id or "-")[:12]

                def subject_for(count: int) -> str:
                    return (
                        f"{cfg.subject_prefix}: turn {tp.persona.name} "
                        f"{conv} ({count} files)"
                    )

                notes_git.commit_written(
                    roots.notes,
                    before,
                    config=cfg,
                    host=roots.host,
                    subject_for=subject_for,
                    allow=self._notes_commit_allow(tp, roots),
                )
        return result

    def _emit_run_event(self, event: RunEvent) -> None:
        emit_event(self._event_receivers, event)

    def _resolve_turn_persona(self, turn: TurnInput) -> _TurnPersona:
        persona_ref: str | Path | None = None
        if self._config.persona_by_space:
            space_id, _thread_key = self._resolve_space_ids(turn)
            if space_id in self._config.persona_by_space:
                persona_ref = self._config.persona_by_space[space_id]
        if persona_ref is None and self._config.persona is not None:
            persona_ref = self._config.persona
        if persona_ref is None:
            space_id, _thread_key = self._resolve_space_ids(turn)
            raise ConfigError(
                f"no persona for space {space_id!r}: set persona or "
                "persona_by_space",
                hint=(
                    f"Add space_id {space_id!r} to "
                    "PersonaTurnConfig(persona_by_space={...}) or set persona=."
                ),
            )
        if isinstance(persona_ref, Path):
            persona = load_persona_path(persona_ref)
            enqueue_persona_dir = persona_ref.parent
        else:
            assert persona_ref is not None
            persona = load_persona(persona_ref, persona_dir=self._config.persona_dir)
            enqueue_persona_dir = self._config.persona_dir
        mem_dir = self._resolve_turn_memory_dir(persona.name)
        return _TurnPersona(
            persona=persona,
            enqueue_persona_dir=enqueue_persona_dir,
            mem_dir=mem_dir,
        )

    def _notes_commit_allow(
        self, tp: _TurnPersona, roots
    ) -> Callable[[str], bool] | None:
        mem_dir = tp.mem_dir
        if mem_dir is None:
            return None
        try:
            mem_resolved = mem_dir.resolve()
            notes_resolved = roots.notes.resolve()
            mem_resolved.relative_to(notes_resolved)
        except ValueError:
            return None

        store_root = mem_resolved.parent.resolve()
        bases = [mem_resolved]
        if store_root != notes_resolved:
            bases.append(store_root)

        def allow(path: str) -> bool:
            full = (roots.notes / path).resolve()
            for base in bases:
                try:
                    full.relative_to(base)
                    return False
                except ValueError:
                    continue
            return True

        return allow

    def _handle_fresh(self, turn: TurnInput, tp: _TurnPersona) -> TurnResult:
        space_id, thread_key = self._resolve_space_ids(turn)
        persona = tp.persona
        enqueue_persona_dir = tp.enqueue_persona_dir
        mem_dir = tp.mem_dir

        memory_context = self._build_memory_context(
            persona.name,
            space_id,
            thread_key,
            turn,
            mem_dir=mem_dir,
        )
        prompt = self._build_prompt(
            persona, turn, memory_context, self._turn_context(persona, turn)
        )
        turn_id = uuid4().hex
        engine = persona.fm.engine or system_default_engine()
        model = persona.fm.model or None

        try:
            ok, content = self._run_llm(
                prompt,
                engine,
                model,
                turn,
                turn_id,
                persona,
                enqueue_persona_dir=enqueue_persona_dir,
                suffix="",
            )
        except MltgntError as exc:
            if self._on_error is not None:
                err_out = self._on_error(turn, exc.code)
                if err_out is not None:
                    return err_out
            return TurnResult(kind="reply", text=f"(error: {exc.code})")
        if not ok:
            if self._on_error is not None:
                err_out = self._on_error(turn, content)
                if err_out is not None:
                    return err_out
            return TurnResult(kind="reply", text=f"(error: {content})")

        result = self._normalize_postprocess(self._call_postprocess(turn, content))
        rewrites_done = 0

        while isinstance(result, RewriteRequest):
            rewrite_request = result
            if rewrites_done >= self._config.max_rewrites:
                result = self._rewrite_fallback(rewrite_request)
                break
            rewrites_done += 1
            rewrite_prompt = prompt + rewrite_request.addendum
            try:
                ok, content = self._run_llm(
                    rewrite_prompt,
                    engine,
                    model,
                    turn,
                    turn_id,
                    persona,
                    enqueue_persona_dir=enqueue_persona_dir,
                    suffix=f":r{rewrites_done}",
                )
            except MltgntError:
                result = self._rewrite_fallback(rewrite_request)
                break
            if not ok:
                result = self._rewrite_fallback(rewrite_request)
                break
            if rewrite_request.then is not None:
                out = rewrite_request.then(turn, content)
            else:
                out = self._call_postprocess(turn, content)
            result = self._normalize_postprocess(out)

        message_id = self._message_id(turn, turn_id)
        self._record_episode(
            persona.name,
            turn,
            result,
            space_id,
            thread_key,
            message_id,
            mem_dir=mem_dir,
        )
        return result

    def _handle_resume(self, turn: TurnInput, tp: _TurnPersona) -> TurnResult:
        space_id, thread_key = self._resolve_space_ids(turn)
        persona = tp.persona
        enqueue_persona_dir = tp.enqueue_persona_dir
        mem_dir = tp.mem_dir
        skill_context = self._turn_context(persona, turn)
        memory_context = self._build_memory_context(
            persona.name,
            space_id,
            thread_key,
            turn,
            mem_dir=mem_dir,
        )
        now = self._now()
        engine = persona.fm.engine or system_default_engine()
        model = persona.fm.model or None
        persona_key = turn.persona_id or persona.name
        fh = turn_session.fixed_hash(persona.body, self._instruction)
        mem_hash = turn_session.text_hash(memory_context)
        record = load_turn_session(
            turn.conversation_id, persona.name, engine, model
        )
        decision = turn_session.decide(
            record,
            now=now,
            fixed_hash=fh,
            history=turn.history,
            persona_key=persona_key,
            idle_max_sec=self._config.session_idle_max_sec,
            turns_max=self._config.session_turns_max,
        )
        log_reason: turn_session.SwitchReason = decision.reason
        resume_from = decision.resume_from

        if resume_from is None:
            prompt = self._build_prompt(
                persona, turn, memory_context, skill_context
            )
        else:
            mem_for_prompt = (
                memory_context
                if record is None or mem_hash != record.memory_hash
                else None
            )
            extend = (
                self._extend_prompt(turn)
                if self._extend_prompt is not None
                else ""
            )
            extra = "\n\n".join(p for p in (skill_context, extend) if p)
            prompt = turn_session.build_resume_prompt(
                now_text=format_timestamp(now),
                memory_context=mem_for_prompt,
                new_history=decision.new_history,
                history_max_chars=_HISTORY_MAX_CHARS,
                turn_text=turn.text,
                attachments=turn.attachments,
                extra=extra,
            )

        turn_id = uuid4().hex
        did_fresh_retry = False
        try:
            ok, content, run = self._run_llm_resume(
                prompt,
                engine,
                model,
                turn,
                turn_id,
                persona,
                enqueue_persona_dir=enqueue_persona_dir,
                suffix="",
                resume_from=resume_from,
            )
        except MltgntError as exc:
            if resume_from is None:
                drop_turn_session(
                    turn.conversation_id, persona.name, engine, model
                )
            return self._resume_error_result(turn, exc.code)

        if (
            resume_from is not None
            and run.resume_error in (RESUME_UNAVAILABLE, DONE_RESUME_FAILED)
        ):
            drop_turn_session(turn.conversation_id, persona.name, engine, model)
            prompt = self._build_prompt(
                persona, turn, memory_context, skill_context
            )
            resume_from = None
            did_fresh_retry = True
            log_reason = "resume_failed"
            try:
                ok, content, run = self._run_llm_resume(
                    prompt,
                    engine,
                    model,
                    turn,
                    turn_id,
                    persona,
                    enqueue_persona_dir=enqueue_persona_dir,
                    suffix=":fresh",
                    resume_from=None,
                )
            except MltgntError as exc:
                drop_turn_session(
                    turn.conversation_id, persona.name, engine, model
                )
                return self._resume_error_result(turn, exc.code)

        successful_prompt = prompt
        successful_resume_from = resume_from

        if not ok:
            if resume_from is None:
                drop_turn_session(
                    turn.conversation_id, persona.name, engine, model
                )
            return self._resume_job_error(turn, content)

        self._resume_save_ledger(
            turn,
            persona,
            engine,
            model,
            record,
            run,
            now,
            fh,
            mem_hash,
            resumed=bool(run.resumed and not did_fresh_retry),
            fresh_session=resume_from is None or did_fresh_retry,
        )

        result = self._normalize_postprocess(self._call_postprocess(turn, content))
        rewrites_done = 0

        while isinstance(result, RewriteRequest):
            rewrite_request = result
            if rewrites_done >= self._config.max_rewrites:
                result = self._rewrite_fallback(rewrite_request)
                break
            rewrites_done += 1
            rewrite_prompt = successful_prompt + rewrite_request.addendum
            try:
                ok, content, run = self._run_llm_resume(
                    rewrite_prompt,
                    engine,
                    model,
                    turn,
                    turn_id,
                    persona,
                    enqueue_persona_dir=enqueue_persona_dir,
                    suffix=f":r{rewrites_done}",
                    resume_from=successful_resume_from,
                )
            except MltgntError:
                result = self._rewrite_fallback(rewrite_request)
                break
            if not ok:
                result = self._rewrite_fallback(rewrite_request)
                break
            if run.task_uuid is not None:
                self._resume_update_task_uuid(
                    turn, persona, engine, model, run.task_uuid, now
                )
            if rewrite_request.then is not None:
                out = rewrite_request.then(turn, content)
            else:
                out = self._call_postprocess(turn, content)
            result = self._normalize_postprocess(out)

        turns_logged = self._resume_logged_turns(
            turn, persona, engine, model, record, run, did_fresh_retry
        )
        _log.info(
            "[persona_turn] session resumed=%s reason=%s task=%s turns=%d",
            run.resumed and not did_fresh_retry,
            log_reason,
            run.task_uuid,
            turns_logged,
        )

        message_id = self._message_id(turn, turn_id)
        self._record_episode(
            persona.name,
            turn,
            result,
            space_id,
            thread_key,
            message_id,
            mem_dir=mem_dir,
        )
        return result

    def _resume_error_result(self, turn: TurnInput, code: str) -> TurnResult:
        if self._on_error is not None:
            err_out = self._on_error(turn, code)
            if err_out is not None:
                return err_out
        return TurnResult(kind="reply", text=f"(error: {code})")

    def _resume_job_error(self, turn: TurnInput, content: str) -> TurnResult:
        if run_err := content:
            if self._on_error is not None:
                err_out = self._on_error(turn, run_err)
                if err_out is not None:
                    return err_out
            return TurnResult(kind="reply", text=f"(error: {run_err})")
        return TurnResult(kind="reply", text="(error: FAILED)")

    def _resume_save_ledger(
        self,
        turn: TurnInput,
        persona,
        engine: str,
        model: str | None,
        record: TurnSessionRecord | None,
        run: ResumeRun,
        now: datetime,
        fixed_hash_value: str,
        memory_hash: str,
        *,
        resumed: bool,
        fresh_session: bool,
    ) -> None:
        if run.task_uuid is None:
            _log.warning(
                "[persona_turn] session ledger skipped: no task uuid persona=%s",
                persona.name,
            )
            return
        if fresh_session or record is None or not resumed:
            save_turn_session(
                turn.conversation_id,
                persona.name,
                engine,
                model,
                TurnSessionRecord(
                    task_uuid=run.task_uuid,
                    started_at=now,
                    last_used_at=now,
                    turns=1,
                    fixed_hash=fixed_hash_value,
                    memory_hash=memory_hash,
                ),
            )
            return
        assert record is not None
        save_turn_session(
            turn.conversation_id,
            persona.name,
            engine,
            model,
            TurnSessionRecord(
                task_uuid=run.task_uuid,
                started_at=record.started_at,
                last_used_at=now,
                turns=record.turns + 1,
                fixed_hash=record.fixed_hash,
                memory_hash=memory_hash,
            ),
        )

    def _resume_update_task_uuid(
        self,
        turn: TurnInput,
        persona,
        engine: str,
        model: str | None,
        task_uuid: str,
        now: datetime,
    ) -> None:
        record = load_turn_session(
            turn.conversation_id, persona.name, engine, model
        )
        if record is None:
            return
        save_turn_session(
            turn.conversation_id,
            persona.name,
            engine,
            model,
            TurnSessionRecord(
                task_uuid=task_uuid,
                started_at=record.started_at,
                last_used_at=record.last_used_at,
                turns=record.turns,
                fixed_hash=record.fixed_hash,
                memory_hash=record.memory_hash,
            ),
        )

    def _resume_logged_turns(
        self,
        turn: TurnInput,
        persona,
        engine: str,
        model: str | None,
        prior: TurnSessionRecord | None,
        run: ResumeRun,
        did_fresh_retry: bool,
    ) -> int:
        if did_fresh_retry or prior is None or not run.resumed:
            return 1
        updated = load_turn_session(
            turn.conversation_id, persona.name, engine, model
        )
        return updated.turns if updated is not None else prior.turns + 1

    def _run_llm_resume(
        self,
        prompt: str,
        engine: str,
        model: str | None,
        turn: TurnInput,
        turn_id: str,
        persona,
        *,
        enqueue_persona_dir: Path | None,
        suffix: str,
        resume_from: str | None,
    ) -> tuple[bool, str, ResumeRun]:
        base_key = f"turn:{turn.conversation_id}:{turn_id}{suffix}"
        tools = self._command_tools(persona, engine)
        if tools is None:
            permission = self._job_permission(persona, engine)
            with ghdag_bridge.resume_context(resume_from) as run:
                ok, content = self._call_enqueue(
                    turn,
                    prompt,
                    engine,
                    model,
                    self._config.timeout_sec,
                    base_key,
                    self._config.jobs_dir,
                    self._config.exec_done_dir,
                    persona_name=persona.name,
                    enqueue_persona_dir=enqueue_persona_dir,
                    permission=permission,
                )
            return ok, content, run

        roots = get_host_roots()
        assert roots is not None

        permission = Permission()
        last_run: ResumeRun | None = None

        def call_llm(working_prompt: str, round_no: int) -> tuple[bool, str]:
            nonlocal last_run
            key = f"{base_key}:t{round_no}"
            with ghdag_bridge.resume_context(resume_from) as run:
                ok, content = self._call_enqueue(
                    turn,
                    working_prompt,
                    engine,
                    model,
                    self._config.timeout_sec,
                    key,
                    self._config.jobs_dir,
                    self._config.exec_done_dir,
                    persona_name=persona.name,
                    enqueue_persona_dir=enqueue_persona_dir,
                    permission=permission,
                )
            last_run = run
            return ok, content

        ok, content = run_tool_loop(
            prompt,
            tools,
            call_llm,
            cwd=roots.host,
        )
        assert last_run is not None
        return ok, content, last_run

    def _resolve_space_ids(self, turn: TurnInput) -> tuple[str, str]:
        if self._resolve_space is not None:
            return self._resolve_space(turn)
        return id_map.resolve(turn.conversation_id)

    def _call_enqueue(
        self,
        turn: TurnInput,
        prompt: str,
        engine: str,
        model: str | None,
        timeout: float,
        idempotency_key: str,
        jobs_dir: Path,
        exec_done_dir: Path,
        *,
        persona_name: str,
        enqueue_persona_dir: Path | None,
        permission: str | Permission | None,
    ) -> tuple[bool, str]:
        receivers = self._event_receivers
        if receivers:
            self._emit_run_event(
                RunEvent(
                    kind="llm_job",
                    phase="started",
                    run_id=idempotency_key,
                    conversation_id=turn.conversation_id,
                    persona=persona_name,
                    at=self._now(),
                    jobs_dir=self._config.jobs_dir,
                )
            )
        try:
            ok, content = _run_turn_job(
                prompt,
                engine,
                model,
                timeout,
                idempotency_key,
                jobs_dir,
                exec_done_dir,
                persona_name=persona_name,
                persona_dir=enqueue_persona_dir,
                permission=permission,
            )
        except MltgntError as exc:
            if receivers:
                self._emit_run_event(
                    RunEvent(
                        kind="llm_job",
                        phase="failed",
                        run_id=idempotency_key,
                        conversation_id=turn.conversation_id,
                        persona=persona_name,
                        at=self._now(),
                        code=exc.code,
                        jobs_dir=self._config.jobs_dir,
                    )
                )
            raise
        if receivers:
            if ok:
                self._emit_run_event(
                    RunEvent(
                        kind="llm_job",
                        phase="finished",
                        run_id=idempotency_key,
                        conversation_id=turn.conversation_id,
                        persona=persona_name,
                        at=self._now(),
                        text=content,
                        jobs_dir=self._config.jobs_dir,
                    )
                )
            else:
                self._emit_run_event(
                    RunEvent(
                        kind="llm_job",
                        phase="failed",
                        run_id=idempotency_key,
                        conversation_id=turn.conversation_id,
                        persona=persona_name,
                        at=self._now(),
                        code=content,
                        jobs_dir=self._config.jobs_dir,
                    )
                )
        return ok, content

    def _message_id(self, turn: TurnInput, turn_id: str) -> str:
        if turn.message_id is not None:
            return turn.message_id
        return turn_id

    def _job_permission(self, persona, engine: str) -> str | Permission | None:
        if self._config.permission is not None:
            return self._config.permission
        roots = get_host_roots()
        if roots is None:
            return None
        skills = discover(paths=[roots.host / "skills"])
        persona_skills = persona.fm.skills or None
        return assemble_job_permission_if_roots(engine, skills, persona_skills)

    def _turn_context(self, persona, turn: TurnInput) -> str:
        persona_skills = persona.fm.skills or None
        if self._turn_context_skills is None:
            allowed: Collection[str] | None = persona_skills
        elif persona_skills is None:
            allowed = self._turn_context_skills
        else:
            allowed = self._turn_context_skills & frozenset(persona_skills)
        if allowed is not None and len(allowed) == 0:
            return ""
        roots = get_host_roots()
        if roots is None:
            return ""
        skills = discover(paths=[roots.host / "skills"])
        return collect_turn_context(
            skills,
            allowed,
            cwd=roots.host,
            env_deny=load_project_config().task_env_deny,
            conversation_id=turn.conversation_id,
            persona=persona.name,
        )

    def _command_tools(
        self, persona, engine: str
    ) -> dict[str, CommandTool] | None:
        if self._config.permission is not None:
            return None
        roots = get_host_roots()
        if roots is None:
            return None
        if not uses_command_tools(engine):
            return None
        skills = discover(paths=[roots.host / "skills"])
        persona_skills = persona.fm.skills or None
        return skill_command_tools(skills, persona_skills)

    def _run_llm(
        self,
        prompt: str,
        engine: str,
        model: str | None,
        turn: TurnInput,
        turn_id: str,
        persona,
        *,
        enqueue_persona_dir: Path | None,
        suffix: str,
    ) -> tuple[bool, str]:
        base_key = f"turn:{turn.conversation_id}:{turn_id}{suffix}"
        tools = self._command_tools(persona, engine)
        if tools is None:
            permission = self._job_permission(persona, engine)
            return self._call_enqueue(
                turn,
                prompt,
                engine,
                model,
                self._config.timeout_sec,
                base_key,
                self._config.jobs_dir,
                self._config.exec_done_dir,
                persona_name=persona.name,
                enqueue_persona_dir=enqueue_persona_dir,
                permission=permission,
            )

        roots = get_host_roots()
        assert roots is not None

        permission = Permission()

        def call_llm(working_prompt: str, round_no: int) -> tuple[bool, str]:
            key = f"{base_key}:t{round_no}"
            return self._call_enqueue(
                turn,
                working_prompt,
                engine,
                model,
                self._config.timeout_sec,
                key,
                self._config.jobs_dir,
                self._config.exec_done_dir,
                persona_name=persona.name,
                enqueue_persona_dir=enqueue_persona_dir,
                permission=permission,
            )

        return run_tool_loop(
            prompt,
            tools,
            call_llm,
            cwd=roots.host,
        )

    @staticmethod
    def _rewrite_fallback(request: RewriteRequest) -> TurnResult:
        fb = request.fallback
        if callable(fb):
            fb = fb()
        if isinstance(fb, str):
            return TurnResult(kind="reply", text=fb)
        return fb

    def _resolve_turn_memory_dir(self, persona_stem: str) -> Path | None:
        memory_cfg = self._config.memory
        if memory_cfg is None:
            return None
        return self._memory_layout_dir(persona_stem)

    def _memory_layout_dir(self, persona_stem: str) -> Path | None:
        memory_cfg = self._config.memory
        if memory_cfg is None:
            return None
        path = memory_file_path(memory_cfg, persona_stem)
        if path.name == "episodes.jsonl":
            return path.parent
        if path.exists():
            # Legacy flat file in use: creating the directory would switch the
            # layout and hide the existing history.
            return None
        persona_mem_dir = path.parent / persona_stem
        persona_mem_dir.mkdir(parents=True, exist_ok=True)
        return persona_mem_dir

    def _build_memory_context(
        self,
        persona_stem: str,
        space_id: str,
        thread_key: str,
        turn: TurnInput,
        *,
        mem_dir: Path | None,
    ) -> str:
        if mem_dir is None:
            return ""

        recent_hours = 0
        recent_entries = 0
        recent_peer: str | None = None
        recent_per_thread = self._config.recent_per_thread_entries

        scope = self._config.recent_scope
        if scope == "persona":
            recent_hours = self._config.recent_hours
            recent_entries = self._config.recent_entries
        elif scope == "peer" and turn.author_id is not None:
            recent_hours = self._config.recent_hours
            recent_entries = self._config.recent_entries
            recent_peer = turn.author_id

        try:
            return build_memory_context(
                mem_dir,
                persona_stem=persona_stem,
                space_id=space_id,
                thread_key=thread_key,
                core_max_bytes=self._config.core_max_bytes,
                thread_tail_entries=self._config.thread_tail_entries,
                recent_hours=recent_hours,
                recent_entries=recent_entries,
                recent_peer=recent_peer,
                recent_per_thread_entries=recent_per_thread,
                now=self._now(),
                core_heading=self._config.core_heading,
                thread_tail_heading=self._config.thread_tail_heading,
                recent_heading=self._config.recent_heading,
            )
        except Exception:
            _log.warning(
                "[persona_turn] memory context failed persona=%s",
                persona_stem,
                exc_info=True,
            )
            return ""

    def _build_prompt(
        self,
        persona,
        turn: TurnInput,
        memory_context: str,
        skill_context: str = "",
    ) -> str:
        parts: list[str] = []
        if memory_context:
            parts.append(memory_context)
        if self._config.history_turns > 0 and turn.history:
            msgs = turn.history[-self._config.history_turns :]
            fitted = fit_newest(
                [m.text for m in msgs],
                total_max_chars=_HISTORY_MAX_CHARS,
            )
            kept = msgs[-len(fitted) :]
            lines = [
                f"{msg.role}: {text}"
                for msg, text in zip(kept, fitted, strict=True)
            ]
            if lines:
                parts.append("\n".join(lines))
        if turn.text:
            parts.append(turn.text)
        block = turn_session.attachment_block(turn.attachments)
        if block:
            parts.append(block)
        if self._instruction:
            parts.append(self._instruction)
        if skill_context:
            parts.append(skill_context)
        if self._extend_prompt is not None:
            extra = self._extend_prompt(turn)
            if extra:
                parts.append(extra)
        combined = "\n\n".join(parts)
        prompt: str = persona.format_prompt(combined)
        return prompt

    def _call_postprocess(self, turn: TurnInput, reply_text: str) -> PostprocessOut:
        if self._postprocess is None:
            return reply_text
        return self._postprocess(turn, reply_text)

    def _normalize_postprocess(self, out: PostprocessOut) -> TurnResult | RewriteRequest:
        if isinstance(out, RewriteRequest):
            return out
        if isinstance(out, str):
            return TurnResult(kind="reply", text=out)
        return out

    def _record_episode(
        self,
        persona_stem: str,
        turn: TurnInput,
        result: TurnResult,
        space_id: str,
        thread_key: str,
        message_id: str,
        *,
        mem_dir: Path | None,
    ) -> None:
        memory_cfg = self._config.memory
        if memory_cfg is None or not result.text:
            return
        if not turn.record:
            return
        try:
            ts = format_timestamp(self._now())
            ok = append_turn_episodes(
                memory_cfg,
                persona_stem,
                user_text=turn.text,
                assistant_text=result.text,
                space_id=space_id,
                thread_key=thread_key,
                message_id=message_id,
                timestamp=ts,
                peer=turn.author_id,
            )
        except Exception:
            _log.exception(
                "[persona_turn] episode append failed persona=%s",
                persona_stem,
            )
            return
        if not ok:
            _log.error(
                "[persona_turn] episode append returned false persona=%s",
                persona_stem,
            )

"""Standard one-turn persona conversation flow (#7434).

``PersonaTurnHandler`` loads a persona, assembles memory and history into a
prompt, runs the LLM via DAG ``run_job``, optionally records episodes,
and returns a ``TurnResult``. Hosts inject routing (``resolve_persona``),
static instructions, per-turn extensions, and reply post-processing.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from mltgnt.bridges.ghdag_bridge import Permission
from mltgnt.bridges import ghdag_bridge
from mltgnt.bridges.permission import assemble_job_permission_if_roots
from mltgnt.config import MemoryConfig, get_host_roots
from mltgnt.exceptions import MltgntError
from mltgnt.skill import discover
from mltgnt.interfaces import id_map
from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.memory import append_turn_episodes, build_memory_context
from mltgnt.memory.context import fit_newest
from mltgnt.memory._format import format_timestamp
from mltgnt.memory.api import memory_file_path
from mltgnt.persona import load_persona
from mltgnt.persona.loader import load as load_persona_path
from mltgnt.persona.schema import system_default_engine

_log = logging.getLogger(__name__)

_HISTORY_MAX_CHARS = 6000


def _default_persona_enqueue(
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

EnqueueFn = Callable[..., tuple[bool, str]]
ResolvePersonaFn = Callable[[TurnInput], str | Path]
ExtendPromptFn = Callable[[TurnInput], str]
NowFn = Callable[[], datetime]
BeforeLlmFn = Callable[[TurnInput], TurnResult | None]
OnErrorFn = Callable[[TurnInput, str], TurnResult | None]
ShouldRecordFn = Callable[[TurnInput, str], bool]
EpisodeIdFn = Callable[[TurnInput], str]
ResolveSpaceFn = Callable[[TurnInput], tuple[str, str]]
MemoryDirFn = Callable[[str], Path | None]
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


class PersonaTurnHandler:
    """TurnHandler that runs load → memory → LLM (DAG) → record for one turn.

    Minimal wiring::

        handler = PersonaTurnHandler(
            PersonaTurnConfig(persona_dir=..., jobs_dir=..., exec_done_dir=...),
            resolve_persona=lambda turn: "persona-a",
            instruction="Reply briefly.",
        )
        result = handler.handle(turn)

    Host hooks (use these instead of overriding ``handle`` or ``_*`` methods):
    ``resolve_persona``, ``instruction``, ``extend_prompt``, ``postprocess``,
    ``before_llm``, ``on_error``, ``should_record``, ``episode_id``,
    ``resolve_space``, ``memory_dir``, ``enqueue``, ``now``; and on each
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
        resolve_persona: ResolvePersonaFn,
        instruction: str | None = None,
        extend_prompt: ExtendPromptFn | None = None,
        postprocess: PostprocessFn | None = None,
        before_llm: BeforeLlmFn | None = None,
        on_error: OnErrorFn | None = None,
        should_record: ShouldRecordFn | None = None,
        episode_id: EpisodeIdFn | None = None,
        resolve_space: ResolveSpaceFn | None = None,
        memory_dir: MemoryDirFn | None = None,
        enqueue: EnqueueFn = _default_persona_enqueue,
        now: NowFn | None = None,
    ) -> None:
        self._config = config
        self._resolve_persona = resolve_persona
        self._instruction = instruction
        self._extend_prompt = extend_prompt
        self._postprocess = postprocess
        self._before_llm = before_llm
        self._on_error = on_error
        self._should_record = should_record
        self._episode_id = episode_id
        self._resolve_space = resolve_space
        self._memory_dir = memory_dir
        self._enqueue = enqueue
        self._now = now or (lambda: datetime.now(UTC))

    def handle(self, turn: TurnInput) -> TurnResult:
        if self._before_llm is not None:
            early = self._before_llm(turn)
            if early is not None:
                return early

        space_id, thread_key = self._resolve_space_ids(turn)
        persona_ref = self._resolve_persona(turn)
        if isinstance(persona_ref, Path):
            persona = load_persona_path(persona_ref)
            enqueue_persona_dir = persona_ref.parent
        else:
            persona = load_persona(persona_ref, persona_dir=self._config.persona_dir)
            enqueue_persona_dir = self._config.persona_dir

        mem_dir = self._resolve_turn_memory_dir(persona.name)

        memory_context = self._build_memory_context(
            persona.name,
            space_id,
            thread_key,
            turn,
            mem_dir=mem_dir,
        )
        prompt = self._build_prompt(persona, turn, memory_context)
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

    def _resolve_space_ids(self, turn: TurnInput) -> tuple[str, str]:
        if self._resolve_space is not None:
            return self._resolve_space(turn)
        return id_map.resolve(turn.conversation_id)

    def _message_id(self, turn: TurnInput, turn_id: str) -> str:
        if self._episode_id is not None:
            return self._episode_id(turn)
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

    def _run_llm(
        self,
        prompt: str,
        engine: str,
        model: str | None,
        turn: TurnInput,
        turn_id: str,
        persona,
        *,
        enqueue_persona_dir: Path,
        suffix: str,
    ) -> tuple[bool, str]:
        key = f"turn:{turn.conversation_id}:{turn_id}{suffix}"
        permission = self._job_permission(persona, engine)
        return self._enqueue(
            prompt,
            engine,
            model,
            self._config.timeout_sec,
            key,
            self._config.jobs_dir,
            self._config.exec_done_dir,
            persona_name=persona.name,
            persona_dir=enqueue_persona_dir,
            permission=permission,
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
        if self._memory_dir is not None:
            layout = self._memory_dir(persona_stem)
            if layout is None:
                return None
            layout.mkdir(parents=True, exist_ok=True)
            return layout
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

    def _build_prompt(self, persona, turn: TurnInput, memory_context: str) -> str:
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
        if self._instruction:
            parts.append(self._instruction)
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
        if self._should_record is not None and not self._should_record(
            turn, result.text
        ):
            return
        record_cfg = memory_cfg
        record_stem = persona_stem
        if self._memory_dir is not None:
            if mem_dir is None:
                # Host's memory_dir returned None: no memory for this turn.
                return
            record_cfg = replace(memory_cfg, chat_memory_dir=mem_dir.parent)
            record_stem = mem_dir.name
        try:
            ts = format_timestamp(self._now())
            ok = append_turn_episodes(
                record_cfg,
                record_stem,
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

"""mltgnt.scheduler.actions.dream — memory_dream schedule action."""
from __future__ import annotations

from pathlib import Path

from mltgnt.config import MemoryConfig
from mltgnt.persona.schema import system_default_engine
from mltgnt.memory import parse_jsonl
from mltgnt.memory.dream import read_dream, write_dream
from mltgnt.memory.dream.api import DreamInvalidError
from mltgnt.memory.dream.selector import DreamSelector
from mltgnt.memory.dream.synthesizer import Synthesizer
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.outcome import Outcome

__all__: list[str] = ["run_dream_action"]

class _EngineCallFailed(Exception):
    def __init__(self, code: str, reason: str) -> None:
        super().__init__(f"{code}: {reason}")
        self.code = code
        self.reason = reason


def _engine_failure(result) -> _EngineCallFailed:
    if result.failure_class is not None:
        code = str(getattr(result.failure_class, "value", result.failure_class))
    elif result.error is not None:
        code = str(getattr(result.error.kind, "value", result.error.kind))
    else:
        code = f"EXIT_{result.returncode}"
    if result.error is not None and getattr(result.error, "message", None):
        reason = str(result.error.message)
    else:
        lines = [x.strip() for x in str(result.stderr or "").splitlines() if x.strip()]
        reason = lines[0][:200] if lines else "no stderr"
    return _EngineCallFailed(code, reason)


def _resolve_dream_llm(memory_config: MemoryConfig) -> tuple[str, str]:
    """Return (engine, model) for the dream synthesis call."""
    engine = memory_config.dream_engine.strip() or system_default_engine()
    model = memory_config.dream_model.strip()
    return engine, model


def _invalid(persona_stem: str, exc: DreamInvalidError) -> Outcome:
    return Outcome.failed(
        "DREAM_INVALID", f"dream: {persona_stem}: {exc} (hint: {exc.hint})"
    )


def run_dream_action(
    job: ScheduleJob,
    *,
    persona_dir: Path,
    memory_config: MemoryConfig,
    timezone: str,
) -> Outcome:
    persona_stem = job.persona or str(job.action_args.get("persona", "")).strip()
    if not persona_stem:
        return Outcome.failed("USAGE_ERROR", f"job {job.id}: persona is not set")

    dir_name = memory_config.dream_dir_name
    try:
        targets = DreamSelector.pick_targets([persona_dir], memory_dir_name=dir_name)
    except DreamInvalidError as exc:
        return _invalid(persona_stem, exc)
    if persona_dir not in targets:
        return Outcome.ok(
            f"dream: {persona_stem} is excluded from synthesis (no JSONL update)"
        )

    memory_dir = persona_dir / dir_name
    entries = []
    for jsonl_path in sorted(memory_dir.glob("*.jsonl")):
        entries.extend(parse_jsonl(jsonl_path))
    if not entries:
        return Outcome.ok(f"dream: {persona_stem} has no JSONL entries")

    try:
        existing = read_dream(persona_dir, memory_dir_name=dir_name)
    except DreamInvalidError as exc:
        return _invalid(persona_stem, exc)
    engine, model = _resolve_dream_llm(memory_config)

    def llm_call(prompt: str) -> str:
        from mltgnt.bridges.llm_adapter import call_llm

        # ghdag applies the engine default model only for None; "" is rejected
        # by its allowlist check, so an empty model is forwarded as None.
        result = call_llm(
            prompt,
            engine=engine,
            model=model or None,  # type: ignore[arg-type]
        )
        if not result.ok:
            raise _engine_failure(result)
        return str(result.body)

    try:
        summary = Synthesizer.synthesize(
            entries,
            existing,
            persona=persona_stem,
            llm_call=llm_call,
            timezone=timezone,
        )
    except _EngineCallFailed as e:
        return Outcome.failed(
            "DREAM_FAILED",
            f"dream engine call failed for {persona_stem}: {e.code}: {e.reason}",
        )
    except Exception as e:
        return Outcome.failed(
            "DREAM_FAILED",
            f"dream synthesis failed for {persona_stem}: {e}",
        )

    write_dream(
        persona_dir,
        summary,
        memory_dir_name=dir_name,
        commit_debounce_sec=memory_config.commit_debounce_sec,
    )
    return Outcome.ok(
        f"dream: synthesized {persona_stem} ({len(summary.sections)} sections)"
    )

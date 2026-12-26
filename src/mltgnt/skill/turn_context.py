"""SKILL.md turn_context frontmatter: parse, and collect the text for a conversation turn."""
from __future__ import annotations

import fnmatch
import logging
import subprocess
from collections.abc import Collection, Mapping
from pathlib import Path

from mltgnt.env import env_snapshot
from mltgnt.skill.declarations import parse_run_frontmatter, resolve_run_argv
from mltgnt.skill.models import SkillMeta, TurnContext
from mltgnt.skill.requires import unmet_requires

__all__ = [
    "TURN_CONTEXT_ENV_CONVERSATION_ID",
    "TURN_CONTEXT_ENV_PERSONA",
    "TURN_CONTEXT_TIMEOUT_SEC",
    "collect_turn_context",
    "parse_turn_context_frontmatter",
]

logger = logging.getLogger(__name__)

TURN_CONTEXT_TIMEOUT_SEC = 10.0
TURN_CONTEXT_ENV_CONVERSATION_ID = "MLTGNT_CONVERSATION_ID"
TURN_CONTEXT_ENV_PERSONA = "MLTGNT_PERSONA"

_BODY_MODES = ("never", "with_output", "always")


def parse_turn_context_frontmatter(raw: object) -> TurnContext | None:
    """Parse frontmatter ``turn_context``; ``None`` for an absent key."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"turn_context must be a mapping: {raw!r}")
    unknown = sorted(str(k) for k in raw if k not in ("run", "body"))
    if unknown:
        raise ValueError(f"turn_context has unknown keys: {unknown}")
    body = raw.get("body", "never")
    if body not in _BODY_MODES:
        raise ValueError(
            f"turn_context.body must be one of {list(_BODY_MODES)}: {body!r}"
        )
    run = parse_run_frontmatter(raw.get("run")) if "run" in raw else ()
    if not run and body != "always":
        raise ValueError("turn_context.run is required unless body is always")
    return TurnContext(run=run, body=body)


def _task_env(
    meta: SkillMeta,
    deny: Collection[str],
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    env = env_snapshot()
    keep = set(meta.env_passthrough)
    result = {
        k: v
        for k, v in env.items()
        if k in keep or not any(fnmatch.fnmatchcase(k, p) for p in deny)
    }
    if extra_env:
        result.update(extra_env)
    return result


def _skip(meta: SkillMeta, reason: str) -> None:
    logger.warning("turn_context skipped: skill=%s reason=%s", meta.name, reason)


def _skill_block(
    meta: SkillMeta,
    tc: TurnContext,
    cwd: Path,
    env_deny: Collection[str],
    extra_env: Mapping[str, str] | None = None,
) -> str:
    runnable = True
    try:
        unmet = unmet_requires(meta)
    except Exception as exc:  # noqa: BLE001
        _skip(meta, f"requires check failed: {exc}")
        runnable = False
    else:
        if unmet:
            _skip(meta, f"unmet requires: {', '.join(unmet)}")
            runnable = False

    output = ""
    if runnable and tc.run:
        reason = ""
        try:
            argv = resolve_run_argv(tc.run, meta.path.parent)
            proc = subprocess.run(
                argv,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=TURN_CONTEXT_TIMEOUT_SEC,
                env=_task_env(meta, env_deny, extra_env),
            )
        except subprocess.TimeoutExpired:
            reason = "timeout"
        except (OSError, ValueError) as exc:
            reason = f"start failed: {exc}"
        else:
            if proc.returncode != 0:
                reason = f"exit code {proc.returncode}"
            else:
                output = (proc.stdout or "").strip()
        if reason:
            _skip(meta, reason)
            runnable = False

    if not runnable and tc.body != "always":
        return ""
    body = ""
    if tc.body == "always" or (tc.body == "with_output" and output):
        try:
            from mltgnt.skill.loader import load  # loader imports this module

            body = load(meta).body.strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "turn_context body not loaded: skill=%s reason=%s", meta.name, exc
            )
    return "\n\n".join(p for p in (body, output) if p)


def collect_turn_context(
    skills: Mapping[str, SkillMeta],
    persona_skills: Collection[str] | None,
    *,
    cwd: Path,
    env_deny: Collection[str] = (),
    conversation_id: str | None = None,
    persona: str | None = None,
) -> str:
    """Return the ``turn_context`` text of *skills* in name order, blocks joined by a blank line.

    *env_deny* holds glob patterns of environment variables withheld from scripts.
    *conversation_id* and *persona*, when given, are set in the script environment as
    ``MLTGNT_CONVERSATION_ID`` and ``MLTGNT_PERSONA`` after the deny filter.
    """
    extra_env: dict[str, str] = {}
    if conversation_id is not None:
        extra_env[TURN_CONTEXT_ENV_CONVERSATION_ID] = conversation_id
    if persona is not None:
        extra_env[TURN_CONTEXT_ENV_PERSONA] = persona
    blocks: list[str] = []
    for name in sorted(skills):
        if persona_skills is not None and name not in persona_skills:
            continue
        meta = skills[name]
        if meta.turn_context is None:
            continue
        block = _skill_block(meta, meta.turn_context, cwd, env_deny, extra_env)
        if block:
            blocks.append(block)
    return "\n\n".join(blocks)

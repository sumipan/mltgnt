"""Automatic compaction of conversation logs (#3317).

Keyed by conversation ID. LLM calls are injected callbacks (``llm_call=``, a factory) or a ``route=`` that mltgnt calls itself. No external engine SDK dependency.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

from ghdag.io import append_jsonl, file_lock

from mltgnt._atomic_write import atomic_write_text
from mltgnt.config import RECORDS_FILE_NAME
from mltgnt.exceptions import ConfigError, DependencyError, NotConfiguredError
from mltgnt.interfaces import id_map
from mltgnt.conversation import session_store
from mltgnt.conversation.session_store import (
    KIND_COMPACTED,
    KIND_TURN,
    read_entries,
    load_turns,
    session_path,
)

if TYPE_CHECKING:
    from mltgnt.config import ConversationConfig

__all__ = [
    "CompactionResult",
    "compact",
    "configure_llm_factory",
    "needs_compaction",
]

_JST = timezone(timedelta(hours=9))
_log = logging.getLogger(__name__)

_COMPACT_TIMEOUT_SEC = 600

_LlmFactory = Callable[[], Callable[[str], str]]
_llm_factory: _LlmFactory | None = None
_active_config: ConversationConfig | None = None


@dataclass(frozen=True)
class CompactionResult:
    before_turns: int
    after_turns: int
    before_chars: int
    after_chars: int
    summary_chars: int
    personas: list[str] = field(default_factory=list)


def configure(config: ConversationConfig) -> None:
    global _active_config
    _active_config = config


def configure_llm_factory(factory: _LlmFactory | None) -> None:
    """Inject an LLM call factory for summarization."""
    global _llm_factory
    _llm_factory = factory


def estimate_tokens(turns: list[dict]) -> float:
    total_chars = sum(
        len(t.get("content", "") or t.get("summary", ""))
        for t in turns
    )
    return total_chars / 3


def needs_compaction(
    conversation_id: str,
    *,
    threshold_tokens: int = 16000,
) -> bool:
    turns = load_turns(conversation_id)
    if not turns:
        return False
    return estimate_tokens(turns) > threshold_tokens


def _make_llm_call() -> Callable[[str], str]:
    factory = _llm_factory
    if factory is None:
        raise NotConfiguredError(
            "session_compact LLM factory is not configured",
            hint="pass route=[(engine, model)] to compact(), pass llm_call=, or call mltgnt.conversation.session_compact.configure_llm_factory(...)",
        )
    return factory()


def _route_llm_call(route: Sequence[tuple[str, str | None]]) -> Callable[[str], str]:
    def call(prompt: str) -> str:
        from mltgnt.bridges.llm_adapter import call_llm

        result = call_llm(prompt, route=route, timeout=_COMPACT_TIMEOUT_SEC)
        if not result.ok:
            detail = (result.stderr or "").strip()[:200]
            raise DependencyError(
                f"session_compact LLM call failed for route {list(route)}: {detail}",
                hint="Check that the engines in route= are installed and reachable, or pass a different route=.",
            )
        return result.body

    return call


def format_turns_for_prompt(
    turns_to_compact: list[dict],
    existing_compacted: list[dict],
) -> str:
    lines: list[str] = []
    for t in existing_compacted:
        content = t.get("content", "")
        lines.append(f"[compacted] {content}")
    for t in turns_to_compact:
        role = t.get("role", "")
        persona = t.get("persona")
        content = t.get("content", "")
        if role == "user":
            lines.append(f"[user] {content}")
        elif role == "assistant":
            tag = f"[assistant:{persona}]" if persona else "[assistant]"
            lines.append(f"{tag} {content}")
        elif role == "bot":
            tag = f"[bot:{persona}]" if persona else "[bot]"
            lines.append(f"{tag} {content}")
        else:
            lines.append(f"[{role}] {content}")
    return "\n".join(lines)


def build_prompt(turns_to_compact: list[dict], existing_compacted: list[dict]) -> str:
    formatted = format_turns_for_prompt(turns_to_compact, existing_compacted)
    return (
        "Please briefly summarize the following session conversation log.\n\n"
        "- Include each speaker persona name (e.g. persona-a, persona-b) in the summary\n"
        "- Do not omit key topics, decisions, or requests\n"
        "- Output only one paragraph of plain text (no headings, bullets, or metadata)\n\n"
        f"{formatted}"
    )


def audit_path() -> Path:
    if _active_config is not None and _active_config.audit_path is not None:
        return _active_config.audit_path
    if _active_config is not None:
        return _active_config.sessions_dir.parent / RECORDS_FILE_NAME
    raise NotConfiguredError(
        "session_compact is not configured; call mltgnt.conversation.configure() first",
        hint="call mltgnt.conversation.configure(ConversationConfig(...))",
    )


def _append_audit(record: dict) -> None:
    audit = audit_path()
    audit.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(audit, record)


def _no_op_compaction(turn_entries: list[dict]) -> CompactionResult:
    before_turns = len(turn_entries)
    before_chars = sum(len(t.get("content", "")) for t in turn_entries)
    return CompactionResult(
        before_turns=before_turns,
        after_turns=before_turns,
        before_chars=before_chars,
        after_chars=before_chars,
        summary_chars=0,
        personas=[],
    )


def _middle_entries_preserved(
    entries: list[dict],
    *,
    to_compact: list[dict],
) -> tuple[list[dict], int]:
    compact_ids = {id(t) for t in to_compact}
    middle: list[dict] = []
    kept_other = 0
    for entry in entries:
        kind = entry.get("kind")
        if kind == KIND_COMPACTED:
            continue
        if kind == KIND_TURN and id(entry) in compact_ids:
            continue
        middle.append(entry)
        if kind not in (KIND_TURN, KIND_COMPACTED):
            kept_other += 1
    return middle, kept_other


def compact(
    conversation_id: str,
    *,
    dry_run: bool = False,
    llm_call: Callable[[str], str] | None = None,
    route: Sequence[tuple[str, str | None]] | None = None,
) -> CompactionResult:
    if route is not None and llm_call is not None:
        raise ConfigError(
            "compact() takes route= or llm_call=, not both",
            hint="Pass route=[(engine, model)] and drop llm_call=.",
        )
    if route is not None and len(route) == 0:
        raise ConfigError(
            "compact() route= is empty",
            hint='Pass at least one (engine, model or None) pair, e.g. route=[("claude", None)].',
        )
    if llm_call is not None:
        call = llm_call
    elif route is not None:
        call = _route_llm_call(route)
    else:
        call = _make_llm_call()
    path = session_path(conversation_id)

    entries_snapshot, unreadable = read_entries(path)
    if unreadable:
        _log.warning(
            "session_compact: skipping compaction for %s in %s: unreadable lines %s; "
            "repair or remove the line(s)",
            conversation_id,
            path,
            unreadable,
        )
        turn_entries = [t for t in entries_snapshot if t.get("kind") == KIND_TURN]
        return _no_op_compaction(turn_entries)

    snapshot_len = len(entries_snapshot)

    turn_entries = [t for t in entries_snapshot if t.get("kind") == KIND_TURN]
    existing_compacted = [
        t for t in entries_snapshot if t.get("kind") == KIND_COMPACTED
    ]

    before_turns = len(turn_entries)
    before_chars = sum(len(t.get("content", "")) for t in turn_entries)

    keep_count = max(len(turn_entries) // 3, 5)

    if len(turn_entries) <= 5:
        return _no_op_compaction(turn_entries)

    to_compact = turn_entries[:-keep_count]

    personas: list[str] = []
    for t in to_compact:
        p = t.get("persona")
        if p and t.get("role") == "assistant" and p not in personas:
            personas.append(p)
    for c in existing_compacted:
        for p in c.get("personas", []):
            if p not in personas:
                personas.append(p)

    prev_covered = sum(c.get("covered_turns", 0) for c in existing_compacted)
    covered_turns = prev_covered + len(to_compact)

    middle, kept_other_lines = _middle_entries_preserved(
        entries_snapshot,
        to_compact=to_compact,
    )

    prompt = build_prompt(to_compact, existing_compacted)
    summary = call(prompt).strip()

    if not summary:
        if dry_run:
            return _no_op_compaction(turn_entries)
        _log.warning(
            "session_compact: skipping compaction for %s in %s: "
            "LLM returned an empty summary",
            conversation_id,
            path,
        )
        _append_audit({
            "source": "session_compact",
            "event_type": "session_compaction_skipped",
            "conversation_id": conversation_id,
            "reason": "empty_summary",
            "original_turns": before_turns,
            "ts": datetime.now(_JST).isoformat(),
        })
        return _no_op_compaction(turn_entries)

    now_ts = datetime.now(_JST).isoformat()
    compacted_entry = {
        "kind": KIND_COMPACTED,
        "ts": now_ts,
        "content": summary,
        "summary": summary,
        "covered_turns": covered_turns,
        "personas": personas,
    }
    summary_chars = len(summary)

    wrote_file = False
    log_changed = False
    if not dry_run:
        with file_lock(session_store._log_lock_path(conversation_id)):
            turns_current, unreadable_now = read_entries(path)
            if unreadable_now:
                _log.warning(
                    "session_compact: skipping compaction for %s in %s: "
                    "unreadable lines %s; repair or remove the line(s)",
                    conversation_id,
                    path,
                    unreadable_now,
                )
                return _no_op_compaction(turn_entries)

            if turns_current[:snapshot_len] != entries_snapshot:
                log_changed = True
            else:
                new_turns = turns_current[snapshot_len:]
                final_entries = [compacted_entry] + middle + new_turns

                atomic_write_text(
                    path,
                    "\n".join(json.dumps(e, ensure_ascii=False) for e in final_entries)
                    + "\n",
                    encoding="utf-8",
                )
                wrote_file = True
        if log_changed:
            _log.info(
                "session_compact: skipping compaction for %s in %s: "
                "the log was rewritten by another compaction during the LLM call; "
                "the next compaction will pick the turns up",
                conversation_id,
                path,
            )
            _append_audit({
                "source": "session_compact",
                "event_type": "session_compaction_skipped",
                "conversation_id": conversation_id,
                "reason": "log_changed",
                "original_turns": before_turns,
                "ts": datetime.now(_JST).isoformat(),
            })
            return _no_op_compaction(turn_entries)
    else:
        final_entries = [compacted_entry] + middle

    after_turns = len(final_entries)
    after_chars = sum(
        len(e.get("content", "") or e.get("summary", ""))
        for e in final_entries
    )

    result = CompactionResult(
        before_turns=before_turns,
        after_turns=after_turns,
        before_chars=before_chars,
        after_chars=after_chars,
        summary_chars=summary_chars,
        personas=personas,
    )

    if wrote_file:
        record = {
            "source": "session_compact",
            "event_type": "session_compaction",
            "conversation_id": conversation_id,
            "original_turns": before_turns,
            "remaining_turns": after_turns,
            "before_chars": before_chars,
            "after_chars": after_chars,
            "summary_chars": summary_chars,
            "personas": personas,
            "kept_other_lines": kept_other_lines,
            "ts": now_ts,
        }
        _append_audit(record)

    return result

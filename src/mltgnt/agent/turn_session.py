"""Session resume decisions for persona turns (#10309)."""
from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mltgnt.conversation.session_store import TurnSessionRecord
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from mltgnt.config.language import LanguagePack, get_language_pack
from mltgnt.interfaces.turn import Attachment, HistoryMessage
from mltgnt.memory.context import fit_newest

SwitchReason = Literal[
    "none",
    "new",
    "idle",
    "turns",
    "fixed_changed",
    "history_gap",
    "resume_failed",
]


@dataclass(frozen=True)
class SessionDecision:
    resume_from: str | None
    reason: SwitchReason
    new_history: tuple[HistoryMessage, ...] = ()


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def fixed_hash(persona_body: str, instruction: str | None) -> str:
    material = persona_body
    if instruction:
        material = f"{material}\0{instruction}"
    return hashlib.sha256(material.encode()).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _history_after_own_last(
    history: Sequence[HistoryMessage],
    persona_key: str,
) -> tuple[HistoryMessage, ...]:
    last_idx = -1
    for idx, msg in enumerate(history):
        if msg.role == "assistant" and msg.persona_id == persona_key:
            last_idx = idx
    if last_idx < 0:
        return ()
    return tuple(history[last_idx + 1 :])


def decide(
    record: "TurnSessionRecord | None",
    *,
    now: datetime,
    fixed_hash: str,
    history: Sequence[HistoryMessage],
    persona_key: str,
    idle_max_sec: int,
    turns_max: int,
) -> SessionDecision:
    if record is None:
        return SessionDecision(None, "new")
    now_utc = _as_utc(now)
    last_utc = _as_utc(record.last_used_at)
    if (now_utc - last_utc).total_seconds() > idle_max_sec:
        return SessionDecision(None, "idle")
    if record.turns >= turns_max:
        return SessionDecision(None, "turns")
    if record.fixed_hash != fixed_hash:
        return SessionDecision(None, "fixed_changed")
    if history:
        has_own = any(
            m.role == "assistant" and m.persona_id == persona_key for m in history
        )
        if not has_own:
            return SessionDecision(None, "history_gap")

    new_history = _history_after_own_last(history, persona_key)
    return SessionDecision(record.task_uuid, "none", new_history)


def attachment_block(
    attachments: Sequence[Attachment],
    pack: LanguagePack | None = None,
) -> str:
    """Prompt block naming the attachments of a turn; "" when there are none."""
    if not attachments:
        return ""
    lp = pack if pack is not None else get_language_pack()
    lines = [lp.attachments_heading]
    for att in attachments:
        name = " ".join(att.name.splitlines())
        if att.uri:
            lines.append(lp.attachment_line.format(name=name, uri=att.uri))
        else:
            lines.append(lp.attachment_unreadable_line.format(name=name))
    return "\n".join(lines)


def build_resume_prompt(
    *,
    now_text: str,
    memory_context: str | None,
    new_history: Sequence[HistoryMessage],
    history_max_chars: int,
    turn_text: str,
    attachments: Sequence[Attachment],
    extra: str,
) -> str:
    parts: list[str] = [f"Current time: {now_text}"]
    if memory_context:
        parts.append(memory_context)
    if new_history:
        texts = [m.text for m in new_history]
        fitted = fit_newest(texts, total_max_chars=history_max_chars)
        kept = new_history[-len(fitted) :]
        lines = [
            f"{msg.role}: {text}"
            for msg, text in zip(kept, fitted, strict=True)
        ]
        if lines:
            parts.append("\n".join(lines))
    if turn_text:
        parts.append(turn_text)
    block = attachment_block(attachments)
    if block:
        parts.append(block)
    if extra:
        parts.append(extra)
    return "\n\n".join(parts)

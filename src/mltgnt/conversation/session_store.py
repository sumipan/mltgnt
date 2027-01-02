"""Conversation-layer session ledger and turn log (#3317).

Keyed by opaque conversation ID. No engine SDK dependency.
Storage is injected via ConversationConfig.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path
from typing import TYPE_CHECKING

from ghdag.io import append_jsonl, file_lock

from mltgnt._atomic_write import atomic_write_text
from mltgnt._jsonl_lines import numbered_jsonl_lines
from mltgnt.exceptions import NotConfiguredError
from mltgnt.interfaces import id_map

if TYPE_CHECKING:
    from mltgnt.config import ConversationConfig

__all__ = [
    "KIND_COMPACTED",
    "KIND_TURN",
    "SessionRecord",
    "TurnSessionRecord",
    "append_turn",
    "drop_turn_session",
    "latest_session",
    "load_turn_session",
    "load_turns",
    "read_entries",
    "save_turn_session",
    "session_path",
    "sessions_dir",
]

_JST = timezone(timedelta(hours=9))
_log = logging.getLogger(__name__)

KIND_TURN = "turn"
KIND_COMPACTED = "compacted"

_active_config: ConversationConfig | None = None


@dataclass(frozen=True)
class SessionRecord:
    """Session metadata held by the conversation layer (media/engine-agnostic)."""

    engine: str
    session_id: str
    created_at: datetime
    parent_session_id: str | None = None
    is_compacted: bool = False
    summary_tokens: int | None = None


@dataclass(frozen=True)
class TurnSessionRecord:
    task_uuid: str
    started_at: datetime
    last_used_at: datetime
    turns: int
    fixed_hash: str
    memory_hash: str


def configure(config: ConversationConfig) -> None:
    """Inject storage paths from ConversationConfig."""
    global _active_config
    _active_config = config


def sessions_dir() -> Path:
    if _active_config is not None:
        return _active_config.sessions_dir
    raise NotConfiguredError(
        "session_store is not configured; call mltgnt.conversation.configure() first",
        hint="call mltgnt.conversation.configure(ConversationConfig(...))",
    )


def _ledger_dir() -> Path:
    if _active_config is not None:
        return _active_config.ledger_dir
    raise NotConfiguredError(
        "session_store is not configured; call mltgnt.conversation.configure() first",
        hint="call mltgnt.conversation.configure(ConversationConfig(...))",
    )


def session_path(conversation_id: str) -> Path:
    return sessions_dir() / f"{id_map.storage_key(conversation_id)}.jsonl"


def _log_lock_path(conversation_id: str) -> Path:
    return sessions_dir() / f".{id_map.storage_key(conversation_id)}.lock"


def _ledger_path(key: str) -> Path:
    return _ledger_dir() / f"{key}.json"


def latest_session(conversation_id: str) -> SessionRecord | None:
    key = id_map.storage_key(conversation_id)
    path = _ledger_path(key)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    engine = data.get("engine")
    session_id = data.get("session_id")
    if not isinstance(engine, str) or not engine:
        return None
    if not isinstance(session_id, str) or not session_id:
        return None
    created_at = _resolve_created_at(data, path)
    if created_at is None:
        return None
    parent_session_id = data.get("parent_session_id")
    if parent_session_id is not None and not isinstance(parent_session_id, str):
        parent_session_id = None
    is_compacted = data.get("is_compacted", False)
    if not isinstance(is_compacted, bool):
        is_compacted = False
    summary_tokens = data.get("summary_tokens")
    if summary_tokens is not None and not isinstance(summary_tokens, int):
        summary_tokens = None
    return SessionRecord(
        engine=engine,
        session_id=session_id,
        created_at=created_at,
        parent_session_id=parent_session_id,
        is_compacted=is_compacted,
        summary_tokens=summary_tokens,
    )


def append_turn(
    conversation_id: str,
    role: str,
    content: str,
    persona_id: str | None = None,
) -> None:
    """Append a turn. The ``persona`` key is omitted when ``persona_id`` is None."""
    path = session_path(conversation_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry: dict = {
        "kind": KIND_TURN,
        "role": role,
        "persona": persona_id,
        "content": content,
        "ts": datetime.now(_JST).isoformat(),
    }
    if entry["persona"] is None:
        del entry["persona"]
    with file_lock(_log_lock_path(conversation_id)):
        append_jsonl(path, entry)


def read_entries(path: Path) -> tuple[list[dict], list[int]]:
    if not path.is_file():
        return [], []
    entries: list[dict] = []
    unreadable: list[int] = []
    for line_no, line in numbered_jsonl_lines(path.read_text(encoding="utf-8")):
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            unreadable.append(line_no)
            continue
        if not isinstance(parsed, dict):
            unreadable.append(line_no)
            continue
        entries.append(parsed)
    return entries, unreadable


def load_turns(conversation_id: str) -> list[dict]:
    path = session_path(conversation_id)
    entries, unreadable = read_entries(path)
    if unreadable:
        _log.warning(
            "session_store: skipped %d unreadable line(s) in %s at lines %s; "
            "repair or remove the line(s)",
            len(unreadable),
            path,
            unreadable,
        )
    return entries


def _turn_session_suffix(persona: str, engine: str, model: str | None) -> str:
    material = f"{persona}\0{engine}\0{model or ''}"
    return hashlib.sha256(material.encode()).hexdigest()[:16]


def _turn_session_path(
    conversation_id: str,
    persona: str,
    engine: str,
    model: str | None,
) -> Path:
    storage_key = id_map.storage_key(conversation_id)
    suffix = _turn_session_suffix(persona, engine, model)
    return _ledger_dir() / f"{storage_key}.turn-{suffix}.json"


def _parse_turn_dt(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def load_turn_session(
    conversation_id: str,
    persona: str,
    engine: str,
    model: str | None,
) -> TurnSessionRecord | None:
    path = _turn_session_path(conversation_id, persona, engine, model)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    task_uuid = data.get("task_uuid")
    turns = data.get("turns")
    fixed_hash = data.get("fixed_hash")
    memory_hash = data.get("memory_hash")
    if not isinstance(task_uuid, str) or not task_uuid:
        return None
    if not isinstance(turns, int):
        return None
    if not isinstance(fixed_hash, str):
        return None
    if not isinstance(memory_hash, str):
        return None
    started_at = _parse_turn_dt(data.get("started_at"))
    last_used_at = _parse_turn_dt(data.get("last_used_at"))
    if started_at is None or last_used_at is None:
        return None
    return TurnSessionRecord(
        task_uuid=task_uuid,
        started_at=started_at,
        last_used_at=last_used_at,
        turns=turns,
        fixed_hash=fixed_hash,
        memory_hash=memory_hash,
    )


def save_turn_session(
    conversation_id: str,
    persona: str,
    engine: str,
    model: str | None,
    record: TurnSessionRecord,
) -> None:
    path = _turn_session_path(conversation_id, persona, engine, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task_uuid": record.task_uuid,
        "started_at": record.started_at.isoformat(),
        "last_used_at": record.last_used_at.isoformat(),
        "turns": record.turns,
        "fixed_hash": record.fixed_hash,
        "memory_hash": record.memory_hash,
    }
    atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )


def drop_turn_session(
    conversation_id: str,
    persona: str,
    engine: str,
    model: str | None,
) -> None:
    path = _turn_session_path(conversation_id, persona, engine, model)
    try:
        path.unlink(missing_ok=True)
    except OSError:
        _log.warning("session_store: failed to drop turn session %s", path)


def _resolve_created_at(data: dict, path: Path) -> datetime | None:
    raw = data.get("created_at")
    if isinstance(raw, str) and raw:
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            pass
        else:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return parsed
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    except OSError:
        return None

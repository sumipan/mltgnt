"""Conversation-layer wait queue (#3317).

Keyed by conversation ID; drain only returns TurnInput. No Slack API / dispatch.
Storage is injected via ConversationConfig.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from collections import namedtuple
from datetime import UTC, datetime, timedelta
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from ghdag.io import atomic_write_text

from mltgnt.exceptions import NotConfiguredError
from mltgnt.interfaces import id_map
from mltgnt.interfaces.id_map import conversation_id_from_storage_key
from mltgnt.interfaces.turn import Attachment
from mltgnt.config.language import get_language_pack, is_cancel_request

if TYPE_CHECKING:
    from mltgnt.config import ConversationConfig

_log = logging.getLogger(__name__)

_INBOX_NAME_RE = r"\d{6}-[0-9a-f]{16}\.json"

__all__ = [
    "AdmitResult",
    "admit",
    "read_state",
    "running_conversations",
]

AdmitResult = namedtuple("AdmitResult", ["proceed", "queued", "status"])

_locks_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}
_undeletable: dict[str, set[str]] = {}
_active_config: ConversationConfig | None = None
_config_provider: Callable[[], dict[str, int]] | None = None


def configure(config: ConversationConfig) -> None:
    """Inject queue storage path and thresholds."""
    global _active_config
    _active_config = config


def _thread_queue_dir() -> Path:
    if _active_config is not None:
        return _active_config.queue_dir
    raise NotConfiguredError(
        "thread_queue is not configured; call mltgnt.conversation.configure() first",
        hint="call mltgnt.conversation.configure(ConversationConfig(...)) before using thread_queue",
    )


def _active_thread_queue_dir() -> Path:
    return _thread_queue_dir()


def thread_queue_config() -> dict[str, int]:
    """Queue thresholds: stale_after_sec / max_queued / cleanup_ttl_days."""
    provider = _config_provider
    if provider is not None:
        return provider()
    if _active_config is not None:
        return {
            "stale_after_sec": int(_active_config.stale_after_sec),
            "max_queued": int(_active_config.max_queued),
            "cleanup_ttl_days": int(_active_config.cleanup_ttl_days),
        }
    return {
        "stale_after_sec": 3600,
        "max_queued": 20,
        "cleanup_ttl_days": 14,
    }


def _get_lock(thread_key: str) -> threading.Lock:
    with _locks_guard:
        if thread_key not in _locks:
            _locks[thread_key] = threading.Lock()
        return _locks[thread_key]


def _thread_dir(thread_key: str) -> Path:
    return _active_thread_queue_dir() / thread_key


def _state_path(thread_key: str) -> Path:
    return _thread_dir(thread_key) / "state.json"


def _inbox_dir(thread_key: str) -> Path:
    return _thread_dir(thread_key) / "inbox"


def _inbox_rejected_dir(thread_key: str) -> Path:
    return _thread_dir(thread_key) / "inbox-rejected"


def _inbox_entry_name(seq: int, message_ts: str) -> str:
    digest = hashlib.sha256(message_ts.encode("utf-8")).hexdigest()[:16]
    return f"{seq:06d}-{digest}.json"


def _parse_received_at(value: object) -> datetime:
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _inbox_entry_is_readable(path: Path, raw: object) -> bool:
    if not re.fullmatch(_INBOX_NAME_RE, path.name):
        return False
    if not isinstance(raw, dict):
        return False
    ts = raw.get("ts")
    seq = raw.get("seq")
    received_at = raw.get("received_at")
    if not isinstance(ts, str):
        return False
    if not isinstance(seq, int):
        return False
    try:
        _parse_received_at(received_at)
    except ValueError:
        return False
    return True


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(path, text)


def _broken_state(path: Path, reason: str) -> dict:
    try:
        mtime = datetime.fromtimestamp(path.stat().st_mtime, UTC)
    except (OSError, OverflowError, ValueError):
        mtime = datetime.fromtimestamp(0, UTC)
    _log.warning(
        "thread_queue unreadable state file %s (%s); treating as running "
        "until it goes stale; fix or delete the file",
        path,
        reason,
    )
    return {"status": "running", "started_at": mtime.isoformat(), "current_uuid": None}


def _read_state(thread_key: str) -> dict:
    path = _state_path(thread_key)
    if not path.is_file():
        return {"status": "idle", "started_at": None, "current_uuid": None}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _broken_state(path, f"{type(exc).__name__}: {exc}")
    if not isinstance(raw, dict):
        return _broken_state(path, "not a JSON object")
    status = raw.get("status", "idle")
    if status not in ("idle", "running"):
        return _broken_state(path, f"unknown status {status!r}")
    return {
        "status": status,
        "started_at": raw.get("started_at"),
        "current_uuid": raw.get("current_uuid"),
    }


def read_state(conversation_id: str) -> dict:
    return _read_state(id_map.storage_key(conversation_id))


def running_conversations() -> list[str]:
    """Return conversation ids for queue directories in the ``running`` state."""
    queue_dir = _active_thread_queue_dir()
    if not queue_dir.is_dir():
        return []
    result: list[str] = []
    for child in sorted(queue_dir.iterdir(), key=lambda path: path.name):
        if not child.is_dir() or child.name.startswith("."):
            continue
        state = _read_state(child.name)
        if state.get("status") != "running":
            continue
        try:
            result.append(conversation_id_from_storage_key(child.name))
        except ValueError:
            _log.warning(
                "thread_queue skipping unreadable queue directory name=%s under %s; "
                "remove or rename the directory",
                child.name,
                queue_dir,
            )
    return result


def _write_state(thread_key: str, state: dict) -> None:
    _atomic_write_json(_state_path(thread_key), state)


def _count_inbox(thread_key: str) -> int:
    inbox = _inbox_dir(thread_key)
    if not inbox.is_dir():
        return 0
    skip = _undeletable_names(thread_key)
    return sum(
        1 for p in inbox.iterdir() if p.is_file() and p.suffix == ".json" and p.name not in skip
    )


def is_stale(state: dict, stale_after_sec: int) -> bool:
    if state.get("status") != "running":
        return False
    started_at = state.get("started_at")
    if not started_at:
        return False
    try:
        started = datetime.fromisoformat(str(started_at))
    except ValueError:
        return True
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return datetime.now(UTC) - started > timedelta(seconds=stale_after_sec)


def _attachments_payload(attachments: Sequence[Attachment]) -> list[dict]:
    return [
        {
            "name": attachment.name,
            "content_type": attachment.content_type,
            "uri": attachment.uri,
        }
        for attachment in attachments
    ]


def drained_author(entries: list[dict]) -> str | None:
    """Return the single non-empty inbox author, or None when ambiguous or absent."""
    if not entries:
        return None
    authors: set[str] = set()
    for entry in entries:
        raw = entry.get("user")
        if not isinstance(raw, str) or not raw:
            return None
        authors.add(raw)
        if len(authors) > 1:
            return None
    return next(iter(authors))


def drained_attachments(entries: list[dict]) -> tuple[Attachment, ...]:
    """Collect attachments from drained inbox entries in entry order."""
    result: list[Attachment] = []
    for entry in entries:
        raw = entry.get("attachments")
        if not isinstance(raw, list):
            continue
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if not name or not str(name).strip():
                continue
            content_type = item.get("content_type")
            uri = item.get("uri")
            result.append(
                Attachment(
                    name=str(name),
                    content_type=content_type if isinstance(content_type, str) else None,
                    uri=uri if isinstance(uri, str) else None,
                )
            )
    return tuple(result)


def _write_inbox_entry(
    thread_key: str,
    *,
    conversation_id: str,
    message_ts: str,
    author: str,
    instruction: str,
    kind: str,
    seq: int,
    attachments: Sequence[Attachment] = (),
) -> None:
    payload = {
        "kind": kind,
        "ts": message_ts,
        "seq": seq,
        "conversation_id": conversation_id,
        "user": author,
        "text": instruction,
        "received_at": _utc_now_iso(),
        "attachments": _attachments_payload(attachments),
    }
    name = _inbox_entry_name(seq, message_ts)
    _atomic_write_json(_inbox_dir(thread_key) / name, payload)


def admit(
    conversation_id: str,
    instruction: str,
    *,
    message_ts: str,
    author: str = "",
    attachments: Sequence[Attachment] = (),
) -> AdmitResult:
    """idle→accepted / running→queued / over limit→rejected. No reactions."""
    thread_key = id_map.storage_key(conversation_id)
    lock = _get_lock(thread_key)
    with lock:
        cfg = thread_queue_config()
        state = _read_state(thread_key)

        if is_stale(state, cfg["stale_after_sec"]):
            _log.info(
                "thread_queue stale reset thread_key=%s started_at=%s",
                thread_key,
                state.get("started_at"),
            )
            state = {"status": "idle", "started_at": None, "current_uuid": None}
            _write_state(thread_key, state)

        if state["status"] == "idle":
            state = {
                "status": "running",
                "started_at": _utc_now_iso(),
                "current_uuid": state.get("current_uuid"),
            }
            _write_state(thread_key, state)
            return AdmitResult(proceed=True, queued=False, status="accepted")

        queued_count = _count_inbox(thread_key)
        if queued_count >= cfg["max_queued"]:
            return AdmitResult(proceed=False, queued=False, status="rejected")

        readable, _rejected = _read_inbox_entries(thread_key)
        if any(entry.get("ts") == message_ts for _path, entry in readable):
            return AdmitResult(proceed=False, queued=True, status="queued")

        next_seq = 1
        if readable:
            next_seq = max(int(entry["seq"]) for _path, entry in readable) + 1

        kind = "cancel" if is_cancel_request(instruction) else "message"
        _write_inbox_entry(
            thread_key,
            conversation_id=conversation_id,
            message_ts=message_ts,
            author=author,
            instruction=instruction,
            kind=kind,
            seq=next_seq,
            attachments=attachments,
        )
        return AdmitResult(proceed=False, queued=True, status="queued")


def _read_inbox_entries(
    thread_key: str,
) -> tuple[list[tuple[Path, dict]], list[Path]]:
    inbox = _inbox_dir(thread_key)
    if not inbox.is_dir():
        return [], []
    readable: list[tuple[Path, dict]] = []
    rejected: list[Path] = []
    skip = _undeletable_names(thread_key)
    for path in inbox.iterdir():
        if not path.is_file() or path.name in skip:
            continue
        raw: object
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            raw = None
        if isinstance(raw, dict) and _inbox_entry_is_readable(path, raw):
            readable.append((path, raw))
        else:
            rejected.append(path)

    def sort_key(item: tuple[Path, dict]) -> tuple[datetime, int]:
        _path, entry = item
        received = _parse_received_at(entry["received_at"])
        return (received, int(entry["seq"]))

    readable.sort(key=sort_key)
    return readable, rejected


def _undeletable_names(thread_key: str) -> frozenset[str]:
    with _locks_guard:
        return frozenset(_undeletable.get(thread_key, ()))


def _retry_undeletable(thread_key: str) -> None:
    for name in _undeletable_names(thread_key):
        try:
            (_inbox_dir(thread_key) / name).unlink()
        except FileNotFoundError:
            pass
        except OSError:
            continue
        with _locks_guard:
            names = _undeletable.get(thread_key)
            if names is not None:
                names.discard(name)
                if not names:
                    del _undeletable[thread_key]


def _clear_inbox(thread_key: str, read: list[Path], rejected: list[Path]) -> None:
    for path in read:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            _log.warning(
                "thread_queue cannot remove inbox file %s: %s; "
                "it will not be returned again in this process; remove it manually",
                path,
                exc,
            )
            with _locks_guard:
                _undeletable.setdefault(thread_key, set()).add(path.name)
    if not rejected:
        return
    rejected_dir = _inbox_rejected_dir(thread_key)
    rejected_dir.mkdir(parents=True, exist_ok=True)
    first_name = rejected[0].name
    for path in rejected:
        os.replace(path, rejected_dir / path.name)
    _log.warning(
        "thread_queue inbox rejected thread_key=%s count=%d moved to %s first=%s",
        thread_key,
        len(rejected),
        rejected_dir,
        first_name,
    )


def finish_turn(conversation_id: str) -> list[dict] | None:
    """On turn completion, drain inbox. If empty, set idle and return None."""
    thread_key = id_map.storage_key(conversation_id)
    lock = _get_lock(thread_key)
    with lock:
        _retry_undeletable(thread_key)
        readable, rejected = _read_inbox_entries(thread_key)
        read_paths = [path for path, _entry in readable]
        entries = [entry for _path, entry in readable]
        if not entries:
            if rejected:
                _clear_inbox(thread_key, [], rejected)
            _write_state(
                thread_key,
                {"status": "idle", "started_at": None, "current_uuid": None},
            )
            return None

        _clear_inbox(thread_key, read_paths, rejected)
        _write_state(
            thread_key,
            {
                "status": "running",
                "started_at": _utc_now_iso(),
                "current_uuid": None,
            },
        )
        return entries


def build_composite_instruction(entries: list[dict]) -> str:
    pack = get_language_pack()
    lines = [pack.composite_header, ""]
    for index, entry in enumerate(entries, 1):
        text = entry.get("text", "")
        attachment_count = len(drained_attachments([entry]))
        if attachment_count:
            lines.append(f"[{index}] {text} [attachments: {attachment_count}]")
        else:
            lines.append(f"[{index}] {text}")
    if any(entry.get("kind") == "cancel" for entry in entries):
        lines.extend(["", pack.composite_cancel_suffix])
    return "\n".join(lines)

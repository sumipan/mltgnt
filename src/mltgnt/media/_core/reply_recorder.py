"""Inbound hook that records human thread replies into the patrol inbox."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mltgnt.interfaces import id_map
from mltgnt.media._core.hooks import OnInbound
from mltgnt.media._core.types import MediaEvent
from mltgnt.patrol.replies import PatrolReply, append_reply

__all__ = ["record_thread_replies"]


def _at_from_raw(raw: Any) -> datetime | None:
    """Slack ``ts`` (epoch seconds) when present; other media fall back to now."""
    if not isinstance(raw, Mapping):
        return None
    ts = raw.get("ts")
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(float(str(ts)), tz=UTC)
    except (ValueError, OverflowError, OSError):
        return None


def _is_thread_reply(event: MediaEvent) -> bool:
    if not event.conversation_id or not event.message_id:
        return False
    try:
        _space, thread = id_map.resolve(event.conversation_id)
        msg_space, native_id = id_map.resolve_message_id(event.message_id)
    except ValueError:
        return False
    if _space != msg_space or _space != event.space_id:
        return False
    return native_id != thread


def record_thread_replies(inbox_dir: Path) -> OnInbound:
    """Return an inbound hook that appends human thread replies under ``inbox_dir``."""

    def hook(event: MediaEvent) -> None:
        if event.from_bot or not _is_thread_reply(event):
            return
        at = _at_from_raw(event.raw) or datetime.now(UTC)
        try:
            space, thread = id_map.resolve(event.conversation_id)
        except ValueError:
            return
        append_reply(
            inbox_dir,
            PatrolReply(
                space=space,
                thread=thread,
                text=event.text,
                at=at,
                author=event.author or None,
            ),
        )

    return hook

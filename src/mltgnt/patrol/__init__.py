"""Host-facing patrol helpers."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from mltgnt.patrol.state import ack_reply as _ack_reply

__all__ = ["ack_reply"]


def ack_reply(
    state_dir: Path,
    job_id: str,
    space: str,
    thread: str | None,
    now: datetime,
    *,
    text: str | None = None,
) -> set[str]:
    """Record same-day ack for targets linked to a patrol post."""
    return _ack_reply(state_dir, job_id, space, thread, now, text=text)

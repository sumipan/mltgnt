from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

_log = logging.getLogger(__name__)

__all__ = ["EventReceiver", "RunEvent", "emit_event"]


@dataclass(frozen=True)
class RunEvent:
    kind: Literal["turn", "llm_job", "scheduled_post"]
    phase: Literal["started", "finished", "failed"]
    run_id: str
    conversation_id: str
    persona: str
    at: datetime
    text: str = ""
    code: str | None = None
    jobs_dir: Path | None = None
    job_id: str | None = None


EventReceiver = Callable[[RunEvent], None]


def emit_event(receivers: Sequence[EventReceiver], event: RunEvent) -> None:
    """Call each receiver in order; ignore return values; log and continue on exceptions."""
    for receiver in receivers:
        try:
            receiver(event)
        except Exception as exc:
            _log.warning(
                "event receiver raised; fix the event receiver: %s",
                exc,
            )

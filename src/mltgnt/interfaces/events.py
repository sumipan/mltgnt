from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, get_args

from mltgnt.exceptions import ConfigError

_log = logging.getLogger(__name__)

__all__ = ["EventReceiver", "RunEvent", "emit_event"]

_Kind = Literal["turn", "llm_job", "scheduled_post"]
_Phase = Literal["started", "finished", "failed"]
_KINDS = frozenset(get_args(_Kind))
_PHASES = frozenset(get_args(_Phase))


@dataclass(frozen=True)
class RunEvent:
    kind: _Kind
    phase: _Phase
    run_id: str
    conversation_id: str
    persona: str
    at: datetime
    text: str = ""
    code: str | None = None
    jobs_dir: Path | None = None
    job_id: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ConfigError(
                f"unknown RunEvent kind: {self.kind!r}",
                hint="kind must be one of " + ", ".join(sorted(_KINDS)),
            )
        if self.phase not in _PHASES:
            raise ConfigError(
                f"unknown RunEvent phase: {self.phase!r}",
                hint="phase must be one of " + ", ".join(sorted(_PHASES)),
            )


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

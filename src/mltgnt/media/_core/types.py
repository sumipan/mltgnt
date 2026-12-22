"""Media-agnostic inbound / outbound message types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mltgnt.interfaces.turn import Attachment

__all__ = ["MediaEvent", "MediaReaction"]


@dataclass(frozen=True)
class MediaEvent:
    """One inbound message received from a medium."""

    space_id: str
    conversation_id: str
    message_id: str
    author: str
    text: str
    attachments: tuple[Attachment, ...] = ()
    raw: Any = None
    from_bot: bool = False


@dataclass(frozen=True)
class MediaReaction:
    """One reaction (stamp) on a message in a medium."""

    space_id: str
    message_id: str
    name: str
    author: str
    from_bot: bool = False
    raw: Any = None

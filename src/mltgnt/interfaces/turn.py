"""Conversation-layer boundary types (neck: TurnInput / TurnResult) and TurnHandler Protocol.

Media-agnostic. No media-layer IDs or block shapes in fields.
mltgnt owns the neck contract; the host implements the media layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable


@dataclass(frozen=True)
class Attachment:
    """Media-agnostic attachment reference.

    `PersonaTurnHandler` writes every attachment into the prompt: its name and
    `uri`, or a could-not-be-read line when `uri` is empty.
    """

    name: str
    content_type: str | None = None
    uri: str | None = None


@dataclass(frozen=True)
class HistoryMessage:
    """One message in conversation history."""

    role: str  # "user" | "assistant" | "system"
    text: str
    persona_id: str | None = None


@dataclass(frozen=True)
class TurnInput:
    """Neck input from the conversation layer inward.

    `PersonaTurnHandler` writes every entry of `attachments` into the prompt
    after the message text (name and `uri`, or a could-not-be-read line when
    `uri` is empty).
    """

    conversation_id: str
    text: str
    attachments: tuple[Attachment, ...] = ()
    history: tuple[HistoryMessage, ...] = ()
    persona_id: str | None = None
    author_id: str | None = None
    record: bool = True
    message_id: str | None = None


@dataclass(frozen=True)
class TurnResult:
    """Neck output from the conversation layer outward."""

    kind: Literal["reply", "task"]
    text: str = ""
    task_ref: str | None = None
    reaction: str | None = None
    post_options: dict[str, Any] | None = None
    posted_message_id: str | None = None
    """id of a message the handler already posted as this reply; the bridge then does not post `text` again"""
    error: str | None = None
    """code of the failure when the turn failed (for example `TIMEOUT`); `None` for a normal reply. The text is still what the user sees."""

    def __post_init__(self) -> None:
        if self.posted_message_id is not None and self.kind != "reply":
            raise TypeError("posted_message_id is only valid for kind='reply'")
        if self.posted_message_id == "":
            raise TypeError("posted_message_id must be a non-empty string or None")
        if self.error == "":
            raise TypeError("error must be a non-empty string or None")


@runtime_checkable
class TurnHandler(Protocol):
    """Contract for the media layer to call the neck."""

    def handle(self, turn: TurnInput) -> TurnResult:
        """Process one turn; return a reply or task reference."""
        ...

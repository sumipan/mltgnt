"""Hub envelope rows -> MediaEvent (no FastAPI)."""

from __future__ import annotations

from mltgnt.interfaces.hub import HubMessage, format_author, format_sender_prefix
from mltgnt.interfaces import id_map
from mltgnt.media._core.types import MediaEvent

__all__: list[str] = ["to_media_event"]


def to_media_event(message: HubMessage, *, space_prefix: str) -> MediaEvent:
    """Map one hub message to a MediaEvent for the host bridge."""
    space_id = f"{space_prefix}{message.room}"
    thread_key = message.thread or message.id
    author = format_author(message.sender)
    return MediaEvent(
        space_id=space_id,
        conversation_id=id_map.to_conversation_id(space_id, thread_key),
        message_id=id_map.to_message_id(space_id, message.id),
        author=author,
        text=format_sender_prefix(message.sender) + message.text,
        attachments=message.attachments,
        raw=message,
    )

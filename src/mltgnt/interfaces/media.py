"""Media-agnostic client contract (MediaClient / Status) and the legacy adapter.

Lives in the lowest layer so that core packages (e.g. ``mltgnt.scheduler``) can
reference the type without importing ``mltgnt.media``.
"""

from __future__ import annotations

from enum import Enum
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

__all__ = ["Status", "MediaClient", "adapt_client"]


class Status(str, Enum):
    """Processing status shown on a posted message."""

    RECEIVED = "received"
    WORKING = "working"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@runtime_checkable
class MediaClient(Protocol):
    """Post / update messages on a medium. Failures return None / False (never raise)."""

    def post(
        self,
        text: str,
        space: str,
        thread: str | None = None,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Post ``text`` to ``space`` (optionally in ``thread``).

        Return the message id ``<space>:<native id>``, or None on failure.
        """
        ...

    def update(self, message_id: str, text: str) -> bool:
        """Replace the text of ``message_id``.

        ``message_id`` must be ``<space>:<native id>``; otherwise return False without raising.
        """
        ...

    def set_status(self, message_id: str, status: Status) -> bool:
        """Show ``status`` on ``message_id``.

        ``message_id`` must be ``<space>:<native id>``; otherwise return False without raising.
        """
        ...

    def upload(self, path: str, space: str, thread: str | None = None) -> bool:
        """Upload the file at ``path``. Default: unsupported (False)."""
        return False

    def react(self, message_id: str, name: str) -> bool:
        """Add emoji ``name`` to ``message_id``.

        ``message_id`` must be ``<space>:<native id>``; otherwise return False without raising.
        Default implementation: unsupported (False).
        """
        return False


def adapt_client(obj: Any) -> MediaClient:
    """Return ``obj`` as a MediaClient.

    Objects with ``post`` are returned unchanged.
    """
    if callable(getattr(obj, "post", None)):
        return obj  # type: ignore[no-any-return]
    raise TypeError(f"{type(obj).__name__} has no post(); pass a MediaClient")

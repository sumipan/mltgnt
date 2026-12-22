"""mltgnt.conversation — media-agnostic conversation layer (#3317).

Queue, session ledger, thread binding, compaction. Neck types live in mltgnt.interfaces.turn.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import (
    session_compact,
    session_store,
    thread_index,
    thread_persona_store,
    thread_queue,
)

if TYPE_CHECKING:
    from mltgnt.config import ConversationConfig

_active_config: ConversationConfig | None = None


def configure(config: ConversationConfig) -> None:
    """Inject conversation-layer storage paths and thresholds."""
    from .migrate import require_conversation_stores

    require_conversation_stores(
        config.queue_dir,
        config.sessions_dir,
        config.thread_index_dir,
    )
    global _active_config
    _active_config = config
    thread_queue.configure(config)
    session_store.configure(config)
    thread_index.configure(config)
    thread_persona_store.configure(config)
    session_compact.configure(config)


__all__ = [
    "configure",
    "session_compact",
    "session_store",
    "thread_index",
    "thread_persona_store",
    "thread_queue",
]

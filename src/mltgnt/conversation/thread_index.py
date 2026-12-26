"""Conversation-layer thread index (#3317).

Keyed by conversation ID. No external engine SDK dependency.
Storage is injected via ConversationConfig.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from mltgnt._atomic_write import atomic_write_text
from mltgnt.exceptions import NotConfiguredError
from mltgnt.interfaces import id_map

if TYPE_CHECKING:
    from mltgnt.config import ConversationConfig

_log = logging.getLogger(__name__)

__all__ = [
    "register_bot_post",
]

_active_config: ConversationConfig | None = None


def configure(config: ConversationConfig) -> None:
    global _active_config
    _active_config = config


def _not_configured() -> NotConfiguredError:
    return NotConfiguredError(
        "thread_index is not configured; call mltgnt.conversation.configure() first",
        hint="call mltgnt.conversation.configure(ConversationConfig(...))",
    )


def _thread_index_dir() -> Path:
    if _active_config is None:
        raise _not_configured()
    return _active_config.thread_index_dir


def _posts_dir() -> Path:
    if _active_config is None:
        raise _not_configured()
    if _active_config.posts_dir is not None:
        return _active_config.posts_dir
    return _active_config.thread_index_dir.parent / "posts"


def append_entry(
    conversation_id: str,
    posted_ts: str,
    uid: str,
    result_path: str,
    order_path: str,
) -> None:
    index_dir = _thread_index_dir()
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / f"{id_map.storage_key(conversation_id)}.jsonl"
    entry = {
        "posted_ts": posted_ts,
        "uid": uid,
        "result_path": result_path,
        "order_path": order_path,
    }
    try:
        with index_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        _log.exception(
            "[thread_index] append_entry failed: conversation_id=%s",
            conversation_id,
        )


def write_post_content(uid: str, content: str) -> str:
    """Persist reply body and return a relative-path-like reference string."""
    posts = _posts_dir()
    posts.mkdir(parents=True, exist_ok=True)
    target = posts / f"{uid}.md"
    atomic_write_text(target, content)
    return str(target)


def register_bot_post(
    conversation_id: str,
    posted_ts: str,
    uid: str,
    *,
    content: str | None = None,
    result_path: str | None = None,
    order_path: str = "",
) -> None:
    if result_path is None and content is not None:
        result_path = write_post_content(uid, content)
    append_entry(conversation_id, posted_ts, uid, result_path or "", order_path)

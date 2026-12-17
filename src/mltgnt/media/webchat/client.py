"""WebChatClient: MediaClient implementation over the WebChat store.

``post`` appends a new message, ``update`` / ``set_status`` append a new snapshot
of an existing one, ``upload`` copies an image into the files directory and posts it. Failures are logged and reported as None / False.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mltgnt.interfaces.hub import HubDisplay
from mltgnt.interfaces import id_map
from mltgnt.interfaces.media import Status
from mltgnt.media.webchat.config import ResolvedWebChatChannel, WebChatMediaConfig
from mltgnt.media.webchat.files import WebChatFiles
from mltgnt.media.webchat.store import WebChatStore

__all__ = ["WebChatClient"]

_log = logging.getLogger(__name__)

_EXTRA_AUTHOR_HINT = '; pass extra["author"] as a non-empty string'
_EXTRA_DISPLAY_HINT = '; pass extra["display"] as {"name": str, "icon_url": "https://..."}'
_UNKNOWN_SPACE_HINT = "; use a configured channel space or add the channel to WebChatMediaConfig.channels"


def _author_from_extra(extra: Mapping[str, Any] | None, default: str) -> str:
    if extra is None or "author" not in extra:
        return default
    raw = extra["author"]
    if isinstance(raw, str) and raw.strip():
        return raw
    _log.warning("webchat client: ignoring invalid extra author=%r%s", raw, _EXTRA_AUTHOR_HINT)
    return default


def _display_from_extra(extra: Mapping[str, Any] | None) -> dict[str, str] | None:
    if extra is None or "display" not in extra:
        return None
    raw = extra["display"]
    if not isinstance(raw, Mapping):
        _log.warning(
            "webchat client: ignoring invalid extra display=%r%s", raw, _EXTRA_DISPLAY_HINT
        )
        return None
    try:
        display = HubDisplay.from_mapping({k: raw[k] for k in ("name", "icon_url") if k in raw})
    except ValueError:
        _log.warning(
            "webchat client: ignoring invalid extra display=%r%s", raw, _EXTRA_DISPLAY_HINT
        )
        return None
    if display is None:
        _log.warning(
            "webchat client: ignoring empty extra display=%r%s", raw, _EXTRA_DISPLAY_HINT
        )
        return None
    mapping = display.to_mapping()
    if not mapping:
        _log.warning(
            "webchat client: ignoring empty extra display=%r%s", raw, _EXTRA_DISPLAY_HINT
        )
        return None
    return mapping


class WebChatClient:
    """Multi-channel client: ``space`` selects which channel store receives each write."""

    def __init__(
        self,
        config: WebChatMediaConfig,
        *,
        store: WebChatStore | None = None,
        files: WebChatFiles | None = None,
        author: str = "assistant",
    ) -> None:
        self._config = config
        self._default_store = store if store is not None else WebChatStore(config.store_dir)
        self._stores_by_space: dict[str, WebChatStore] = {}
        for ch in config.resolved_channels:
            if ch.space_id == config.space_id:
                self._stores_by_space[ch.space_id] = self._default_store
            else:
                self._stores_by_space[ch.space_id] = WebChatStore(ch.store_dir)
        self._files = (
            files
            if files is not None
            else WebChatFiles(config.resolved_files_dir, max_bytes=config.max_upload_bytes)
        )
        self._author = author

    @property
    def store(self) -> WebChatStore:
        return self._default_store

    def store_for(self, space: str) -> WebChatStore | None:
        return self._stores_by_space.get(space)

    def _channel_for_space(self, space: str) -> ResolvedWebChatChannel | None:
        return self._config.channel_by_space(space)

    def _post_author(self, channel: ResolvedWebChatChannel, extra: Mapping[str, Any] | None) -> str:
        channel_author = channel.author if channel.author is not None else self._author
        return _author_from_extra(extra, channel_author)

    def _upload_author(self, channel: ResolvedWebChatChannel) -> str:
        return channel.author if channel.author is not None else self._author

    def _locate(self, message_id: str) -> tuple[WebChatStore, str] | None:
        try:
            space, native_id = id_map.resolve_message_id(message_id)
        except ValueError:
            _log.debug("webchat client: invalid message_id %s", message_id)
            return None
        store = self.store_for(space)
        if store is None:
            _log.debug("webchat client: unknown space in message_id %s", message_id)
            return None
        return store, native_id

    def post(
        self,
        text: str,
        space: str,
        thread: str | None = None,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> str | None:
        channel = self._channel_for_space(space)
        if channel is None:
            _log.warning("webchat client: unknown space=%s%s", space, _UNKNOWN_SPACE_HINT)
            return None
        store = self._stores_by_space[channel.space_id]
        message_id = uuid.uuid4().hex
        author = self._post_author(channel, extra)
        append_extra: dict[str, Any] = {}
        display = _display_from_extra(extra)
        if display is not None:
            append_extra["display"] = display
        if extra is not None and extra.get("silent") is True:
            append_extra["silent"] = True
        try:
            store.append(
                message_id=message_id,
                author=author,
                text=text,
                thread_ts=thread or None,
                extra=append_extra or None,
            )
        except OSError as exc:
            _log.warning("webchat client: post failed space=%s: %s", space, exc)
            return None
        return id_map.to_message_id(channel.space_id, message_id)

    def update(self, message_id: str, text: str) -> bool:
        return self._revise(message_id, "update", text=text)

    def set_status(self, message_id: str, status: Status) -> bool:
        return self._revise(message_id, "status", status=Status(status).value)

    def upload(self, path: str, space: str, thread: str | None = None) -> bool:
        """Post the image at ``path`` as a message with no text. False for non-images or on failure."""
        channel = self._channel_for_space(space)
        if channel is None:
            _log.warning("webchat client: unknown space=%s%s", space, _UNKNOWN_SPACE_HINT)
            return False
        store = self._stores_by_space[channel.space_id]
        try:
            entry = self._files.save_path(Path(path))
            store.append(
                message_id=uuid.uuid4().hex,
                author=self._upload_author(channel),
                text="",
                thread_ts=thread or None,
                files=[entry],
            )
        except (OSError, ValueError) as exc:
            _log.error("webchat client: upload failed space=%s path=%s: %s", space, path, exc)
            return False
        return True

    def react(self, message_id: str, name: str) -> bool:
        located = self._locate(message_id)
        if located is None:
            return False
        store, native_id = located
        try:
            row = store.add_reaction(native_id, name)
        except (OSError, ValueError) as exc:
            _log.error("webchat client: reaction failed message_id=%s: %s", message_id, exc)
            return False
        if row is None:
            _log.debug("webchat client: unknown message_id=%s for reaction", message_id)
            return False
        return True

    def _revise(self, message_id: str, kind: str, **changes: str) -> bool:
        located = self._locate(message_id)
        if located is None:
            return False
        store, native_id = located
        try:
            row = store.revise(native_id, kind, **changes)
        except (OSError, ValueError) as exc:
            _log.error("webchat client: %s failed message_id=%s: %s", kind, message_id, exc)
            return False
        if row is None:
            _log.debug("webchat client: unknown message_id=%s", message_id)
            return False
        return True

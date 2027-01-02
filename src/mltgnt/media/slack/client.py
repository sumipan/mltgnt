"""SlackClient: MediaClient implementation over a Slack WebClient.

API failures are logged and reported as None / False. Invalid ``extra`` keys
raise ``MediaConfigError`` (a ``ValueError``) whose hint lists the allowed keys.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any

from mltgnt.exceptions import MediaConfigError
from mltgnt.interfaces.media import Status
from mltgnt.interfaces import id_map
from mltgnt.media.slack.config import SlackMediaConfig
from mltgnt.media.slack.mrkdwn import markdown_to_mrkdwn

POST_EXTRA_KEYS: frozenset[str] = frozenset(
    {"username", "icon_emoji", "icon_url", "blocks", "reply_broadcast", "silent"}
)
UPDATE_EXTRA_KEYS: frozenset[str] = frozenset({"blocks"})

__all__ = ["SlackClient"]

_log = logging.getLogger(__name__)


def split_text(text: str, max_chars: int) -> list[str]:
    """Split ``text`` into chunks of at most ``max_chars``, preferring newline boundaries."""
    chunks: list[str] = []
    rest = text
    while len(rest) > max_chars:
        cut = rest.rfind("\n", 0, max_chars + 1)
        if cut > 0:
            chunks.append(rest[:cut])
            rest = rest[cut + 1 :]
        else:
            chunks.append(rest[:max_chars])
            rest = rest[max_chars:]
    chunks.append(rest)
    return chunks


def _api_error(exc: BaseException) -> str:
    response = getattr(exc, "response", None)
    try:
        error = response.get("error") if response is not None else None
    except Exception:
        error = None
    return str(error or exc)


def _validate_extra_keys(extra: Mapping[str, Any] | None, allowed: frozenset[str]) -> dict[str, Any]:
    if extra is None:
        return {}
    invalid = set(extra) - allowed
    if invalid:
        raise MediaConfigError(
            f"invalid extra keys: {', '.join(sorted(invalid))}",
            code="MEDIA_EXTRA_UNKNOWN_KEY",
            hint=f"allowed extra keys: {', '.join(sorted(allowed))}",
        )
    return dict(extra)


class SlackClient:
    """Post / update / react on Slack.

    ``message_id`` values are ``<channel>:<ts>``.
    """

    def __init__(self, web_client: Any, config: SlackMediaConfig) -> None:
        self._web = web_client
        self._config = config

    def _locate(self, message_id: str) -> tuple[str, str] | None:
        try:
            return id_map.resolve_message_id(message_id)
        except ValueError:
            _log.debug("slack client: invalid message_id %s", message_id)
            return None

    def post(
        self,
        text: str,
        space: str,
        thread: str | None = None,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Post ``text`` split by ``chunk_max_chars``.

        Returns ``<space>:<first ts>`` only when every chunk was posted, and ``None``
        when any chunk fails. A caller that retries after ``None`` posts the text from
        the start again, so the first part can appear twice; a repeated part is
        accepted because it is better than a silently lost one.

        Later chunks go to ``thread``, or under the first chunk when ``thread`` is None.
        """
        validated = _validate_extra_keys(extra, POST_EXTRA_KEYS)
        all_chunk_keys = {"username", "icon_emoji", "icon_url"}
        first_chunk_only_keys = {"blocks", "reply_broadcast"}
        first_ts: str | None = None
        converted = markdown_to_mrkdwn(text)
        chunks = split_text(converted, self._config.chunk_max_chars)
        for index, chunk in enumerate(chunks, start=1):
            kwargs: dict[str, Any] = {"channel": space, "text": chunk}
            reply_to = thread or first_ts
            if reply_to:
                kwargs["thread_ts"] = reply_to
            if first_ts is None:
                for key in all_chunk_keys | first_chunk_only_keys:
                    if key in validated:
                        kwargs[key] = validated[key]
            else:
                for key in all_chunk_keys:
                    if key in validated:
                        kwargs[key] = validated[key]
            try:
                resp = self._web.chat_postMessage(**kwargs)
            except Exception as exc:
                if index == 1:
                    _log.warning("slack client: chat_postMessage failed channel=%s: %s", space, _api_error(exc))
                else:
                    _log.error(
                        "slack client: reply truncated channel=%s: posted %d of %d chunks: %s",
                        space,
                        index - 1,
                        len(chunks),
                        _api_error(exc),
                    )
                return None
            if first_ts is None:
                ts = resp.get("ts") if resp is not None else None
                if not isinstance(ts, str) or not ts.strip():
                    _log.error("slack client: chat_postMessage returned no ts channel=%s", space)
                    return None
                first_ts = ts
        if first_ts is None:
            return None
        return id_map.to_message_id(space, first_ts)

    def update(
        self,
        message_id: str,
        text: str,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> bool:
        validated = _validate_extra_keys(extra, UPDATE_EXTRA_KEYS)
        located = self._locate(message_id)
        if located is None:
            return False
        channel, ts = located
        try:
            self._web.chat_update(channel=channel, ts=ts, text=markdown_to_mrkdwn(text), **validated)
        except Exception as exc:
            _log.error("slack client: chat_update failed channel=%s ts=%s: %s", channel, ts, _api_error(exc))
            return False
        return True

    def set_status(self, message_id: str, status: Status) -> bool:
        """Replace the other status reactions on ``message_id`` with the one for ``status``."""
        name = self._config.status_reactions.get(status)
        located = self._locate(message_id) if name else None
        if name is None or located is None:
            return False
        channel, ts = located
        for other in sorted(set(self._config.status_reactions.values()) - {name}):
            self.unreact(message_id, other)
        try:
            self._web.reactions_add(channel=channel, timestamp=ts, name=name)
        except Exception as exc:
            error = _api_error(exc)
            if error == "already_reacted":
                return True
            _log.error("slack client: reactions_add %s failed channel=%s ts=%s: %s", name, channel, ts, error)
            return False
        return True

    def upload(
        self,
        path: str,
        space: str,
        thread: str | None = None,
        *,
        title: str | None = None,
    ) -> bool:
        basename = os.path.basename(path)
        kwargs: dict[str, Any] = {
            "channel": space,
            "file": path,
            "filename": basename,
            "title": title or basename,
        }
        if thread is not None:
            kwargs["thread_ts"] = thread
        try:
            self._web.files_upload_v2(**kwargs)
        except Exception as exc:
            _log.error(
                "slack client: files_upload_v2 failed channel=%s: %s",
                space,
                _api_error(exc),
            )
            return False
        return True

    def unreact(self, message_id: str, name: str) -> bool:
        """Remove emoji ``name`` from ``message_id``."""
        located = self._locate(message_id)
        if located is None:
            return False
        channel, ts = located
        try:
            self._web.reactions_remove(channel=channel, timestamp=ts, name=name)
        except Exception as exc:
            error = _api_error(exc)
            if error == "no_reaction":
                return True
            _log.debug(
                "slack client: reactions_remove %s failed channel=%s ts=%s: %s",
                name,
                channel,
                ts,
                error,
            )
            return False
        return True

    def react(self, message_id: str, name: str) -> bool:
        """Add emoji ``name`` to ``message_id`` (persona reaction, not status)."""
        located = self._locate(message_id)
        if located is None:
            return False
        channel, ts = located
        try:
            self._web.reactions_add(channel=channel, timestamp=ts, name=name)
        except Exception as exc:
            error = _api_error(exc)
            if error == "already_reacted":
                return True
            _log.error(
                "slack client: reactions_add %s failed channel=%s ts=%s: %s",
                name,
                channel,
                ts,
                error,
            )
            return False
        return True

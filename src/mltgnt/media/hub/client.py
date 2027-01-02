"""HubClient (MediaClient) and urllib-based HubTransport."""

from __future__ import annotations

import http.client
import json
import logging
import math
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import OrderedDict
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Literal

from mltgnt.env import live_environ
from mltgnt.interfaces.hub import HubAddress, HubDisplay, HubMessage, HubRevision, HubTransport
from mltgnt.interfaces import id_map
from mltgnt.interfaces.media import Status
from mltgnt.media.hub.config import HubMediaConfig
from mltgnt.media.hub.guard import check

__all__ = ["HubClient", "UrllibTransport"]

_log = logging.getLogger(__name__)
_ALLOWED_EXTRA = frozenset({"to", "hop", "origin_id", "silent"})


def _address_from_extra(data: Any) -> HubAddress | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("invalid to address")
    host = data.get("host")
    if not isinstance(host, str):
        raise ValueError("invalid to address")
    persona = data.get("persona")
    if persona is not None and not isinstance(persona, str):
        raise ValueError("invalid to address")
    return HubAddress(host, persona)


_PENDING_ID_CAP = 64


def _resend_key(
    room: str,
    thread: Any,
    to_addr: Any,
    filtered: str,
    hop: Any,
    origin_id: Any,
    display: Any,
) -> tuple[Any, ...]:
    """Fields the server compares when recognising a resend of the same message."""
    return (room, thread, to_addr, filtered, hop, origin_id, display)


class UrllibTransport:
    """HTTP transport for the hub REST API (stdlib only)."""

    def __init__(
        self,
        config: HubMediaConfig,
        *,
        timeout_sec: float = 30.0,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("timeout_sec must be a positive finite number")
        self._config = config
        self._timeout_sec = timeout_sec
        self._environ = environ if environ is not None else live_environ()
        self.last_error: str | None = None

    def _http_error_reason(self, exc: urllib.error.HTTPError) -> str:
        reason = "unknown"
        try:
            raw = exc.read()
        except (OSError, http.client.HTTPException):
            return reason
        if not raw:
            return reason
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return reason
        if not isinstance(parsed, dict):
            return reason
        detail = parsed.get("detail")
        if isinstance(detail, dict):
            detail_reason = detail.get("reason")
            if isinstance(detail_reason, str):
                return detail_reason
        if isinstance(detail, str):
            return detail
        return reason

    def _token(self) -> str | None:
        return self._environ.get(self._config.token_env)

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, Any] | None:
        self.last_error = None
        token = self._token()
        if not token:
            _log.warning(
                "hub transport: missing token env %s; configure the variable",
                self._config.token_env,
            )
            self.last_error = "transport"
            return None
        url = f"{self._config.hub_url}{path}"
        data = None
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_sec) as resp:  # noqa: S310
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            reason = self._http_error_reason(exc)
            self.last_error = f"http:{exc.code}:{reason}"
            if method == "PATCH" and exc.code == 403:
                _log.debug(
                    "hub transport: %s %s failed: HTTP %s reason=%s",
                    method,
                    path,
                    exc.code,
                    reason,
                )
            else:
                _log.error(
                    "hub transport: %s %s failed: HTTP %s reason=%s",
                    method,
                    path,
                    exc.code,
                    reason,
                )
            return None
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            _log.error("hub transport: %s %s failed: %s", method, path, exc)
            self.last_error = "transport"
            return None
        if not raw:
            return resp.status, None
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            _log.warning(
                "hub transport: invalid JSON from %s: %s; check hub response format",
                path,
                exc,
            )
            self.last_error = "transport"
            return None
        return resp.status, parsed

    def send(self, message: HubMessage) -> str | None:
        result = self._request(
            "POST",
            f"/rooms/{message.room}/messages",
            body=message.to_post_body(),
        )
        if result is None:
            return None
        status, payload = result
        if status not in (200, 201):
            return None
        if isinstance(payload, dict):
            message_id = payload.get("id")
            if isinstance(message_id, str):
                return message_id
        return None

    def revise(
        self,
        room: str,
        message_id: str,
        *,
        kind: Literal["update", "status"],
        text: str | None = None,
        status: Status | None = None,
    ) -> bool:
        try:
            body = HubRevision(kind=kind, text=text, status=status).to_patch_body()
        except ValueError:
            return False
        result = self._request(
            "PATCH",
            f"/rooms/{room}/messages/{message_id}",
            body=body,
        )
        if result is None:
            return False
        status_code, _payload = result
        return status_code == 200

    def poll(
        self,
        room: str,
        after: str | None,
        *,
        limit: int = 100,
    ) -> tuple[list[HubMessage], str | None] | None:
        path = f"/rooms/{room}/messages?limit={limit}"
        if after is not None:
            path = f"{path}&after={urllib.parse.quote(after, safe='')}"
        result = self._request("GET", path)
        if result is None:
            return None
        status_code, payload = result
        if status_code != 200 or not isinstance(payload, dict):
            return None
        raw_messages = payload.get("messages")
        cursor = payload.get("cursor")
        if not isinstance(raw_messages, list):
            return None
        if cursor is not None and not isinstance(cursor, str):
            return None
        messages: list[HubMessage] = []
        for row in raw_messages:
            if not isinstance(row, dict):
                _log.warning(
                    "hub transport: skipping non-object row in poll; repair hub store data"
                )
                continue
            try:
                messages.append(HubMessage.from_row(row))
            except ValueError as exc:
                _log.warning(
                    "hub transport: invalid poll row: %s; repair hub store data",
                    exc,
                )
        if payload.get("reset") is True:
            _log.warning(
                "hub transport: cursor reset on poll room=%s; re-sync from a fresh cursor",
                room,
            )
        missed = payload.get("missed")
        if isinstance(missed, int) and missed > 0:
            _log.warning(
                "hub transport: missed %s messages on poll room=%s; widen poll limit or backlog",
                missed,
                room,
            )
        return messages, cursor

    def guard_context(
        self,
        room: str,
        thread: str | None,
    ) -> tuple[list[Mapping[str, Any]], int] | None:
        path = f"/rooms/{room}/guard-context"
        if thread is not None:
            path = f"{path}?thread={urllib.parse.quote(thread, safe='')}"
        result = self._request("GET", path)
        if result is None:
            return None
        status_code, payload = result
        if status_code != 200 or not isinstance(payload, dict):
            return None
        rows = payload.get("thread_rows")
        count = payload.get("room_today_count")
        if not isinstance(rows, list) or not isinstance(count, int):
            return None
        typed_rows: list[Mapping[str, Any]] = [r for r in rows if isinstance(r, dict)]
        return typed_rows, count


class HubClient:
    """Post and revise messages on configured hub rooms."""

    def __init__(
        self,
        config: HubMediaConfig,
        *,
        persona: str | None,
        transport: HubTransport | None = None,
        display: HubDisplay | None = None,
    ) -> None:
        self._config = config
        self._persona = persona
        self._display = display
        self._transport = transport if transport is not None else UrllibTransport(config)
        self._pending_ids: OrderedDict[tuple[Any, ...], str] = OrderedDict()
        self.last_error: str | None = None

    def _transport_failure_reason(self, *, fallback: str = "transport") -> str:
        err = getattr(self._transport, "last_error", None)
        if isinstance(err, str) and err:
            return err
        return fallback

    def _locate(self, message_id: str) -> tuple[str, str] | None:
        try:
            space, native_id = id_map.resolve_message_id(message_id)
        except ValueError:
            _log.debug("hub client: invalid message_id %s", message_id)
            return None
        room = self._room_for_space(space)
        if room is None:
            return None
        return room, native_id

    def _room_for_space(self, space: str) -> str | None:
        prefix = self._config.space_prefix
        if not space.startswith(prefix):
            _log.debug("hub client: space %s does not start with prefix %s", space, prefix)
            return None
        room = space[len(prefix) :]
        if room not in self._config.rooms:
            _log.debug("hub client: unknown room %s for space %s", room, space)
            return None
        return room

    def _parse_extra(self, extra: Mapping[str, Any] | None) -> tuple[HubAddress | None, int, str | None]:
        hop = 0
        origin_id: str | None = None
        to_addr: HubAddress | None = None
        if not extra:
            return to_addr, hop, origin_id
        unknown = set(extra.keys()) - _ALLOWED_EXTRA
        if unknown:
            raise ValueError(f"unexpected extra keys: {sorted(unknown)!r}")
        if "to" in extra:
            to_addr = _address_from_extra(extra.get("to"))
        if "hop" in extra:
            hop_val = extra["hop"]
            if not isinstance(hop_val, int) or hop_val < 0:
                raise ValueError("invalid hop")
            hop = hop_val
        if "origin_id" in extra:
            oid = extra["origin_id"]
            if oid is not None and not isinstance(oid, str):
                raise ValueError("invalid origin_id")
            origin_id = oid
        return to_addr, hop, origin_id

    def post(
        self,
        text: str,
        space: str,
        thread: str | None = None,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> str | None:
        self.last_error = None
        room = self._room_for_space(space)
        if room is None:
            self.last_error = "room"
            return None
        try:
            to_addr, hop, origin_id = self._parse_extra(extra)
        except ValueError as exc:
            _log.debug("hub client: invalid extra: %s", exc)
            self.last_error = "input"
            return None
        try:
            filtered = self._config.outbound_filter(text) if self._config.outbound_filter is not None else text
        except Exception as exc:
            _log.warning(
                "hub client: outbound_filter failed: %s; fix the outbound_filter hook",
                exc,
            )
            self.last_error = "filter"
            return None
        if filtered is None:
            self.last_error = "filter"
            return None
        resend_key = _resend_key(room, thread, to_addr, filtered, hop, origin_id, self._display)
        message_id = self._pending_ids.get(resend_key)
        if message_id is None:
            message_id = str(uuid.uuid4())
            self._pending_ids[resend_key] = message_id
            if len(self._pending_ids) > _PENDING_ID_CAP:
                self._pending_ids.popitem(last=False)
        else:
            self._pending_ids.move_to_end(resend_key)
        sender = HubAddress(self._config.host_id, self._persona)
        message = HubMessage(
            id=message_id,
            ts=None,
            room=room,
            thread=thread,
            sender=sender,
            to=to_addr,
            text=filtered,
            attachments=(),
            hop=hop,
            origin_id=origin_id,
            kind="message",
            status=None,
            display=self._display,
        )
        try:
            ctx = self._transport.guard_context(room, thread)
        except Exception as exc:
            _log.error("hub client: guard_context failed room=%s: %s", room, exc)
            self.last_error = "transport"
            return None
        if ctx is None:
            _log.error("hub client: guard_context unavailable room=%s", room)
            self.last_error = self._transport_failure_reason()
            return None
        thread_rows, room_today_count = ctx
        verdict = check(
            message,
            thread_rows,
            room_today_count,
            datetime.now(UTC),
            config=self._config.guard,
        )
        if not verdict.ok:
            _log.debug("hub client: guard rejected post room=%s reason=%s", room, verdict.reason)
            self.last_error = f"guard:{verdict.reason}"
            return None
        try:
            sent_id = self._transport.send(message)
        except Exception as exc:
            _log.error("hub client: send failed room=%s: %s", room, exc)
            self.last_error = "transport"
            return None
        if sent_id is None:
            self.last_error = self._transport_failure_reason()
            return None
        self._pending_ids.pop(resend_key, None)
        return id_map.to_message_id(space, sent_id)

    def update(self, message_id: str, text: str) -> bool:
        self.last_error = None
        located = self._locate(message_id)
        if located is None:
            self.last_error = "unknown_message"
            return False
        room, native_id = located
        try:
            ok = self._transport.revise(room, native_id, kind="update", text=text)
        except Exception as exc:
            _log.error("hub client: update failed message_id=%s: %s", message_id, exc)
            self.last_error = "transport"
            return False
        if not ok:
            self.last_error = self._transport_failure_reason()
            return False
        return True

    def set_status(self, message_id: str, status: Status) -> bool:
        self.last_error = None
        located = self._locate(message_id)
        if located is None:
            self.last_error = "unknown_message"
            return False
        room, native_id = located
        try:
            ok = self._transport.revise(room, native_id, kind="status", status=status)
        except Exception as exc:
            _log.error("hub client: set_status failed message_id=%s: %s", message_id, exc)
            self.last_error = "transport"
            return False
        if not ok:
            self.last_error = self._transport_failure_reason()
            return False
        return True

    def upload(self, path: str, space: str, thread: str | None = None) -> bool:
        return False

    def react(self, message_id: str, name: str) -> bool:
        return False

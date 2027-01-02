"""Web Push subscription store, validation, and tail worker for WebChat."""

from __future__ import annotations

import binascii
import json
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from mltgnt.media.webchat.config import WebChatMediaConfig, WebPushConfig
from mltgnt.media.webchat.inbound import DEFAULT_AUTHOR
from mltgnt.media.webchat.store import WebChatStore

__all__: list[str] = [
    "PushSubscriptionStore",
    "PushWorker",
    "push_enabled",
    "validate_delete_body",
    "validate_subscription",
]

_log = logging.getLogger(__name__)

_ENDPOINT_MAX = 4096
_KEY_MAX = 1024


def _validate_https_endpoint(endpoint: str) -> None:
    if not endpoint.startswith("https://"):
        raise ValueError("endpoint must be https")
    parsed = urlparse(endpoint)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("endpoint must be https")


def _pywebpush_available() -> bool:
    try:
        import pywebpush  # noqa: F401
    except ImportError:
        return False
    return True


def _vapid_private_key_load_reason(exc: Exception, private_key: str) -> str:
    exc_name = type(exc).__name__
    raw = private_key.encode().replace(b"\n", b"")
    from py_vapid.utils import b64urldecode

    try:
        decoded = b64urldecode(raw)
    except (binascii.Error, ValueError):
        return f"{exc_name}: private key does not load (not base64url)"
    detail = f"base64url decodes to {len(decoded)} bytes; a raw P-256 key is 32 bytes"
    return f"{exc_name}: private key does not load ({detail})"


def vapid_key_error(push: WebPushConfig) -> str | None:
    private_key = push.vapid_private_key
    public_key = push.vapid_public_key
    if not private_key:
        return "vapid_private_key is empty"
    if not public_key:
        return "vapid_public_key is empty"
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from py_vapid import Vapid
    from py_vapid.utils import b64urlencode

    try:
        vapid = Vapid.from_string(private_key)
    except Exception as exc:
        return _vapid_private_key_load_reason(exc, private_key)
    derived = b64urlencode(
        vapid.public_key.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    ).rstrip("=")
    configured = public_key.rstrip("=")
    if derived != configured:
        return "vapid_public_key does not match vapid_private_key"
    return None


def push_enabled(config: WebChatMediaConfig) -> bool:
    """True when push is configured and ``pywebpush`` can be imported."""
    push = config.push
    if not push.enabled:
        return False
    if not push.vapid_public_key or not push.vapid_private_key:
        return False
    subject = push.vapid_subject
    if not (subject.startswith("mailto:") or subject.startswith("https://")):
        return False
    if not _pywebpush_available():
        return False
    reason = vapid_key_error(push)
    if reason is not None:
        _log.error("[webchat push] disabled: invalid VAPID key: %s", reason)
        return False
    return True


def validate_subscription(body: Mapping[str, object]) -> dict[str, object]:
    """Validate a PushSubscription JSON body; raise ValueError on failure."""
    endpoint = body.get("endpoint")
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("endpoint required")
    endpoint = endpoint.strip()
    if len(endpoint) > _ENDPOINT_MAX:
        raise ValueError("endpoint too long")
    _validate_https_endpoint(endpoint)
    keys = body.get("keys")
    if not isinstance(keys, Mapping):
        raise ValueError("keys required")
    p256dh = keys.get("p256dh")
    auth = keys.get("auth")
    if not isinstance(p256dh, str) or not p256dh.strip():
        raise ValueError("keys.p256dh required")
    if not isinstance(auth, str) or not auth.strip():
        raise ValueError("keys.auth required")
    p256dh = p256dh.strip()
    auth = auth.strip()
    if len(p256dh) > _KEY_MAX or len(auth) > _KEY_MAX:
        raise ValueError("key too long")
    return {"endpoint": endpoint, "keys": {"p256dh": p256dh, "auth": auth}}


def validate_delete_body(body: Mapping[str, object]) -> str:
    endpoint = body.get("endpoint")
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ValueError("endpoint required")
    endpoint = endpoint.strip()
    if len(endpoint) > _ENDPOINT_MAX:
        raise ValueError("endpoint too long")
    _validate_https_endpoint(endpoint)
    return endpoint


def build_notification_payload(
    row: Mapping[str, Any],
    *,
    channel_slug: str,
    body_text: str,
    display_names: Mapping[str, str],
) -> dict[str, str]:
    author = str(row.get("author") or "")
    message_id = str(row["message_id"])
    thread_ts = row.get("thread_ts")
    tag = str(thread_ts or message_id)
    url_id = str(thread_ts or message_id)
    title = display_names.get(author, author)
    return {
        "title": title,
        "body": body_text,
        "url": f"/c/{channel_slug}/t/{url_id}",
        "tag": tag,
    }


class PushSubscriptionStore:
    """Append-only JSONL log of push subscription upserts and deletes."""

    def __init__(self, store_dir: Path) -> None:
        self._path = Path(store_dir) / "push_subscriptions.jsonl"

    @property
    def path(self) -> Path:
        return self._path

    def _append(self, row: dict[str, object]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(row, ensure_ascii=False) + "\n"
        # Not using ghdag.io: the append (and the reads) must keep working when
        # fcntl is missing, so the flock is best-effort and skipped on failure.
        with self._path.open("a", encoding="utf-8") as f:
            try:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError):
                pass
            f.write(line)
            f.flush()

    def upsert(self, subscription: Mapping[str, object]) -> None:
        data = validate_subscription(subscription)
        self._append({"op": "upsert", "endpoint": data["endpoint"], "keys": data["keys"]})

    def delete(self, endpoint: str) -> bool:
        had = endpoint in {s["endpoint"] for s in self.active()}
        self._append({"op": "delete", "endpoint": endpoint})
        return had

    def active(self) -> list[dict[str, object]]:
        if not self._path.is_file():
            return []
        latest: dict[str, dict[str, object]] = {}
        with self._path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    _log.debug("[webchat push] skip broken subscription line")
                    continue
                if not isinstance(row, dict):
                    continue
                op = row.get("op")
                endpoint = row.get("endpoint")
                if not isinstance(endpoint, str) or not endpoint:
                    continue
                if op == "delete":
                    latest.pop(endpoint, None)
                elif op == "upsert" and isinstance(row.get("keys"), dict):
                    latest[endpoint] = {
                        "endpoint": endpoint,
                        "keys": row["keys"],
                    }
        return list(latest.values())


class PushWorker:
    """Tail message stores and send Web Push notifications for agent replies."""

    def __init__(
        self,
        channels: Sequence[tuple[str, WebChatStore]],
        subscriptions: PushSubscriptionStore,
        push_config: WebPushConfig,
        *,
        display_names: Mapping[str, str],
        stop_event: threading.Event | None = None,
        send: Callable[[dict[str, object], dict[str, str]], None] | None = None,
        poll_interval_sec: float = 0.5,
        join_timeout_sec: float = 5.0,
    ) -> None:
        if not channels:
            raise ValueError("channels must not be empty")
        self._channels = list(channels)
        self._subscriptions = subscriptions
        self._push_config = push_config
        self._display_names = display_names
        self._stop = stop_event if stop_event is not None else threading.Event()
        self._send = send if send is not None else self._default_send
        self._poll_interval_sec = poll_interval_sec
        self._join_timeout_sec = join_timeout_sec
        self._thread: threading.Thread | None = None
        self._started = False
        self._positions: dict[str, tuple[date, int]] = {}
        self._errors: dict[str, str] = {}

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="webchat-push", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._started:
            return
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=self._join_timeout_sec)
        self._started = False

    def _default_send(self, subscription: dict[str, object], payload: dict[str, str]) -> None:
        from pywebpush import WebPushException, webpush

        webpush(
            subscription_info=subscription,
            data=json.dumps(payload),
            vapid_private_key=self._push_config.vapid_private_key,
            vapid_claims={"sub": self._push_config.vapid_subject},
        )

    def _tail_start(self, store: WebChatStore) -> tuple[date, int]:
        day = store.today()
        path = store.path_for(day)
        offset = path.stat().st_size if path.is_file() else 0
        return day, offset

    def _poll_channel(self, slug: str, store: WebChatStore) -> None:
        day, offset = self._positions[slug]
        while not self._stop.is_set():
            # Decide before reading: rows written after this read must not be left behind.
            next_day = store.next_day(day)
            rows, offset = store.read_from(day, offset)
            self._positions[slug] = (day, offset)
            for _end, row in rows:
                if self._stop.is_set():
                    return
                self._maybe_notify(row, slug)
            if next_day is None:
                break
            day, offset = next_day, 0

    def _poll_once(self, slug: str, store: WebChatStore) -> None:
        if slug not in self._positions:
            self._positions[slug] = self._tail_start(store)
        self._poll_channel(slug, store)

    def _guarded_poll(self, slug: str, store: WebChatStore) -> None:
        try:
            self._poll_once(slug, store)
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            if self._errors.get(slug) != text:
                self._errors[slug] = text
                _log.error("[webchat push] channel %s failed: %s", slug, text, exc_info=True)
            return
        if self._errors.pop(slug, None) is not None:
            _log.info("[webchat push] channel %s works again", slug)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                for slug, store in self._channels:
                    if self._stop.is_set():
                        break
                    self._guarded_poll(slug, store)
            except Exception:
                _log.exception("[webchat push] poll loop failed; continuing")
            if self._stop.wait(self._poll_interval_sec):
                break

    def _maybe_notify(self, row: Mapping[str, Any], channel_slug: str) -> None:
        if row.get("kind") != "message":
            return
        if row.get("author") == DEFAULT_AUTHOR:
            return
        if row.get("silent") is True:
            return
        payload = build_notification_payload(
            row,
            channel_slug=channel_slug,
            body_text=self._push_config.body_text,
            display_names=self._display_names,
        )
        for subscription in self._subscriptions.active():
            try:
                self._send(subscription, payload)
            except Exception as exc:
                code = None
                try:
                    from pywebpush import WebPushException

                    if isinstance(exc, WebPushException) and exc.response is not None:
                        code = exc.response.status_code
                except ImportError:
                    pass
                if code is None:
                    status = getattr(exc, "response", None)
                    code = getattr(status, "status_code", None) if status is not None else None
                if code in (404, 410):
                    endpoint = str(subscription.get("endpoint", ""))
                    if endpoint:
                        self._subscriptions.delete(endpoint)
                    continue
                _log.error(
                    "[webchat push] send failed endpoint=%s exc=%s: %s",
                    subscription.get("endpoint"),
                    type(exc).__name__,
                    str(exc)[:200],
                )

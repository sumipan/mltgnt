"""Web Push store, API, worker selection, and payload tests."""

from __future__ import annotations

import json
import logging
import sys
import threading
import types
from datetime import date, timedelta, UTC
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("py_vapid")

from fastapi.testclient import TestClient  # noqa: E402

from mltgnt.media.webchat.app import create_app  # noqa: E402
from mltgnt.media.webchat.config import WebChatMediaConfig, WebPushConfig  # noqa: E402
from mltgnt.media.webchat.push import (  # noqa: E402
    PushSubscriptionStore,
    PushWorker,
    push_enabled,
    validate_delete_body,
    validate_subscription,
    vapid_key_error,
)
from mltgnt.media.webchat.store import WebChatStore  # noqa: E402


class _Bridge:
    def handle_event(self, _event: object) -> None:
        return None


class FakeClock:
    def __init__(self) -> None:
        from datetime import datetime, timezone

        self.now = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)

    def __call__(self):
        return self.now


def _vapid_pair() -> tuple[str, str]:
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from py_vapid import Vapid
    from py_vapid.utils import b64urlencode

    vapid = Vapid()
    vapid.generate_keys()
    private_bytes = vapid.private_key.private_numbers().private_value.to_bytes(32, "big")
    private_b64 = b64urlencode(private_bytes)
    public_b64 = b64urlencode(
        vapid.public_key.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    )
    return private_b64, public_b64


_MODULE_VAPID_PRIVATE, _MODULE_VAPID_PUBLIC = _vapid_pair()


def _base_config(tmp_path: Path, push: WebPushConfig | None = None, **kwargs: Any) -> WebChatMediaConfig:
    return WebChatMediaConfig(
        state_dir=tmp_path / "s",
        pending_dir=tmp_path / "p",
        events_dir=tmp_path / "e",
        store_dir=tmp_path / "w",
        push=push or WebPushConfig(),
        **kwargs,
    )


def _enabled_push(**kwargs: Any) -> WebPushConfig:
    return WebPushConfig(
        enabled=True,
        vapid_public_key=_MODULE_VAPID_PUBLIC,
        vapid_private_key=_MODULE_VAPID_PRIVATE,
        vapid_subject="mailto:ops@example.com",
        **kwargs,
    )


@pytest.fixture
def enable_pywebpush(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pywebpush", types.ModuleType("pywebpush"))


def test_push_enabled_requires_all_conditions(tmp_path: Path, enable_pywebpush: None) -> None:
    assert push_enabled(_base_config(tmp_path)) is False
    cfg = _base_config(tmp_path, push=_enabled_push())
    assert push_enabled(cfg) is True
    assert push_enabled(
        _base_config(
            tmp_path,
            push=WebPushConfig(
                enabled=True,
                vapid_public_key=None,
                vapid_private_key="private-key-material",
                vapid_subject="mailto:ops@example.com",
            ),
        )
    ) is False
    bad_subject = _enabled_push()
    bad_subject = WebPushConfig(
        enabled=bad_subject.enabled,
        vapid_public_key=bad_subject.vapid_public_key,
        vapid_private_key=bad_subject.vapid_private_key,
        vapid_subject="bad",
        body_text=bad_subject.body_text,
    )
    assert push_enabled(_base_config(tmp_path, push=bad_subject)) is False


class _RecordingWorker:
    def __init__(self) -> None:
        self.starts = 0
        self.stops = 0

    def start(self) -> None:
        self.starts += 1

    def stop(self) -> None:
        self.stops += 1


def test_app_starts_injected_worker_only_when_push_enabled(tmp_path: Path, enable_pywebpush: None) -> None:
    disabled_worker = _RecordingWorker()
    with TestClient(create_app(_base_config(tmp_path), _Bridge(), push_worker=disabled_worker)):
        pass
    assert (disabled_worker.starts, disabled_worker.stops) == (0, 0)

    enabled_worker = _RecordingWorker()
    with TestClient(
        create_app(
            _base_config(tmp_path, push=_enabled_push()),
            _Bridge(),
            push_worker=enabled_worker,
        )
    ):
        pass
    assert (enabled_worker.starts, enabled_worker.stops) == (1, 1)


def test_push_disabled_hides_api_routes(tmp_path: Path) -> None:
    client = TestClient(create_app(_base_config(tmp_path), _Bridge()))
    assert client.get("/config").json()["push_enabled"] is False
    assert client.get("/push/vapid-public-key").status_code == 404
    assert client.post("/push/subscriptions", json={"endpoint": "https://x", "keys": {}}).status_code == 404


def test_push_api_when_enabled(tmp_path: Path, enable_pywebpush: None) -> None:
    config = _base_config(tmp_path, push=_enabled_push())
    client = TestClient(create_app(config, _Bridge()))
    assert client.get("/config").json()["push_enabled"] is True
    assert client.get("/push/vapid-public-key").json() == {"public_key": _MODULE_VAPID_PUBLIC}

    sub = {
        "endpoint": "https://push.example/sub/1",
        "keys": {"p256dh": "k1", "auth": "k2"},
    }
    assert client.post("/push/subscriptions", json=sub).status_code == 204
    store = PushSubscriptionStore(config.store_dir)
    assert store.active() == [sub]

    assert client.request("DELETE", "/push/subscriptions", json={"endpoint": sub["endpoint"]}).status_code == 204
    assert store.active() == []

    assert client.request("DELETE", "/push/subscriptions", json={"endpoint": sub["endpoint"]}).status_code == 204


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://insecure",
        "https://",
        "https:///path",
    ],
)
def test_subscription_validation_rejects_bad_endpoint(endpoint: str) -> None:
    with pytest.raises(ValueError, match="https"):
        validate_subscription({"endpoint": endpoint, "keys": {"p256dh": "a", "auth": "b"}})


def test_subscription_validation_rejects_empty_keys() -> None:
    with pytest.raises(ValueError):
        validate_subscription({"endpoint": "https://push.example/x", "keys": {"p256dh": "", "auth": "b"}})


def test_subscription_validation_rejects_oversized_keys() -> None:
    long_key = "x" * 1025
    with pytest.raises(ValueError, match="key too long"):
        validate_subscription(
            {
                "endpoint": "https://push.example/x",
                "keys": {"p256dh": long_key, "auth": "b"},
            }
        )


def test_subscription_validation_rejects_missing_and_oversized_fields() -> None:
    with pytest.raises(ValueError, match="keys required"):
        validate_subscription({"endpoint": "https://push.example/x"})
    with pytest.raises(ValueError, match="keys.auth required"):
        validate_subscription({"endpoint": "https://push.example/x", "keys": {"p256dh": "a"}})
    with pytest.raises(ValueError, match="key too long"):
        validate_subscription(
            {
                "endpoint": "https://push.example/x",
                "keys": {"p256dh": "a", "auth": "x" * 1025},
            }
        )
    with pytest.raises(ValueError, match="endpoint too long"):
        validate_subscription(
            {
                "endpoint": "https://push.example/" + "x" * 4096,
                "keys": {"p256dh": "a", "auth": "b"},
            }
        )


def test_api_invalid_json_returns_422(tmp_path: Path, enable_pywebpush: None) -> None:
    client = TestClient(create_app(_base_config(tmp_path, push=_enabled_push()), _Bridge()))
    assert client.post("/push/subscriptions", content=b"not-json", headers={"content-type": "application/json"}).status_code == 422


def test_api_validation_422(tmp_path: Path, enable_pywebpush: None) -> None:
    client = TestClient(create_app(_base_config(tmp_path, push=_enabled_push()), _Bridge()))
    assert client.post("/push/subscriptions", json={"endpoint": "http://bad", "keys": {"p256dh": "a", "auth": "b"}}).status_code == 422
    assert client.post("/push/subscriptions", json={"endpoint": "https://", "keys": {"p256dh": "a", "auth": "b"}}).status_code == 422
    assert client.request("DELETE", "/push/subscriptions", json={"endpoint": "http://bad"}).status_code == 422
    assert client.request("DELETE", "/push/subscriptions", json={"endpoint": "https:///x"}).status_code == 422


def test_subscription_store_recovers_from_broken_lines(tmp_path: Path) -> None:
    store = PushSubscriptionStore(tmp_path / "w")
    path = store.path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '{"op":"upsert","endpoint":"https://a","keys":{"p256dh":"1","auth":"2"}}\n'
        "not json\n"
        '{"op":"delete","endpoint":"https://a"}\n'
        '{"op":"upsert","endpoint":"https://b","keys":{"p256dh":"3","auth":"4"}}\n',
        encoding="utf-8",
    )
    assert store.active() == [{"endpoint": "https://b", "keys": {"p256dh": "3", "auth": "4"}}]



def test_worker_sends_only_new_agent_messages(tmp_path: Path) -> None:
    clock = FakeClock()
    store = WebChatStore(tmp_path / "w", clock=clock)
    store.append(message_id="old", author="bot", text="skip")
    sent: list[dict[str, str]] = []
    stop = threading.Event()
    initialized = threading.Event()
    delivered = threading.Event()
    subs = PushSubscriptionStore(tmp_path / "w")
    subs.upsert({"endpoint": "https://push.example/x", "keys": {"p256dh": "a", "auth": "b"}})

    def capture(_sub: dict[str, object], payload: dict[str, str]) -> None:
        sent.append(payload)
        delivered.set()

    worker = PushWorker(
        [("general", store)],
        subs,
        _enabled_push(),
        display_names={"bot": "Bot"},
        stop_event=stop,
        send=capture,
        poll_interval_sec=0,
    )
    original_tail_start = worker._tail_start

    def signal_tail_start(store: WebChatStore) -> tuple[date, int]:
        position = original_tail_start(store)
        initialized.set()
        return position

    worker._tail_start = signal_tail_start  # type: ignore[method-assign]
    worker.start()
    initialized.wait()
    store.append(message_id="u1", author="user", text="human")
    store.revise("u1", "update", text="changed")
    store.append(message_id="n1", author="bot", text="hello")
    delivered.wait()
    worker.stop()
    assert len(sent) == 1
    assert sent[0]["body"] == WebPushConfig().body_text
    assert sent[0]["url"].endswith("/t/n1")


def test_worker_follows_next_day(tmp_path: Path) -> None:
    clock = FakeClock()
    store = WebChatStore(tmp_path / "w", clock=clock)
    sent: list[dict[str, str]] = []
    stop = threading.Event()
    initialized = threading.Event()
    delivered = threading.Event()
    subs = PushSubscriptionStore(tmp_path / "w")
    subs.upsert({"endpoint": "https://push.example/x", "keys": {"p256dh": "a", "auth": "b"}})

    def capture(_sub: dict[str, object], payload: dict[str, str]) -> None:
        sent.append(payload)
        delivered.set()

    worker = PushWorker(
        [("general", store)],
        subs,
        _enabled_push(),
        display_names={},
        stop_event=stop,
        send=capture,
        poll_interval_sec=0,
    )
    original_tail_start = worker._tail_start

    def signal_tail_start(store: WebChatStore) -> tuple[date, int]:
        position = original_tail_start(store)
        initialized.set()
        return position

    worker._tail_start = signal_tail_start  # type: ignore[method-assign]
    worker.start()
    initialized.wait()
    clock.now += timedelta(days=1)
    store.append(message_id="d2", author="bot", text="next day")
    delivered.wait()
    worker.stop()
    assert len(sent) == 1


def test_maybe_notify_skips_silent_message_rows(tmp_path: Path) -> None:
    """Issue #8287 AC6."""
    sent: list[tuple[dict[str, object], dict[str, str]]] = []
    store = WebChatStore(tmp_path / "w")
    subs = PushSubscriptionStore(tmp_path / "subs")
    subs.upsert({"endpoint": "https://push.example/a", "keys": {"p256dh": "a", "auth": "b"}})
    worker = PushWorker(
        [("general", store)],
        subs,
        _enabled_push(),
        display_names={},
        stop_event=threading.Event(),
        send=lambda sub, payload: sent.append((sub, payload)),
        poll_interval_sec=0.01,
    )
    worker._maybe_notify(
        {"kind": "message", "author": "bot", "message_id": "m", "thread_ts": None, "silent": True},
        "general",
    )
    assert sent == []


def test_maybe_notify_sends_for_agent_messages_without_silent(tmp_path: Path) -> None:
    """Issue #8287 AC7."""
    sent: list[tuple[dict[str, object], dict[str, str]]] = []
    store = WebChatStore(tmp_path / "w")
    subs = PushSubscriptionStore(tmp_path / "subs")
    subs.upsert({"endpoint": "https://push.example/a", "keys": {"p256dh": "a", "auth": "b"}})
    worker = PushWorker(
        [("general", store)],
        subs,
        _enabled_push(),
        display_names={},
        stop_event=threading.Event(),
        send=lambda sub, payload: sent.append((sub, payload)),
        poll_interval_sec=0.01,
    )
    worker._maybe_notify(
        {"kind": "message", "author": "bot", "message_id": "m", "thread_ts": None},
        "general",
    )
    assert len(sent) == 1


def test_worker_removes_gone_subscription(tmp_path: Path) -> None:
    store = WebChatStore(tmp_path / "w", clock=FakeClock())
    subs = PushSubscriptionStore(tmp_path / "w")
    endpoint = "https://push.example/gone"
    subs.upsert({"endpoint": endpoint, "keys": {"p256dh": "a", "auth": "b"}})

    class GoneError(Exception):
        response = type("R", (), {"status_code": 410})()

    worker = PushWorker(
        [("general", store)],
        subs,
        _enabled_push(),
        display_names={},
        stop_event=threading.Event(),
        send=lambda _sub, _payload: (_ for _ in ()).throw(GoneError()),
        poll_interval_sec=0.01,
    )
    worker._maybe_notify({"kind": "message", "author": "bot", "message_id": "m", "thread_ts": None}, "general")
    assert subs.active() == []


def test_worker_continues_after_other_send_errors(tmp_path: Path) -> None:
    store = WebChatStore(tmp_path / "w", clock=FakeClock())
    subs = PushSubscriptionStore(tmp_path / "w")
    subs.upsert({"endpoint": "https://push.example/a", "keys": {"p256dh": "a", "auth": "b"}})
    subs.upsert({"endpoint": "https://push.example/b", "keys": {"p256dh": "c", "auth": "d"}})
    calls = {"n": 0}

    def flaky_send(sub: dict[str, object], _payload: dict[str, str]) -> None:
        calls["n"] += 1
        if sub["endpoint"] == "https://push.example/a":
            raise RuntimeError("temporary")

    worker = PushWorker(
        [("general", store)],
        subs,
        _enabled_push(),
        display_names={},
        stop_event=threading.Event(),
        send=flaky_send,
        poll_interval_sec=0.01,
    )
    worker._maybe_notify({"kind": "message", "author": "bot", "message_id": "m", "thread_ts": None}, "general")
    assert calls["n"] == 2


def test_validate_delete_body() -> None:
    assert validate_delete_body({"endpoint": "https://x"}) == "https://x"
    with pytest.raises(ValueError):
        validate_delete_body({"endpoint": "http://x"})
    with pytest.raises(ValueError):
        validate_delete_body({"endpoint": "https://"})


def test_push_worker_start_and_stop_are_idempotent(tmp_path: Path) -> None:
    store = WebChatStore(tmp_path / "w", clock=FakeClock())
    subs = PushSubscriptionStore(tmp_path / "w")
    stop = threading.Event()
    worker = PushWorker(
        [("general", store)],
        subs,
        _enabled_push(),
        display_names={},
        stop_event=stop,
        send=lambda _sub, _payload: None,
        poll_interval_sec=0.01,
    )
    worker.start()
    worker.start()
    worker.stop()
    worker.stop()
    assert worker._thread is not None
    assert not worker._thread.is_alive()



def test_worker_notifies_with_the_row_channel_slug(tmp_path: Path) -> None:
    """AC6."""
    clock = FakeClock()
    main = WebChatStore(tmp_path / "main", clock=clock)
    side = WebChatStore(tmp_path / "side", clock=clock)
    sent: list[dict[str, str]] = []
    subs = PushSubscriptionStore(tmp_path / "main")
    subs.upsert({"endpoint": "https://push.example/x", "keys": {"p256dh": "a", "auth": "b"}})
    stop = threading.Event()
    initialized = threading.Event()
    both_channels = threading.Event()

    def capture(_sub: dict[str, object], payload: dict[str, str]) -> None:
        sent.append(payload)
        if len(sent) >= 2:
            both_channels.set()

    worker = PushWorker(
        [("main", main), ("side", side)],
        subs,
        _enabled_push(),
        display_names={},
        stop_event=stop,
        send=capture,
        poll_interval_sec=0,
    )
    original_tail_start = worker._tail_start
    initialized_channels = 0

    def signal_tail_start(store: WebChatStore) -> tuple[date, int]:
        nonlocal initialized_channels
        position = original_tail_start(store)
        initialized_channels += 1
        if initialized_channels == 2:
            initialized.set()
        return position

    worker._tail_start = signal_tail_start  # type: ignore[method-assign]
    worker.start()
    initialized.wait()
    side.append(message_id="s1", author="bot", text="side")
    main.append(message_id="m1", author="bot", text="main")
    both_channels.wait()
    worker.stop()
    urls = {p["url"] for p in sent}
    assert "/c/side/t/s1" in urls
    assert "/c/main/t/m1" in urls


def test_push_disabled_when_pywebpush_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pywebpush", None)
    assert push_enabled(_base_config(tmp_path, push=_enabled_push())) is False


def test_vapid_key_error_accepts_generated_pair(tmp_path: Path, enable_pywebpush: None) -> None:
    """Issue #10298 AC1."""
    private_key, public_key = _vapid_pair()
    push = WebPushConfig(
        enabled=True,
        vapid_private_key=private_key,
        vapid_public_key=public_key,
        vapid_subject="mailto:ops@example.com",
    )
    assert vapid_key_error(push) is None
    assert push_enabled(_base_config(tmp_path, push=push)) is True


def test_vapid_key_error_rejects_private_key_with_extra_char(
    tmp_path: Path, enable_pywebpush: None, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #10298 AC2."""
    private_key, public_key = _vapid_pair()
    bad_private = private_key + "x"
    push = WebPushConfig(
        enabled=True,
        vapid_private_key=bad_private,
        vapid_public_key=public_key,
        vapid_subject="mailto:ops@example.com",
    )
    reason = vapid_key_error(push)
    assert isinstance(reason, str)
    assert private_key not in reason
    assert bad_private not in reason
    with caplog.at_level(logging.ERROR):
        assert push_enabled(_base_config(tmp_path, push=push)) is False
    matching = [r for r in caplog.records if "[webchat push] disabled: invalid VAPID key" in r.message]
    assert len(matching) == 1
    assert bad_private not in matching[0].message
    assert private_key not in matching[0].message


def test_vapid_key_error_rejects_mismatched_public_key(tmp_path: Path, enable_pywebpush: None) -> None:
    """Issue #10298 AC3."""
    private_key, _public_key = _vapid_pair()
    _other_private, other_public = _vapid_pair()
    push = WebPushConfig(
        enabled=True,
        vapid_private_key=private_key,
        vapid_public_key=other_public,
        vapid_subject="mailto:ops@example.com",
    )
    assert vapid_key_error(push) is not None
    assert push_enabled(_base_config(tmp_path, push=push)) is False


def test_maybe_notify_logs_exception_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #10298 AC4."""
    store = WebChatStore(tmp_path / "w")
    subs = PushSubscriptionStore(tmp_path / "subs")
    subs.upsert({"endpoint": "https://push.example/a", "keys": {"p256dh": "a", "auth": "b"}})
    worker = PushWorker(
        [("general", store)],
        subs,
        _enabled_push(),
        display_names={},
        stop_event=threading.Event(),
        send=lambda _sub, _payload: (_ for _ in ()).throw(ValueError("boom")),
        poll_interval_sec=0.01,
    )
    with caplog.at_level(logging.ERROR):
        worker._maybe_notify(
            {"kind": "message", "author": "bot", "message_id": "m", "thread_ts": None},
            "general",
        )
    assert any(
        "exc=ValueError" in r.message and "boom" in r.message
        for r in caplog.records
        if r.levelname == "ERROR"
    )


def test_poll_notifies_last_minute_message_once_across_midnight(tmp_path: Path) -> None:
    """Issue #9378 AC2."""
    from datetime import datetime

    clock = FakeClock()
    clock.now = datetime(2026, 1, 5, 22, 0, tzinfo=UTC)
    store = WebChatStore(tmp_path / "w", clock=clock)
    store.append(message_id="seed", author="user", text="earlier")
    day5 = store.today()
    offset = store.path_for(day5).stat().st_size
    clock.now = datetime(2026, 1, 5, 23, 59, tzinfo=UTC)
    store.append(message_id="late", author="bot", text="midnight")
    sent: list[dict[str, str]] = []
    subs = PushSubscriptionStore(tmp_path / "w")
    subs.upsert({"endpoint": "https://push.example/x", "keys": {"p256dh": "a", "auth": "b"}})
    worker = PushWorker(
        [("general", store)],
        subs,
        _enabled_push(),
        display_names={},
        stop_event=threading.Event(),
        send=lambda _sub, payload: sent.append(payload),
        poll_interval_sec=0,
    )
    worker._positions["general"] = (day5, offset)
    clock.now = datetime(2026, 1, 6, 0, 0, tzinfo=UTC)
    worker._poll_channel("general", store)
    worker._poll_channel("general", store)
    assert len(sent) == 1
    assert worker._positions["general"] == (date(2026, 1, 6), 0)


def test_poll_reads_skipped_days_in_order(tmp_path: Path) -> None:
    """Issue #9378 AC3."""
    from datetime import datetime

    clock = FakeClock()
    clock.now = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
    store = WebChatStore(tmp_path / "w", clock=clock)
    store.append(message_id="d5", author="user", text="day5")
    day5 = store.today()
    offset = store.path_for(day5).stat().st_size
    clock.now = datetime(2026, 1, 6, 10, 0, tzinfo=UTC)
    store.append(message_id="d6", author="bot", text="six")
    clock.now = datetime(2026, 1, 7, 10, 0, tzinfo=UTC)
    store.append(message_id="d7", author="bot", text="seven")
    clock.now = datetime(2026, 1, 8, 10, 0, tzinfo=UTC)
    sent: list[dict[str, str]] = []
    subs = PushSubscriptionStore(tmp_path / "w")
    subs.upsert({"endpoint": "https://push.example/x", "keys": {"p256dh": "a", "auth": "b"}})
    worker = PushWorker(
        [("general", store)],
        subs,
        _enabled_push(),
        display_names={},
        stop_event=threading.Event(),
        send=lambda _sub, payload: sent.append(payload),
        poll_interval_sec=0,
    )
    worker._positions["general"] = (day5, offset)
    worker._poll_channel("general", store)
    assert [p["url"] for p in sent] == [
        "/c/general/t/d6",
        "/c/general/t/d7",
    ]


def test_poll_keeps_a_message_written_before_midnight_while_sending(tmp_path: Path) -> None:
    from datetime import datetime

    clock = FakeClock()
    clock.now = datetime(2026, 1, 5, 23, 58, tzinfo=UTC)
    store = WebChatStore(tmp_path / "w", clock=clock)
    store.append(message_id="first", author="bot", text="first")
    sent: list[str] = []

    def send(_sub: dict[str, object], payload: dict[str, str]) -> None:
        sent.append(payload["url"])
        if len(sent) == 1:
            clock.now = datetime(2026, 1, 5, 23, 59, tzinfo=UTC)
            store.append(message_id="late", author="bot", text="late")
            clock.now = datetime(2026, 1, 6, 0, 0, tzinfo=UTC)

    subs = PushSubscriptionStore(tmp_path / "w")
    subs.upsert({"endpoint": "https://push.example/x", "keys": {"p256dh": "a", "auth": "b"}})
    worker = PushWorker(
        [("general", store)],
        subs,
        _enabled_push(),
        display_names={},
        stop_event=threading.Event(),
        send=send,
        poll_interval_sec=0,
    )
    worker._positions["general"] = (date(2026, 1, 5), 0)
    worker._poll_channel("general", store)
    worker._poll_channel("general", store)
    assert sent == ["/c/general/t/first", "/c/general/t/late"]

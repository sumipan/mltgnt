"""Tests for the WebChat push worker, subscription log, validation and VAPID key checks."""

from __future__ import annotations

import base64
import logging
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mltgnt.media.webchat.config import WebChatMediaConfig, WebPushConfig
from mltgnt.media.webchat.inbound import DEFAULT_AUTHOR
from mltgnt.media.webchat.push import (
    PushSubscriptionStore,
    PushWorker,
    build_notification_payload,
    push_enabled,
    validate_delete_body,
    validate_subscription,
    vapid_key_error,
)
from mltgnt.media.webchat.store import WebChatStore

CLOCK = datetime(2030, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
WAIT = 5.0
AGENT = "agent-a"


class _WatchedStore(WebChatStore):
    """Real store that signals when the worker has begun reading."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.reading = threading.Event()
        self.failures = 0
        self.failed = threading.Event()

    def read_from(self, day, offset=0):
        self.reading.set()
        if self.failures > 0:
            self.failures -= 1
            if self.failures == 0:
                self.failed.set()
            raise OSError("disk gone")
        return super().read_from(day, offset)


class _SendFailure(Exception):
    def __init__(self, status_code: int | None) -> None:
        super().__init__("send failed")
        if status_code is not None:
            self.response = type("Response", (), {"status_code": status_code})()


class _Recorder:
    def __init__(self, fail: dict[str, int | None] | None = None) -> None:
        self.sent: list[tuple[dict, dict]] = []
        self.event = threading.Event()
        self.fail = fail or {}

    def __call__(self, subscription, payload) -> None:
        self.sent.append((subscription, payload))
        self.event.set()
        endpoint = subscription["endpoint"]
        if endpoint in self.fail:
            raise _SendFailure(self.fail[endpoint])

    def wait_for_tag(self, tag: str) -> None:
        while True:
            self.event.clear()
            if any(p["tag"] == tag for _, p in list(self.sent)):
                return
            if not self.event.wait(WAIT):
                raise AssertionError(f"no notification with tag {tag!r}")

    def tags(self) -> list[str]:
        return [p["tag"] for _, p in self.sent]


def _sub(name: str) -> dict:
    return {"endpoint": f"https://push.example/{name}", "keys": {"p256dh": f"p-{name}", "auth": f"a-{name}"}}


def _store(tmp_path: Path, name: str = "msgs") -> _WatchedStore:
    return _WatchedStore(tmp_path / name, clock=lambda: CLOCK)


def _add(store, mid, author=AGENT, **kw):
    return store.append(message_id=mid, author=author, text="hi", **kw)


@contextmanager
def _running(tmp_path, *, subs=("one",), fail=None, names=None, store=None, channel="general", before_start=None):
    store = store or _store(tmp_path)
    log = PushSubscriptionStore(tmp_path / "subs")
    for s in subs:
        log.upsert(_sub(s))
    rec = _Recorder(fail)
    cfg = WebPushConfig(body_text="BODY")
    if before_start:
        before_start(store)
    worker = PushWorker([(channel, store)], log, cfg, display_names=names or {}, send=rec, poll_interval_sec=0.01)
    worker.start()
    try:
        assert store.reading.wait(WAIT)
        yield store, log, rec, worker
    finally:
        worker.stop()


# 1
def test_only_new_agent_messages_are_notified(tmp_path):
    with _running(tmp_path) as (store, _log, rec, _w):
        _add(store, "m-human", author=DEFAULT_AUTHOR)
        _add(store, "m-update", kind="update")
        _add(store, "m-react", kind="reaction", reaction="x")
        _add(store, "m-silent", extra={"silent": True})
        _add(store, "m-ok")
        rec.wait_for_tag("m-ok")
    assert rec.tags() == ["m-ok"]


# 2
def test_payload_for_thread_and_plain_message():
    names = {"a1": "Alice"}
    kw = {"channel_slug": "dev", "body_text": "B", "display_names": names}
    threaded = build_notification_payload({"author": "a1", "message_id": "m2", "thread_ts": "t1"}, **kw)
    assert threaded["title"] == "Alice" and threaded["body"] == "B" and threaded["tag"] == "t1"
    assert "dev" in threaded["url"] and "t1" in threaded["url"]
    plain = build_notification_payload({"author": "zed", "message_id": "m9"}, **kw)
    assert plain["title"] == "zed" and plain["tag"] == "m9"
    assert "dev" in plain["url"] and "m9" in plain["url"]


def test_worker_sends_built_payload(tmp_path):
    with _running(tmp_path, names={AGENT: "Agent A"}, channel="ops") as (store, _l, rec, _w):
        _add(store, "m1", thread_ts="th1")
        rec.wait_for_tag("th1")
    _sub_sent, payload = rec.sent[0]
    assert payload["title"] == "Agent A" and payload["body"] == "BODY"
    assert "ops" in payload["url"] and "th1" in payload["url"]


# 3
@pytest.mark.parametrize("status", [404, 410])
def test_gone_subscription_is_removed_and_others_notified(tmp_path, status):
    dead = _sub("dead")["endpoint"]
    with _running(tmp_path, subs=("dead", "live"), fail={dead: status}) as (store, log, rec, _w):
        _add(store, "m1")
        _add(store, "m2")
        rec.wait_for_tag("m2")
        endpoints = [s["endpoint"] for s in log.active()]
    assert endpoints == [_sub("live")["endpoint"]]
    got = [(s["endpoint"], p["tag"]) for s, p in rec.sent]
    assert (_sub("live")["endpoint"], "m1") in got and (_sub("live")["endpoint"], "m2") in got


@pytest.mark.parametrize("status", [500, 403, None])
def test_other_failure_keeps_subscription(tmp_path, status):
    bad = _sub("bad")["endpoint"]
    with _running(tmp_path, subs=("bad", "live"), fail={bad: status}) as (store, log, rec, _w):
        _add(store, "m1")
        _add(store, "m2")
        rec.wait_for_tag("m2")
        endpoints = {s["endpoint"] for s in log.active()}
    assert endpoints == {bad, _sub("live")["endpoint"]}
    got = [(s["endpoint"], p["tag"]) for s, p in rec.sent]
    assert (_sub("live")["endpoint"], "m1") in got and (bad, "m2") in got


# 4
def test_existing_rows_not_notified_and_each_new_row_once(tmp_path):
    with _running(tmp_path, before_start=lambda s: _add(s, "old")) as (store, _l, rec, _w):
        _add(store, "n1")
        _add(store, "n2")
        rec.wait_for_tag("n2")
        # let the worker poll again to see whether anything is re-sent
        before = len(rec.sent)
        _add(store, "n3")
        rec.wait_for_tag("n3")
    assert rec.tags() == ["n1", "n2", "n3"] and before == 2


# 5
def test_start_is_idempotent_and_stop_ends_notifications(tmp_path):
    store = _store(tmp_path)
    log = PushSubscriptionStore(tmp_path / "subs")
    log.upsert(_sub("one"))
    rec = _Recorder()
    worker = PushWorker([("general", store)], log, WebPushConfig(), display_names={}, send=rec, poll_interval_sec=0.01)
    base = threading.active_count()
    try:
        worker.start()
        assert threading.active_count() == base + 1
        worker.start()
        assert threading.active_count() == base + 1
        assert store.reading.wait(WAIT)
        _add(store, "live")
        rec.wait_for_tag("live")
    finally:
        worker.stop()
    assert threading.active_count() == base
    _add(store, "after-stop")
    assert "after-stop" not in rec.tags()


# 6
def _keys():
    pytest.importorskip("py_vapid")
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from py_vapid import Vapid

    def enc(b: bytes) -> str:
        return base64.urlsafe_b64encode(b).rstrip(b"=").decode()

    def make() -> tuple[str, str]:
        v = Vapid()
        v.generate_keys()
        priv = v.private_key.private_numbers().private_value.to_bytes(32, "big")
        pub = v.public_key.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
        return enc(priv), enc(pub)

    return make


def _config(tmp_path: Path, **push_kw) -> WebChatMediaConfig:
    return WebChatMediaConfig(
        state_dir=tmp_path / "state",
        pending_dir=tmp_path / "pending",
        events_dir=tmp_path / "events",
        store_dir=tmp_path / "store",
        push=WebPushConfig(**push_kw),
    )


def test_vapid_key_error_for_missing_keys():
    assert vapid_key_error(WebPushConfig(vapid_private_key="", vapid_public_key="pub"))
    assert vapid_key_error(WebPushConfig(vapid_private_key="priv", vapid_public_key=""))


def test_vapid_key_error_valid_pair_is_none():
    priv, pub = _keys()()
    assert vapid_key_error(WebPushConfig(vapid_private_key=priv, vapid_public_key=pub)) is None


def test_vapid_key_error_unloadable_private_key():
    make = _keys()
    _, pub = make()
    reason = vapid_key_error(WebPushConfig(vapid_private_key="not a key!", vapid_public_key=pub))
    assert isinstance(reason, str) and reason


def test_vapid_key_error_mismatched_public_key():
    make = _keys()
    priv, _ = make()
    _, other_pub = make()
    reason = vapid_key_error(WebPushConfig(vapid_private_key=priv, vapid_public_key=other_pub))
    assert isinstance(reason, str) and reason


def test_push_enabled_false_without_valid_setup(tmp_path):
    assert not push_enabled(_config(tmp_path, enabled=False, vapid_private_key="a", vapid_public_key="b"))
    assert not push_enabled(_config(tmp_path, enabled=True, vapid_private_key="a"))
    assert not push_enabled(_config(tmp_path, enabled=True, vapid_public_key="b"))
    assert not push_enabled(
        _config(tmp_path, enabled=True, vapid_private_key="a", vapid_public_key="b", vapid_subject="ftp://x")
    )


def test_push_enabled_true_and_invalid_pair(tmp_path):
    pytest.importorskip("pywebpush")
    make = _keys()
    priv, pub = make()
    assert push_enabled(_config(tmp_path, enabled=True, vapid_private_key=priv, vapid_public_key=pub))
    assert push_enabled(
        _config(tmp_path, enabled=True, vapid_private_key=priv, vapid_public_key=pub, vapid_subject="https://example.org/c")
    )
    _, other = make()
    assert not push_enabled(_config(tmp_path, enabled=True, vapid_private_key=priv, vapid_public_key=other))


# 7
def test_active_returns_latest_state_per_endpoint(tmp_path):
    log = PushSubscriptionStore(tmp_path)
    assert log.active() == []
    log.upsert(_sub("a"))
    log.upsert(_sub("b"))
    newer = {"endpoint": _sub("a")["endpoint"], "keys": {"p256dh": "new-p", "auth": "new-a"}}
    log.upsert(newer)
    with log.path.open("a", encoding="utf-8") as f:
        f.write("{broken line\n")
    log.upsert(_sub("c"))
    assert log.delete(_sub("b")["endpoint"]) is True
    active = {s["endpoint"]: s["keys"] for s in log.active()}
    assert active == {
        _sub("a")["endpoint"]: {"p256dh": "new-p", "auth": "new-a"},
        _sub("c")["endpoint"]: _sub("c")["keys"],
    }


def test_delete_unknown_endpoint_returns_false(tmp_path):
    log = PushSubscriptionStore(tmp_path)
    log.upsert(_sub("a"))
    assert log.delete("https://push.example/unknown") is False
    assert [s["endpoint"] for s in log.active()] == [_sub("a")["endpoint"]]


# 8
_LONG = "x" * 10_000


def _bad_bodies():
    ok = _sub("ok")
    return [
        {"keys": ok["keys"]},
        {"endpoint": "", "keys": ok["keys"]},
        {"endpoint": "http://push.example/x", "keys": ok["keys"]},
        {"endpoint": ok["endpoint"]},
        {"endpoint": ok["endpoint"], "keys": {"p256dh": "", "auth": "a"}},
        {"endpoint": ok["endpoint"], "keys": {"p256dh": "p", "auth": ""}},
        {"endpoint": ok["endpoint"], "keys": {"auth": "a"}},
        {"endpoint": "https://push.example/" + _LONG, "keys": ok["keys"]},
        {"endpoint": ok["endpoint"], "keys": {"p256dh": _LONG, "auth": "a"}},
        {"endpoint": ok["endpoint"], "keys": {"p256dh": "p", "auth": _LONG}},
    ]


@pytest.mark.parametrize("index", range(10))
def test_invalid_subscription_is_rejected_and_log_unchanged(tmp_path, index):
    body = _bad_bodies()[index]
    with pytest.raises(ValueError):
        validate_subscription(body)
    log = PushSubscriptionStore(tmp_path)
    log.upsert(_sub("keep"))
    with pytest.raises(ValueError):
        log.upsert(body)
    assert [s["endpoint"] for s in log.active()] == [_sub("keep")["endpoint"]]


@pytest.mark.parametrize(
    "body",
    [{}, {"endpoint": ""}, {"endpoint": "http://push.example/x"}, {"endpoint": "https://push.example/" + _LONG}],
)
def test_invalid_delete_body_is_rejected(body):
    with pytest.raises(ValueError):
        validate_delete_body(body)


def test_valid_bodies_are_accepted():
    assert validate_subscription(_sub("ok"))["endpoint"] == _sub("ok")["endpoint"]
    assert validate_delete_body({"endpoint": _sub("ok")["endpoint"]}) == _sub("ok")["endpoint"]


# 9
def _two_channel_worker(tmp_path, first, second):
    log = PushSubscriptionStore(tmp_path / "subs")
    log.upsert(_sub("one"))
    rec = _Recorder()
    worker = PushWorker(
        [("first", first), ("second", second)], log, WebPushConfig(), display_names={}, send=rec, poll_interval_sec=0.01
    )
    return worker, rec


def test_read_error_in_one_channel_does_not_stop_worker(tmp_path):
    first, second = _store(tmp_path, "a"), _store(tmp_path, "b")
    first.failures = 1
    worker, rec = _two_channel_worker(tmp_path, first, second)
    worker.start()
    try:
        assert first.failed.wait(WAIT)
        _add(first, "m-first")
        _add(second, "m-second")
        rec.wait_for_tag("m-first")
        rec.wait_for_tag("m-second")
        assert worker._thread.is_alive()
    finally:
        worker.stop()


def test_repeated_identical_error_is_logged_once(tmp_path, caplog):
    first, second = _store(tmp_path, "a"), _store(tmp_path, "b")
    first.failures = 3
    worker, rec = _two_channel_worker(tmp_path, first, second)
    with caplog.at_level(logging.INFO, logger="mltgnt.media.webchat.push"):
        worker.start()
        try:
            assert first.failed.wait(WAIT)
            _add(first, "m-first")
            rec.wait_for_tag("m-first")
        finally:
            worker.stop()
    errors = [r for r in caplog.records if r.levelno == logging.ERROR and r.name == "mltgnt.media.webchat.push"]
    assert len(errors) == 1 and "first" in errors[0].getMessage()
    assert any("works again" in r.getMessage() for r in caplog.records)


def test_failing_first_tail_start_is_retried(tmp_path, monkeypatch):
    first, second = _store(tmp_path, "a"), _store(tmp_path, "b")
    real_today = first.today
    calls = {"n": 0}
    raised = threading.Event()

    def flaky_today():
        calls["n"] += 1
        if calls["n"] == 1:
            raised.set()
            raise OSError("clock")
        return real_today()

    monkeypatch.setattr(first, "today", flaky_today)
    worker, rec = _two_channel_worker(tmp_path, first, second)
    worker.start()
    try:
        assert raised.wait(WAIT)
        assert second.reading.wait(WAIT)
        _add(second, "m-second")
        rec.wait_for_tag("m-second")
        assert first.reading.wait(WAIT)
        _add(first, "m-first")
        rec.wait_for_tag("m-first")
    finally:
        worker.stop()

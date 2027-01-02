"""Thread-level tests for ``HubSubscriber``: polling loop, cursor files, backoff, filtering."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from mltgnt.interfaces.hub import HubAddress, HubMessage
from mltgnt.media.hub.config import HubMediaConfig
from mltgnt.media.hub import subscriber
from mltgnt.media.hub.subscriber import HubSubscriber

WAIT = 5.0


def _msg(
    mid: str,
    room: str = "r",
    *,
    sender: str = "other",
    to: HubAddress | None = None,
    kind: str = "message",
) -> HubMessage:
    return HubMessage(
        id=mid,
        ts=None,
        room=room,
        thread=None,
        sender=HubAddress(host=sender, persona=None),
        to=to,
        text="hello",
        attachments=(),
        hop=0,
        origin_id=None,
        kind=kind,
        status=None,
    )


class ScriptedTransport:
    """Network boundary stand-in: returns scripted poll results, repeating the last."""

    def __init__(self, results: list[Any], *, calls_target: int = 1) -> None:
        self._results = results
        self.calls: list[tuple[str, str | None]] = []
        self.reached = threading.Event()
        self._target = calls_target

    def poll(self, room: str, after: str | None, *, limit: int = 100) -> Any:
        self.calls.append((room, after))
        index = min(len(self.calls) - 1, len(self._results) - 1)
        if len(self.calls) >= self._target:
            self.reached.set()
        return self._results[index]


class RecordingHandler:
    def __init__(self, *, target: int = 1, fail_for: tuple[str, ...] = ()) -> None:
        self.ids: list[str] = []
        self.reached = threading.Event()
        self._target = target
        self._fail_for = fail_for

    def handle_event(self, event: Any, **kwargs: Any) -> None:
        self.ids.append(event.raw.id)
        if len(self.ids) >= self._target:
            self.reached.set()
        if event.raw.id in self._fail_for:
            raise RuntimeError("handler failed")


@pytest.fixture
def make_config(tmp_path: Path) -> Callable[..., HubMediaConfig]:
    def _make(rooms: tuple[str, ...] = ("r",)) -> HubMediaConfig:
        return HubMediaConfig(
            state_dir=tmp_path / "state",
            pending_dir=tmp_path / "pending",
            events_dir=tmp_path / "events",
            hub_url="http://hub.invalid",
            host_id="me",
            token_env="UNUSED_TOKEN",
            rooms=rooms,
            cursor_dir=tmp_path / "cursors",
            poll_interval_sec=0.01,
        )

    return _make


@pytest.fixture
def make_sub(make_config: Callable[..., HubMediaConfig]) -> Iterator[Callable[..., HubSubscriber]]:
    subs: list[HubSubscriber] = []

    def _make(transport: Any, handler: Any, rooms: tuple[str, ...] = ("r",)) -> HubSubscriber:
        sub = HubSubscriber(make_config(rooms), handler, transport=transport)
        subs.append(sub)
        return sub

    yield _make
    for sub in subs:
        sub.stop()


def test_delivers_in_order_and_start_twice_adds_no_thread(make_sub: Callable[..., HubSubscriber]) -> None:
    batch = [_msg("m1"), _msg("m2"), _msg("m3")]
    transport = ScriptedTransport([(batch, "c1")])
    handler = RecordingHandler(target=3)
    sub = make_sub(transport, handler)
    sub.start()
    assert handler.reached.wait(WAIT)
    before = set(threading.enumerate())
    sub.start()
    assert set(threading.enumerate()) == before
    assert sum(t.name == "hub-subscriber" for t in before) == 1
    sub.stop()
    assert handler.ids == ["m1", "m2", "m3"]


def test_cursor_kept_per_room_across_restart(make_sub: Callable[..., HubSubscriber]) -> None:
    rooms = ("a", "b")
    results = [([_msg("a1", "a")], "cur-a"), ([_msg("b1", "b")], "cur-b")]
    first_transport = ScriptedTransport(results, calls_target=2)
    first_handler = RecordingHandler(target=2)
    first = make_sub(first_transport, first_handler, rooms)
    first.start()
    assert first_handler.reached.wait(WAIT)
    first.stop()
    assert sorted(first_handler.ids) == ["a1", "b1"]

    second_transport = ScriptedTransport(results, calls_target=2)
    second_handler = RecordingHandler()
    second = make_sub(second_transport, second_handler, rooms)
    second.start()
    assert second_transport.reached.wait(WAIT)
    second.stop()
    first_calls: dict[str, str | None] = {}
    for room, after in second_transport.calls:
        first_calls.setdefault(room, after)
    assert first_calls == {"a": "cur-a", "b": "cur-b"}
    assert second_handler.ids == []


@pytest.mark.parametrize(
    "content",
    ["not json {", json.dumps(["x"]), json.dumps({"cursor": 1, "recent_ids": []})],
)
def test_corrupt_cursor_is_renamed_and_rewritten(
    make_sub: Callable[..., HubSubscriber], tmp_path: Path, content: str
) -> None:
    cursor_file = tmp_path / "cursors" / "r.json"
    cursor_file.parent.mkdir(parents=True)
    cursor_file.write_text(content, encoding="utf-8")
    transport = ScriptedTransport([([_msg("m1")], "c1")])
    handler = RecordingHandler()
    sub = make_sub(transport, handler)
    sub.start()
    assert handler.reached.wait(WAIT)
    sub.stop()
    assert transport.calls[0] == ("r", None)
    assert (tmp_path / "cursors" / "r.json.corrupt").exists()
    saved = json.loads(cursor_file.read_text(encoding="utf-8"))
    assert saved == {"cursor": "c1", "recent_ids": ["m1"]}
    assert handler.ids == ["m1"]


def test_failed_poll_waits_and_stop_interrupts_the_wait(make_sub: Callable[..., HubSubscriber]) -> None:
    transport = ScriptedTransport([None])
    sub = make_sub(transport, RecordingHandler())
    delays: list[float] = []
    waiting = threading.Event()
    original = sub._interruptible_sleep

    def recording_sleep(seconds: float) -> bool:
        delays.append(seconds)
        waiting.set()
        return original(seconds)

    sub._interruptible_sleep = recording_sleep  # type: ignore[method-assign]
    sub.start()
    assert waiting.wait(WAIT)
    assert delays == [subscriber._BACKOFF_SCHEDULE[0]]
    assert len(transport.calls) == 1
    thread = sub._thread
    assert thread is not None
    sub.stop()
    assert not thread.is_alive()
    assert len(transport.calls) == 1


def test_handler_exception_does_not_stop_loop(make_sub: Callable[..., HubSubscriber]) -> None:
    transport = ScriptedTransport([([_msg("m1"), _msg("m2")], "c1")], calls_target=4)
    handler = RecordingHandler(target=2, fail_for=("m1",))
    sub = make_sub(transport, handler)
    sub.start()
    assert handler.reached.wait(WAIT)
    assert transport.reached.wait(WAIT)
    sub.stop()
    assert handler.ids.count("m1") == 1
    assert handler.ids.count("m2") == 1


def test_filter_drops_own_other_host_and_non_message(make_sub: Callable[..., HubSubscriber]) -> None:
    batch = [
        _msg("own", sender="me"),
        _msg("elsewhere", to=HubAddress("elsewhere", None)),
        _msg("status", kind="status"),
        _msg("valid"),
    ]
    transport = ScriptedTransport([(batch, "c1")])
    handler = RecordingHandler()
    sub = make_sub(transport, handler)
    sub.start()
    assert handler.reached.wait(WAIT)
    sub.stop()
    assert handler.ids == ["valid"]


def test_poll_exception_keeps_thread_alive_and_polling(make_sub: Callable[..., HubSubscriber]) -> None:
    class RaisingOnce:
        def __init__(self) -> None:
            self.calls = 0

        def poll(self, room: str, after: str | None, *, limit: int = 100) -> Any:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("boom")
            return ([_msg("m1")], "c1")

    handler = RecordingHandler()
    sub = make_sub(RaisingOnce(), handler)
    sub._interruptible_sleep = lambda seconds: False  # type: ignore[method-assign]
    sub.start()
    assert handler.reached.wait(WAIT)
    assert sub._thread is not None and sub._thread.is_alive()
    assert handler.ids == ["m1"]


def test_truncated_first_poll_backs_off_then_delivers(tmp_path: Path, make_config: Callable[..., HubMediaConfig]) -> None:
    import json as _json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from mltgnt.media.hub.client import UrllibTransport

    good = _json.dumps({"messages": [_msg("m1").to_row()], "cursor": "c1"}).encode()
    count = {"n": 0}

    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            count["n"] += 1
            body = b'{"messages": [' if count["n"] == 1 else good
            self.send_response(200)
            self.send_header("Content-Length", str(len(good) + 50 if count["n"] == 1 else len(good)))
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def log_message(self, *a: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    cfg = make_config()
    from dataclasses import replace

    cfg = replace(cfg, hub_url=f"http://127.0.0.1:{server.server_address[1]}")
    handler = RecordingHandler()
    sub = HubSubscriber(cfg, handler, transport=UrllibTransport(cfg, timeout_sec=5.0, environ={"UNUSED_TOKEN": "t"}))
    delays: list[float] = []

    def fake_sleep(seconds: float) -> bool:
        delays.append(seconds)
        return False

    sub._interruptible_sleep = fake_sleep  # type: ignore[method-assign]
    try:
        sub.start()
        assert handler.reached.wait(WAIT)
    finally:
        sub.stop()
        server.shutdown()
        server.server_close()
    assert delays[0] == subscriber._BACKOFF_SCHEDULE[0]
    assert handler.ids == ["m1"]

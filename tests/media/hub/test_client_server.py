"""Live hub client against a running FastAPI server (Issue #9945)."""

from __future__ import annotations

import logging
import socket
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
import uvicorn

from mltgnt.interfaces.hub import HubAddress, HubDisplay, HubMessage
from mltgnt.interfaces.media import Status
from mltgnt.interfaces.turn import Attachment
from mltgnt.media.hub.client import HubClient, UrllibTransport
from mltgnt.media.hub.config import HubMediaConfig
from mltgnt.media.hub.guard import GuardConfig
from mltgnt.media.hub.server import HubServerConfig, create_app


class _FixedClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 5, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def _hub_server_config(tmp_path: Path) -> HubServerConfig:
    return HubServerConfig(
        store_dir=tmp_path / "store",
        rooms=("lobby",),
        memory_rooms=frozenset({"lobby"}),
        unguarded_rooms=frozenset({"lobby"}),
        token_env={"host-a": "TOKEN_A"},
        guard=GuardConfig(hop_limit=3, max_agent_run=4, min_interval_sec=5.0, room_daily_limit=200),
    )


def _listen_on_port(port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen()
    return sock


def start_live_hub(
    sock: socket.socket,
    tmp_path: Path,
    clock: _FixedClock,
) -> tuple[uvicorn.Server, threading.Thread]:
    port = sock.getsockname()[1]
    app = create_app(
        _hub_server_config(tmp_path),
        environ={"TOKEN_A": "secret-a"},
        clock=clock,
    )
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    return server, thread


def stop_live_hub(server: uvicorn.Server, thread: threading.Thread) -> None:
    server.should_exit = True
    thread.join()


@pytest.fixture
def live_hub(tmp_path: Path) -> tuple[int, threading.Thread, uvicorn.Server, _FixedClock, socket.socket]:
    sock = socket.create_server(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    clock = _FixedClock()
    server, thread = start_live_hub(sock, tmp_path, clock)
    yield port, thread, server, clock, sock
    stop_live_hub(server, thread)
    sock.close()


def _post_memory_row(transport: UrllibTransport, message_id: str, text: str = "x") -> None:
    message = HubMessage(
        id=message_id,
        ts=None,
        room="lobby",
        thread=None,
        sender=HubAddress("host-a", None),
        to=None,
        text=text,
        attachments=(),
        hop=0,
        origin_id=None,
        kind="message",
        status=None,
    )
    assert transport.send(message) == message_id


def _media_config(tmp_path: Path, port: int) -> HubMediaConfig:
    return HubMediaConfig(
        state_dir=tmp_path / "s",
        pending_dir=tmp_path / "p",
        events_dir=tmp_path / "e",
        hub_url=f"http://127.0.0.1:{port}",
        host_id="host-a",
        token_env="TOKEN_A",
        rooms=("lobby",),
        guard=GuardConfig(hop_limit=3, max_agent_run=4, min_interval_sec=5.0, room_daily_limit=200),
    )


def test_client_posts_revises_and_polls_three_rows(
    tmp_path: Path,
    live_hub: tuple[int, threading.Thread, uvicorn.Server, _FixedClock, socket.socket],
) -> None:
    """Issue #9945 AC2."""
    port, _thread, _server, _clock, _sock = live_hub
    environ = {"TOKEN_A": "secret-a"}
    media = _media_config(tmp_path, port)
    display = HubDisplay(name="Staff A", icon_url="https://example.com/a.png")
    transport = UrllibTransport(media, environ=environ)
    client = HubClient(media, persona="persona-x", transport=transport, display=display)
    message_id = client.post(
        "hello",
        "hub.lobby",
        thread="t-1",
        extra={
            "to": {"host": "host-b", "persona": "persona-y"},
            "hop": 1,
            "origin_id": "o-1",
        },
    )
    assert message_id is not None
    assert client.update(message_id, "revised") is True
    assert client.set_status(message_id, Status.DONE) is True
    polled = transport.poll("lobby", None)
    assert polled is not None
    messages, _cursor = polled
    assert len(messages) == 3
    native_id = message_id.split(":", 1)[1]
    expected_first = HubMessage(
        id=native_id,
        ts=None,
        room="lobby",
        thread="t-1",
        sender=HubAddress("host-a", "persona-x"),
        to=HubAddress("host-b", "persona-y"),
        text="hello",
        attachments=(),
        hop=1,
        origin_id="o-1",
        kind="message",
        status=None,
        display=display,
    )

    def without_ts(msg: HubMessage) -> HubMessage:
        return HubMessage(
            id=msg.id,
            ts=None,
            room=msg.room,
            thread=msg.thread,
            sender=msg.sender,
            to=msg.to,
            text=msg.text,
            attachments=msg.attachments,
            hop=msg.hop,
            origin_id=msg.origin_id,
            kind=msg.kind,
            status=msg.status,
            display=msg.display,
        )

    assert without_ts(messages[0]) == without_ts(expected_first)
    assert messages[1].kind == "update"
    assert messages[1].text == "revised"
    assert messages[2].kind == "status"
    assert messages[2].status == Status.DONE.value


def test_send_with_attachments_round_trips_through_poll(
    tmp_path: Path,
    live_hub: tuple[int, threading.Thread, uvicorn.Server, _FixedClock, socket.socket],
) -> None:
    """Issue #9945 AC3."""
    port, _thread, _server, _clock, _sock = live_hub
    environ = {"TOKEN_A": "secret-a"}
    media = _media_config(tmp_path, port)
    transport = UrllibTransport(media, environ=environ)
    attachments = (
        Attachment(name="a.png", content_type="image/png", uri="file:///a.png"),
        Attachment(name="b.txt"),
    )
    message = HubMessage(
        id=str(uuid.uuid4()),
        ts=None,
        room="lobby",
        thread=None,
        sender=HubAddress("host-a", None),
        to=None,
        text="files",
        attachments=attachments,
        hop=0,
        origin_id=None,
        kind="message",
        status=None,
    )
    sent_id = transport.send(message)
    assert sent_id == message.id
    polled = transport.poll("lobby", None)
    assert polled is not None
    rows, _cursor = polled
    assert len(rows) == 1

    def without_ts(msg: HubMessage) -> HubMessage:
        return HubMessage(
            id=msg.id,
            ts=None,
            room=msg.room,
            thread=msg.thread,
            sender=msg.sender,
            to=msg.to,
            text=msg.text,
            attachments=msg.attachments,
            hop=msg.hop,
            origin_id=msg.origin_id,
            kind=msg.kind,
            status=msg.status,
            display=msg.display,
        )

    assert without_ts(rows[0]) == without_ts(message)


def test_poll_after_server_restart_returns_all_new_rows_and_warns(
    tmp_path: Path,
    live_hub: tuple[int, threading.Thread, uvicorn.Server, _FixedClock, socket.socket],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Issue #9946 AC1."""
    port, thread, server, clock, sock = live_hub
    environ = {"TOKEN_A": "secret-a"}
    media = _media_config(tmp_path, port)
    transport = UrllibTransport(media, environ=environ)
    for idx in range(57):
        _post_memory_row(transport, f"pre-{idx}")
    polled = transport.poll("lobby", None, limit=100)
    assert polled is not None
    _messages, cursor = polled
    assert cursor is not None
    stop_live_hub(server, thread)
    sock.close()
    restarted_sock = _listen_on_port(port)
    server, thread = start_live_hub(restarted_sock, tmp_path, clock)
    for idx in range(60):
        _post_memory_row(transport, f"post-{idx}")
    caplog.set_level(logging.WARNING)
    after = transport.poll("lobby", cursor, limit=200)
    assert after is not None
    messages, new_cursor = after
    assert len(messages) == 60
    assert new_cursor is not None
    assert any("lobby" in r.getMessage() and "reset" in r.getMessage() for r in caplog.records)
    stop_live_hub(server, thread)
    restarted_sock.close()


def test_poll_reports_missed_rows_when_reader_lags(
    tmp_path: Path,
    live_hub: tuple[int, threading.Thread, uvicorn.Server, _FixedClock, socket.socket],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Issue #9946 AC2."""
    port, _thread, _server, _clock, _sock = live_hub
    environ = {"TOKEN_A": "secret-a"}
    media = _media_config(tmp_path, port)
    transport = UrllibTransport(media, environ=environ)
    _post_memory_row(transport, "first")
    first = transport.poll("lobby", None, limit=1)
    assert first is not None
    _messages, cursor = first
    assert cursor is not None
    for idx in range(150):
        _post_memory_row(transport, f"lag-{idx}")
    caplog.set_level(logging.WARNING)
    lagged = transport.poll("lobby", cursor, limit=200)
    assert lagged is not None
    messages, _new_cursor = lagged
    assert len(messages) == 100
    missed_logs = [r for r in caplog.records if "missed" in r.getMessage() and "lobby" in r.getMessage()]
    assert missed_logs
    assert "50" in missed_logs[0].getMessage()

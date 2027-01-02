"""HTTP-level tests for UrllibTransport against a local server on 127.0.0.1."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from mltgnt.interfaces.hub import HubAddress, HubMessage
from mltgnt.media.hub.client import UrllibTransport
from mltgnt.media.hub.config import HubMediaConfig

TOKEN_ENV = "HUB_TEST_TOKEN"
ENV = {TOKEN_ENV: "tok"}
HANG = "hang"


class _Handler(BaseHTTPRequestHandler):
    def _handle(self) -> None:
        srv = self.server
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        srv.requests.append(
            {
                "method": self.command,
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": json.loads(raw.decode("utf-8")) if raw else None,
            }
        )
        reply = srv.replies.pop(0) if srv.replies else (200, b"{}")
        if reply == HANG:
            srv.release.wait()
            return
        status, body, *declared = reply
        self.send_response(status)
        self.send_header("Content-Length", str(declared[0] if declared else len(body)))
        self.end_headers()
        self.wfile.write(body)
        if declared:
            self.close_connection = True

    do_GET = do_POST = do_PATCH = _handle

    def log_message(self, *args: Any) -> None:
        pass


class Hub:
    def __init__(self, server: ThreadingHTTPServer) -> None:
        self.server = server
        self.url = f"http://127.0.0.1:{server.server_address[1]}"

    @property
    def requests(self) -> list[dict[str, Any]]:
        return self.server.requests

    def reply(self, status: int, body: Any = b"") -> None:
        if not isinstance(body, bytes):
            body = json.dumps(body).encode("utf-8")
        self.server.replies.append((status, body))

    def hang(self) -> None:
        self.server.replies.append(HANG)


@pytest.fixture
def hub():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    server.requests = []
    server.replies = []
    server.release = threading.Event()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield Hub(server)
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _config(tmp_path, url: str) -> HubMediaConfig:
    return HubMediaConfig(
        state_dir=tmp_path / "state",
        pending_dir=tmp_path / "pending",
        events_dir=tmp_path / "events",
        hub_url=url,
        host_id="hostA",
        token_env=TOKEN_ENV,
        rooms=("lobby",),
    )


@pytest.fixture
def transport(tmp_path, hub) -> UrllibTransport:
    return UrllibTransport(_config(tmp_path, hub.url), timeout_sec=5.0, environ=ENV)


def _msg(mid: str = "m1", text: str = "hello", thread: str | None = None) -> HubMessage:
    return HubMessage(
        id=mid,
        ts="2026-01-01T00:00:00Z",
        room="lobby",
        thread=thread,
        sender=HubAddress("hostA", "alice"),
        to=None,
        text=text,
        attachments=(),
        hop=0,
        origin_id=None,
        kind="message",
        status=None,
    )


# -- failure scenarios shared across operations ------------------------------

_CALLS = {
    "send": (lambda t: t.send(_msg()), None),
    "revise": (lambda t: t.revise("lobby", "m1", kind="update", text="x"), False),
    "poll": (lambda t: t.poll("lobby", None), None),
    "guard": (lambda t: t.guard_context("lobby", None), None),
}
_call_params = pytest.mark.parametrize("op", list(_CALLS))


def _run(op: str, transport: UrllibTransport):
    call, failure = _CALLS[op]
    return call(transport), failure


# 1. send


def test_send_posts_body_with_auth_and_returns_id(hub, transport):
    hub.reply(201, {"id": "srv-1"})
    message = _msg(thread="t1")
    assert transport.send(message) == "srv-1"
    req = hub.requests[0]
    assert req["method"] == "POST"
    assert req["path"] == "/rooms/lobby/messages"
    assert req["headers"]["authorization"] == "Bearer tok"
    assert req["headers"]["content-type"] == "application/json"
    assert req["body"] == message.to_post_body()


@pytest.mark.parametrize("body", [{}, {"id": 5}, [1]])
def test_send_without_string_id_returns_none(hub, transport, body):
    hub.reply(200, body)
    assert transport.send(_msg()) is None
    assert transport.last_error is None


def test_send_accepted_202_returns_none(hub, transport):
    hub.reply(202, {"id": "srv-1"})
    assert transport.send(_msg()) is None


# 2. revise


def test_revise_update_patches_text(hub, transport):
    hub.reply(200, {"ok": True})
    assert transport.revise("lobby", "m1", kind="update", text="new") is True
    req = hub.requests[0]
    assert req["method"] == "PATCH"
    assert req["path"] == "/rooms/lobby/messages/m1"
    assert req["headers"]["authorization"] == "Bearer tok"
    assert req["body"] == {"kind": "update", "text": "new"}


def test_revise_status_patches_status_and_accepts_empty_body(hub, transport):
    hub.reply(200, b"")
    assert transport.revise("lobby", "m1", kind="status", status="done") is True
    assert hub.requests[0]["body"] == {"kind": "status", "status": "done"}


def test_revise_non_200_success_status_is_false(hub, transport):
    hub.reply(202, b"{}")
    assert transport.revise("lobby", "m1", kind="update", text="x") is False


def test_revise_update_without_text_sends_nothing(hub, transport):
    assert transport.revise("lobby", "m1", kind="update") is False
    assert hub.requests == []


# 3. poll


def test_poll_sends_limit_and_returns_messages_with_cursor(hub, transport):
    rows = [_msg("a", "one").to_row(), _msg("b", "two").to_row()]
    hub.reply(200, {"messages": rows, "cursor": "c2"})
    result = transport.poll("lobby", None, limit=7)
    assert result == ([_msg("a", "one"), _msg("b", "two")], "c2")
    req = hub.requests[0]
    assert req["method"] == "GET"
    assert req["path"] == "/rooms/lobby/messages?limit=7"
    assert req["headers"]["authorization"] == "Bearer tok"


def test_poll_url_encodes_after(hub, transport):
    hub.reply(200, {"messages": [], "cursor": None})
    assert transport.poll("lobby", "a/b c") == ([], None)
    assert hub.requests[0]["path"] == "/rooms/lobby/messages?limit=100&after=a%2Fb%20c"


def test_poll_skips_invalid_rows_and_keeps_valid_ones(hub, transport):
    rows = ["junk", 3, {"message_id": "x"}, _msg("ok", "fine").to_row()]
    hub.reply(200, {"messages": rows, "cursor": "c"})
    assert transport.poll("lobby", None) == ([_msg("ok", "fine")], "c")


def test_poll_skips_unknown_kind_row_with_warning(hub, transport, caplog):
    bad = {**_msg("bad", "x").to_row(), "kind": "bogus"}
    hub.reply(200, {"messages": [bad, _msg("ok", "fine").to_row()], "cursor": "c"})
    with caplog.at_level("WARNING"):
        result = transport.poll("lobby", None)
    assert result == ([_msg("ok", "fine")], "c")
    warnings = [r for r in caplog.records if "invalid poll row" in r.getMessage()]
    assert len(warnings) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"messages": "nope", "cursor": "c"},
        {"cursor": "c"},
        {"messages": [], "cursor": 5},
        [],
    ],
)
def test_poll_malformed_payload_returns_none(hub, transport, payload):
    hub.reply(200, payload)
    assert transport.poll("lobby", None) is None


# 4. guard_context


def test_guard_context_with_thread_quotes_query(hub, transport):
    hub.reply(200, {"thread_rows": [{"a": 1}, "skip"], "room_today_count": 4})
    assert transport.guard_context("lobby", "t/1 x") == ([{"a": 1}], 4)
    assert hub.requests[0]["path"] == "/rooms/lobby/guard-context?thread=t%2F1%20x"


def test_guard_context_without_thread_has_no_query(hub, transport):
    hub.reply(200, {"thread_rows": [], "room_today_count": 0})
    assert transport.guard_context("lobby", None) == ([], 0)
    assert hub.requests[0]["path"] == "/rooms/lobby/guard-context"


@pytest.mark.parametrize(
    "payload",
    [
        {"thread_rows": []},
        {"thread_rows": [], "room_today_count": "3"},
        {"thread_rows": "x", "room_today_count": 1},
    ],
)
def test_guard_context_malformed_payload_returns_none(hub, transport, payload):
    hub.reply(200, payload)
    assert transport.guard_context("lobby", None) is None


# 5. HTTP error replies


@pytest.mark.parametrize("op", list(_CALLS))
@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (400, {"detail": "bad input"}, "http:400:bad input"),
        (500, {"detail": {"reason": "boom"}}, "http:500:boom"),
        (404, b"", "http:404:unknown"),
        (502, b"<html>", "http:502:unknown"),
        (409, {"other": 1}, "http:409:unknown"),
        (409, {"detail": {"x": 1}}, "http:409:unknown"),
        (409, [1, 2], "http:409:unknown"),
    ],
)
def test_http_error_returns_failure_and_records_reason(hub, transport, op, status, body, expected):
    hub.reply(status, body)
    result, failure = _run(op, transport)
    assert result == failure
    assert transport.last_error == expected


def test_revise_forbidden_returns_false_with_reason(hub, transport):
    hub.reply(403, {"detail": {"reason": "not_owner"}})
    assert transport.revise("lobby", "m1", kind="update", text="x") is False
    assert transport.last_error == "http:403:not_owner"


# 6. transport-level failures


@pytest.fixture
def refused_url():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        sock.close()


@_call_params
def test_refused_connection_returns_failure(tmp_path, refused_url, op):
    t = UrllibTransport(_config(tmp_path, refused_url), timeout_sec=5.0, environ=ENV)
    result, failure = _run(op, t)
    assert result == failure
    assert t.last_error == "transport"


@_call_params
def test_timeout_returns_failure(tmp_path, hub, op):
    hub.hang()
    t = UrllibTransport(_config(tmp_path, hub.url), timeout_sec=0.2, environ=ENV)
    result, failure = _run(op, t)
    assert result == failure
    assert t.last_error == "transport"


@_call_params
def test_non_json_success_reply_returns_failure(hub, transport, op):
    hub.reply(200, b"not json")
    result, failure = _run(op, transport)
    assert result == failure
    assert transport.last_error == "transport"


def test_successful_call_resets_last_error(hub, transport):
    hub.reply(200, b"not json")
    assert transport.send(_msg()) is None
    assert transport.last_error == "transport"
    hub.reply(200, {"id": "srv-2"})
    assert transport.send(_msg()) == "srv-2"
    assert transport.last_error is None


# 7. missing token


@_call_params
def test_missing_token_returns_failure_without_request(tmp_path, hub, op):
    t = UrllibTransport(_config(tmp_path, hub.url), timeout_sec=5.0, environ={})
    result, failure = _run(op, t)
    assert result == failure
    assert t.last_error == "transport"
    assert hub.requests == []


# 8. constructor validation


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_invalid_timeout_raises_value_error(tmp_path, timeout):
    with pytest.raises(ValueError):
        UrllibTransport(_config(tmp_path, "http://127.0.0.1:1"), timeout_sec=timeout, environ=ENV)


# -- responses cut off midway -------------------------------------------------


def _truncated(hub: Hub, status: int = 200) -> None:
    hub.server.replies.append((status, b'{"id": "x", "messages": [], "cu', 100))


@_call_params
def test_truncated_success_body_returns_failure_with_transport_reason(hub, transport, op):
    _truncated(hub)
    result, failure = _run(op, transport)
    assert result == failure
    assert transport.last_error == "transport"


def test_truncated_error_body_keeps_http_reason_unknown(hub, transport):
    _truncated(hub, 409)
    assert transport.send(_msg()) is None
    assert transport.last_error == "http:409:unknown"

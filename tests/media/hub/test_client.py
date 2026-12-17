"""HubClient and guard / filter behaviour."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import pytest
import urllib.error

from mltgnt.interfaces.hub import HubAddress, HubMessage, HubTransport
from mltgnt.interfaces.media import MediaClient, Status
from mltgnt.media.hub.client import HubClient, UrllibTransport
from mltgnt.media.hub.config import HubMediaConfig
from mltgnt.media.hub.guard import GuardConfig


def _config(tmp_path: Path, **kwargs: object) -> HubMediaConfig:
    defaults = {
        "state_dir": tmp_path / "s",
        "pending_dir": tmp_path / "p",
        "events_dir": tmp_path / "e",
        "hub_url": "http://127.0.0.1:8790",
        "host_id": "host-a",
        "token_env": "HUB_TOKEN",
        "rooms": ("r1",),
        "guard": GuardConfig(hop_limit=3, max_agent_run=4, min_interval_sec=5.0, room_daily_limit=200),
    }
    defaults.update(kwargs)
    return HubMediaConfig(**defaults)  # type: ignore[arg-type]


class FakeTransport:
    def __init__(self) -> None:
        self.sent: list[HubMessage] = []
        self.guard_calls: list[tuple[str, str | None]] = []
        self.thread_rows: list[Mapping[str, Any]] = []
        self.room_today_count = 0
        self.fail_send = False
        self.fail_guard = False
        self.fail_revise = False
        self.last_error: str | None = None
        self.revise_calls: list[tuple[str, str, str, dict[str, Any]]] = []
        self.raise_on_send = False
        self.raise_on_revise = False
        self.raise_on_guard = False

    def send(self, message: HubMessage) -> str | None:
        if self.raise_on_send:
            raise RuntimeError("send boom")
        if self.fail_send:
            return None
        self.sent.append(message)
        return message.id

    def revise(
        self,
        room: str,
        message_id: str,
        *,
        kind: Literal["update", "status"],
        text: str | None = None,
        status: Status | None = None,
    ) -> bool:
        if self.raise_on_revise:
            raise RuntimeError("revise boom")
        if self.fail_revise:
            return False
        self.revise_calls.append((room, message_id, kind, {"text": text, "status": status}))
        return True

    def poll(
        self,
        room: str,
        after: str | None,
        *,
        limit: int = 100,
    ) -> tuple[list[HubMessage], str | None] | None:
        return [], None

    def guard_context(
        self,
        room: str,
        thread: str | None,
    ) -> tuple[list[Mapping[str, Any]], int] | None:
        self.guard_calls.append((room, thread))
        if self.raise_on_guard:
            raise RuntimeError("guard boom")
        if self.fail_guard:
            return None
        return self.thread_rows, self.room_today_count


def test_satisfies_media_client(tmp_path: Path) -> None:
    transport = FakeTransport()
    client = HubClient(_config(tmp_path), persona="persona-x", transport=transport)
    assert isinstance(client, MediaClient)


def test_post_silent_extra_does_not_fail(tmp_path: Path) -> None:
    """Issue #8287 AC9."""
    transport = FakeTransport()
    client = HubClient(_config(tmp_path), persona="persona-x", transport=transport)
    message_id = client.post("hi", "hub.r1", extra={"silent": True})
    assert message_id is not None
    assert client.last_error != "input"


def test_post_envelope_and_guard_context(tmp_path: Path) -> None:
    transport = FakeTransport()
    client = HubClient(_config(tmp_path), persona="persona-x", transport=transport)
    message_id = client.post(
        "hi",
        "hub.r1",
        None,
        extra={"to": {"host": "host-b", "persona": "persona-y"}, "hop": 1},
    )
    assert message_id is not None
    assert message_id.startswith("hub.r1:")
    uuid.UUID(message_id.split(":", 1)[1])
    assert transport.guard_calls == [("r1", None)]
    assert len(transport.sent) == 1
    msg = transport.sent[0]
    assert msg.room == "r1"
    assert msg.to == HubAddress("host-b", "persona-y")
    assert msg.hop == 1
    assert msg.ts is None


def test_post_reuses_pending_id_on_send_retry(tmp_path: Path) -> None:
    transport = FakeTransport()
    transport.fail_send = True
    client = HubClient(_config(tmp_path), persona=None, transport=transport)
    assert client.post("hi", "hub.r1") is None
    transport.fail_send = False
    message_id = client.post("hi", "hub.r1")
    assert message_id is not None
    assert len(transport.sent) == 1
    assert message_id == f"hub.r1:{transport.sent[0].id}"


def test_outbound_filter_blocks_send(tmp_path: Path) -> None:
    transport = FakeTransport()

    def block(_text: str) -> str | None:
        return None

    config = _config(tmp_path, outbound_filter=block)
    client = HubClient(config, persona=None, transport=transport)
    assert client.post("hi", "hub.r1") is None
    assert transport.sent == []
    assert transport.guard_calls == []


def test_guard_rejection_skips_send(tmp_path: Path) -> None:
    transport = FakeTransport()
    transport.room_today_count = 9999
    client = HubClient(_config(tmp_path), persona="bot", transport=transport)
    assert client.post("hi", "hub.r1") is None
    assert transport.sent == []


def test_guard_context_failure_skips_send(tmp_path: Path) -> None:
    transport = FakeTransport()
    transport.fail_guard = True
    client = HubClient(_config(tmp_path), persona=None, transport=transport)
    assert client.post("hi", "hub.r1") is None
    assert transport.sent == []


def test_update_and_set_status_known_id(tmp_path: Path) -> None:
    transport = FakeTransport()
    client = HubClient(_config(tmp_path), persona=None, transport=transport)
    message_id = client.post("v1", "hub.r1")
    assert message_id is not None
    assert client.update(message_id, "v2") is True
    assert client.set_status(message_id, Status.DONE) is True
    _, native_id = message_id.split(":", 1)
    assert transport.revise_calls[0][:3] == ("r1", native_id, "update")
    assert transport.revise_calls[1][:3] == ("r1", native_id, "status")


def test_unknown_id_revise_is_false(tmp_path: Path) -> None:
    transport = FakeTransport()
    client = HubClient(_config(tmp_path), persona=None, transport=transport)
    assert client.update("missing", "x") is False
    assert client.set_status("missing", Status.WORKING) is False


def test_transport_exceptions_are_swallowed(tmp_path: Path) -> None:
    transport = FakeTransport()
    client = HubClient(_config(tmp_path), persona=None, transport=transport)
    message_id = client.post("v1", "hub.r1")
    assert message_id is not None
    transport.raise_on_send = True
    assert client.post("v2", "hub.r1") is None
    transport.raise_on_revise = True
    assert client.update(message_id, "v3") is False
    assert client.set_status(message_id, Status.FAILED) is False


def test_guard_and_filter_exceptions_are_swallowed(tmp_path: Path) -> None:
    transport = FakeTransport()
    transport.raise_on_guard = True
    client = HubClient(_config(tmp_path), persona=None, transport=transport)
    assert client.post("v1", "hub.r1") is None
    assert transport.sent == []

    def broken_filter(_text: str) -> str | None:
        raise RuntimeError("filter boom")

    filtered_client = HubClient(
        _config(tmp_path, outbound_filter=broken_filter),
        persona=None,
        transport=FakeTransport(),
    )
    assert filtered_client.post("v2", "hub.r1") is None


@pytest.mark.parametrize("timeout_sec", [0, -1, float("inf"), float("nan")])
def test_transport_rejects_non_finite_or_non_positive_timeout(tmp_path: Path, timeout_sec: float) -> None:
    with pytest.raises(ValueError, match="positive finite"):
        UrllibTransport(_config(tmp_path), timeout_sec=timeout_sec)


def test_upload_and_react_unsupported(tmp_path: Path) -> None:
    client = HubClient(_config(tmp_path), persona=None, transport=FakeTransport())
    assert client.upload("x", "hub.r1") is False
    assert client.react("id", "thumbsup") is False


def test_post_carries_display(tmp_path: Path) -> None:
    from mltgnt.interfaces.hub import HubDisplay

    display = HubDisplay(name="Staff A", icon_url="https://example.com/a.png")
    transport = FakeTransport()
    client = HubClient(_config(tmp_path), persona="persona-x", transport=transport, display=display)
    assert client.post("hi", "hub.r1") is not None
    msg = transport.sent[0]
    assert msg.display == display
    assert msg.to_post_body()["display"] == {"name": "Staff A", "icon_url": "https://example.com/a.png"}

    bare = FakeTransport()
    HubClient(_config(tmp_path), persona="persona-x", transport=bare).post("hi", "hub.r1")
    assert bare.sent[0].display is None
    assert "display" not in bare.sent[0].to_post_body()


def _hub_message_for_transport() -> HubMessage:
    return HubMessage(
        id="m1",
        ts=None,
        room="r1",
        thread=None,
        sender=HubAddress("host-a", None),
        to=None,
        text="hi",
        attachments=(),
        hop=0,
        origin_id=None,
        kind="message",
        status=None,
    )


@pytest.mark.parametrize(
    ("response_body", "expected_reason"),
    [
        ({"detail": {"reason": "too_fast"}}, "http:409:too_fast"),
        ({"detail": "id_conflict"}, "http:409:id_conflict"),
    ],
)
def test_urllib_transport_extracts_http_error_reason(
    tmp_path: Path,
    response_body: dict[str, object],
    expected_reason: str,
) -> None:
    """Issue #6030."""
    payload = json.dumps(response_body).encode()
    http_error = urllib.error.HTTPError(
        url="http://127.0.0.1:8790/rooms/r1/messages",
        code=409,
        msg="Conflict",
        hdrs=None,
        fp=BytesIO(payload),
    )
    transport = UrllibTransport(_config(tmp_path), environ={"HUB_TOKEN": "secret"})
    with patch("urllib.request.urlopen", side_effect=http_error):
        assert transport.send(_hub_message_for_transport()) is None
    assert transport.last_error == expected_reason


@pytest.mark.parametrize(
    ("setup", "expected"),
    [
        ("bad_space", "room"),
        ("bad_extra", "input"),
        ("filter_block", "filter"),
        ("filter_exception", "filter"),
        ("guard_reject", "guard:room_daily_limit"),
        ("send_fail", "transport"),
        ("send_http", "http:409:too_fast"),
    ],
)
def test_post_last_error_categories_and_success_reset(
    tmp_path: Path,
    setup: str,
    expected: str,
) -> None:
    """Issue #6030."""
    transport = FakeTransport()
    config_kwargs: dict[str, object] = {}
    if setup == "filter_block":

        def block(_text: str) -> str | None:
            return None

        config_kwargs["outbound_filter"] = block
    if setup == "filter_exception":

        def broken(_text: str) -> str | None:
            raise RuntimeError("filter boom")

        config_kwargs["outbound_filter"] = broken
    if setup == "guard_reject":
        transport.room_today_count = 9999
    if setup == "send_fail":
        transport.fail_send = True
    if setup == "send_http":
        transport.last_error = "http:409:too_fast"
        transport.fail_send = True

    client = HubClient(_config(tmp_path, **config_kwargs), persona="bot", transport=transport)
    if setup == "bad_space":
        assert client.post("hi", "unknown.r1") is None
    elif setup == "bad_extra":
        assert client.post("hi", "hub.r1", extra={"unexpected": 1}) is None
    else:
        assert client.post("hi", "hub.r1") is None
    assert client.last_error == expected
    if setup in ("bad_space", "bad_extra", "guard_reject", "send_fail", "send_http"):
        transport.fail_send = False
        transport.room_today_count = 0
        transport.last_error = None
        assert client.post("ok", "hub.r1") is not None
        assert client.last_error is None


@pytest.mark.parametrize("method", ["update", "set_status"])
def test_revise_last_error_and_success_reset(tmp_path: Path, method: str) -> None:
    """Issue #6030."""
    transport = FakeTransport()
    client = HubClient(_config(tmp_path), persona=None, transport=transport)
    message_id = client.post("v1", "hub.r1")
    assert message_id is not None
    assert client.update("missing", "x") is False
    assert client.last_error == "unknown_message"
    transport.fail_revise = True
    transport.last_error = "http:404:unknown_message"
    if method == "update":
        assert client.update(message_id, "v2") is False
    else:
        assert client.set_status(message_id, Status.WORKING) is False
    assert client.last_error == "http:404:unknown_message"
    transport.fail_revise = False
    transport.last_error = None
    if method == "update":
        assert client.update(message_id, "v3") is True
    else:
        assert client.set_status(message_id, Status.DONE) is True
    assert client.last_error is None


def test_set_status_on_post_id_from_fresh_client(tmp_path: Path) -> None:
    """Issue #9899 AC3."""
    transport = FakeTransport()
    poster = HubClient(_config(tmp_path), persona="poster", transport=transport)
    message_id = poster.post("v1", "hub.r1")
    assert message_id is not None
    other = HubClient(_config(tmp_path), persona="other", transport=transport)
    assert other.set_status(message_id, Status.DONE) is True
    _, native_id = message_id.split(":", 1)
    assert transport.revise_calls[-1][:3] == ("r1", native_id, "status")


def test_patch_403_logs_debug_not_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Issue #9899 AC10."""
    payload = json.dumps({"detail": {"reason": "forbidden"}}).encode()
    http_error = urllib.error.HTTPError(
        url="http://127.0.0.1:8790/rooms/r1/messages/m1",
        code=403,
        msg="Forbidden",
        hdrs=None,
        fp=BytesIO(payload),
    )
    transport = UrllibTransport(_config(tmp_path), environ={"HUB_TOKEN": "secret"})
    caplog.set_level(logging.DEBUG)
    with patch("urllib.request.urlopen", side_effect=http_error):
        assert transport.revise("r1", "m1", kind="status", status=Status.DONE) is False
    assert transport.last_error.startswith("http:403:")
    assert [r for r in caplog.records if r.levelname == "DEBUG" and "HTTP 403" in r.getMessage()]
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_poll_without_reset_or_missed_does_not_warn(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Issue #9946 AC5."""
    transport = UrllibTransport(_config(tmp_path), environ={"HUB_TOKEN": "secret"})
    payload = {"messages": [], "cursor": None}
    with patch.object(
        transport,
        "_request",
        return_value=(200, payload),
    ):
        caplog.set_level(logging.WARNING)
        result = transport.poll("r1", None)
    assert result == ([], None)
    assert not [r for r in caplog.records if "reset" in r.getMessage() or "missed" in r.getMessage()]


def test_bare_native_id_is_rejected_without_sending(tmp_path: Path) -> None:
    """Issue #9899 AC5 (hub)."""
    transport = FakeTransport()
    client = HubClient(_config(tmp_path), persona=None, transport=transport)
    bare = "1796695836.207919"
    assert client.update(bare, "x") is False
    assert client.set_status(bare, Status.WORKING) is False
    assert client.react(bare, "bulb") is False
    assert client.last_error == "unknown_message"
    assert transport.sent == []
    assert transport.revise_calls == []

"""Behaviour tests for the hub envelope types and HubClient (fake transport only)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from mltgnt.exceptions import HubMessageError
from mltgnt.interfaces import id_map
from mltgnt.interfaces.hub import (
    HubAddress,
    HubDisplay,
    HubMessage,
    HubRevision,
    HubTransport,
    parse_author,
    split_sender_prefix,
)
from mltgnt.interfaces.media import Status
from mltgnt.interfaces.turn import Attachment
from mltgnt.media.hub.client import HubClient
from mltgnt.media.hub.config import HubMediaConfig

NATIVE_ID = "native-1"


class RecordingTransport:
    """Fake HubTransport that records every call."""

    def __init__(self) -> None:
        self.sent: list[HubMessage] = []
        self.revisions: list[dict[str, Any]] = []
        self.guard_calls: list[tuple[str, str | None]] = []

    def send(self, message: HubMessage) -> str | None:
        self.sent.append(message)
        return NATIVE_ID

    def revise(self, room, message_id, *, kind, text=None, status=None) -> bool:
        self.revisions.append(
            {"room": room, "message_id": message_id, "kind": kind, "text": text, "status": status}
        )
        return True

    def poll(self, room, after, *, limit=100):
        return [], None

    def guard_context(self, room, thread):
        self.guard_calls.append((room, thread))
        return [], 0


@pytest.fixture
def config(tmp_path) -> HubMediaConfig:
    return HubMediaConfig(
        state_dir=tmp_path / "state",
        pending_dir=tmp_path / "pending",
        events_dir=tmp_path / "events",
        hub_url="http://hub.invalid",
        host_id="hostA",
        token_env="UNUSED_TOKEN_ENV",
        rooms=("lobby",),
    )


@pytest.fixture
def rec() -> RecordingTransport:
    return RecordingTransport()


@pytest.fixture
def client(config, rec) -> HubClient:
    return HubClient(config, persona="alice", transport=rec)


@pytest.fixture
def space(config) -> str:
    return f"{config.space_prefix}lobby"


def _message(**overrides: Any) -> HubMessage:
    base = HubMessage(
        id="m1",
        ts=None,
        room="lobby",
        thread="t1",
        sender=HubAddress("hostA", "alice"),
        to=HubAddress("hostB", "bob"),
        text="hello",
        attachments=(
            Attachment(name="a.txt", content_type="text/plain", uri="file:///a.txt"),
            Attachment(name="b.bin"),
        ),
        hop=2,
        origin_id="orig-1",
        kind="message",
        status=None,
        display=HubDisplay(name="Alice", icon_url="https://example.invalid/i.png"),
    )
    return replace(base, **overrides)


def _body(**overrides: Any) -> dict[str, Any]:
    body = _message().to_post_body()
    body.update(overrides)
    return body


# 1. envelope round trip


def test_post_body_round_trip():
    m = _message()
    assert HubMessage.from_post_body(m.to_post_body(), room=m.room) == m


def test_post_body_round_trip_minimal_human_sender():
    m = _message(
        thread=None,
        sender=HubAddress("hostA", None),
        to=None,
        attachments=(),
        hop=0,
        origin_id=None,
        display=None,
    )
    assert HubMessage.from_post_body(m.to_post_body(), room="lobby") == m


def test_post_body_drops_ts_and_status():
    m = _message(ts="2026-01-01T00:00:00Z", status="done")
    parsed = HubMessage.from_post_body(m.to_post_body(), room="lobby")
    assert parsed.ts is None
    assert parsed.status is None


def test_row_round_trip_with_ts_and_status():
    m = _message(ts="2026-01-01T00:00:00Z", status="done")
    assert HubMessage.from_row(m.to_row()) == m


def test_row_round_trip_minimal():
    m = _message(
        thread=None, to=None, attachments=(), origin_id=None, display=None, sender=HubAddress("hostA", None)
    )
    assert HubMessage.from_row(m.to_row()) == m


def test_row_carries_status():
    assert _message(status="working").to_row()["status"] == "working"


def test_from_row_uses_author_when_sender_missing():
    row = _message().to_row()
    del row["sender"]
    assert HubMessage.from_row(row).sender == HubAddress("hostA", "alice")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(kind="bogus"),
        lambda r: r.update(room=3),
        lambda r: r.update(room="../x"),
        lambda r: r.update(hop=-1),
        lambda r: r.update(message_id=""),
        lambda r: r.update(text=None),
        lambda r: r.update(thread_ts=5),
        lambda r: r.update(ts=5),
        lambda r: r.update(status=5),
        lambda r: r.update(origin_id=5),
        lambda r: r.update(sender="nope"),
        lambda r: r.update(files="nope"),
        lambda r: r.update(files=[{"uri": "x"}]),
        lambda r: r.update(files=["x"]),
    ],
)
def test_from_row_rejects_malformed(mutate):
    row = _message().to_row()
    mutate(row)
    with pytest.raises(ValueError):
        HubMessage.from_row(row)


def test_from_row_rejects_missing_author_and_sender():
    row = _message().to_row()
    del row["sender"]
    del row["author"]
    with pytest.raises(ValueError):
        HubMessage.from_row(row)


def test_to_row_rejects_bad_hop_kind_and_room():
    with pytest.raises(ValueError):
        _message(hop=-1).to_row()
    with pytest.raises(ValueError):
        _message(kind="bogus").to_row()
    with pytest.raises(ValueError):
        _message(room="../x").to_row()


@pytest.mark.parametrize("name", ["", "  ", "a\nb", "x" * 81])
def test_display_rejects_bad_name(name):
    with pytest.raises(ValueError):
        HubDisplay(name=name)


@pytest.mark.parametrize("url", ["ftp://x", "https://a b", "https://x/" + "a" * 2050])
def test_display_rejects_bad_icon_url(url):
    with pytest.raises(ValueError):
        HubDisplay(icon_url=url)


def test_display_mapping_round_trip_and_empty():
    d = HubDisplay(name="n", icon_url="http://x.invalid/i.png")
    assert HubDisplay.from_mapping(d.to_mapping()) == d
    assert HubDisplay.from_mapping(None) is None
    assert HubDisplay.from_mapping({}) is None
    with pytest.raises(ValueError):
        HubDisplay.from_mapping({"other": "x"})
    with pytest.raises(ValueError):
        HubDisplay.from_mapping("x")


# 2. POST body rejection


def test_post_body_rejects_missing_id():
    body = _body()
    del body["id"]
    with pytest.raises(ValueError):
        HubMessage.from_post_body(body, room="lobby")


def test_post_body_rejects_missing_sender():
    body = _body()
    del body["sender"]
    with pytest.raises(ValueError):
        HubMessage.from_post_body(body, room="lobby")


def test_post_body_rejects_room_mismatch():
    with pytest.raises(ValueError):
        HubMessage.from_post_body(_body(), room="other")


def test_post_body_rejects_unknown_top_level_key():
    with pytest.raises(ValueError):
        HubMessage.from_post_body(_body(surprise=1), room="lobby")


@pytest.mark.parametrize(
    "attachments",
    [
        ["not-a-dict"],
        [{"name": "a", "extra": "x"}],
        [{"name": 3}],
        [{"uri": "x"}],
        [{"name": "a", "content_type": 1}],
        [{"name": "a", "uri": 1}],
        "not-a-list",
    ],
)
def test_post_body_rejects_bad_attachments(attachments):
    with pytest.raises(ValueError):
        HubMessage.from_post_body(_body(attachments=attachments), room="lobby")


@pytest.mark.parametrize("persona", ["a/b", "a:b", "user", "a[b", ""])
def test_post_body_rejects_bad_persona(persona):
    with pytest.raises(ValueError):
        HubMessage.from_post_body(_body(sender={"host": "hostA", "persona": persona}), room="lobby")


@pytest.mark.parametrize(
    "overrides",
    [
        {"kind": "bogus"},
        {"text": 3},
        {"text": ""},
        {"hop": -1},
        {"hop": "1"},
        {"thread": 3},
        {"status": 3},
        {"origin_id": 3},
        {"sender": "x"},
        {"sender": {"host": "hostA", "extra": 1}},
        {"sender": {"host": 3}},
        {"sender": {"host": "hostA", "persona": 3}},
        {"to": {"host": "hostB", "x": 1}},
    ],
)
def test_post_body_rejects_bad_fields(overrides):
    with pytest.raises(ValueError):
        HubMessage.from_post_body(_body(**overrides), room="lobby")


def test_post_body_allows_empty_text_for_status_kind():
    m = HubMessage.from_post_body(_body(kind="status", text="", status="done"), room="lobby")
    assert m.kind == "status"
    assert m.status == "done"


# 3. revisions


def test_revision_update_round_trip():
    r = HubRevision(kind="update", text="new")
    assert HubRevision.from_patch_body(r.to_patch_body()) == r


def test_revision_status_round_trip():
    r = HubRevision(kind="status", status=Status.DONE)
    assert HubRevision.from_patch_body(r.to_patch_body()) == r


def test_revision_to_patch_body_rejects_incomplete():
    with pytest.raises(ValueError):
        HubRevision(kind="update").to_patch_body()
    with pytest.raises(ValueError):
        HubRevision(kind="status").to_patch_body()
    with pytest.raises(ValueError):
        HubRevision(kind="status", status="nope").to_patch_body()  # type: ignore[arg-type]


def test_revision_rejects_unknown_kind_and_status_at_construction():
    with pytest.raises(HubMessageError) as k:
        HubRevision(kind="bogus")  # type: ignore[arg-type]
    assert "status, update" in k.value.hint
    with pytest.raises(HubMessageError) as s:
        HubRevision(kind="status", status="bogus")  # type: ignore[arg-type]
    assert "done" in s.value.hint


@pytest.mark.parametrize(
    "body",
    [
        {"kind": "other"},
        {"kind": "update"},
        {"kind": "update", "text": ""},
        {"kind": "status"},
        {"kind": "status", "status": "nope"},
        {"kind": "update", "text": "x", "extra": 1},
    ],
)
def test_revision_from_patch_body_rejects_malformed(body):
    with pytest.raises(ValueError):
        HubRevision.from_patch_body(body)


# 4. author parsing


def test_parse_author_persona_and_human():
    assert parse_author("hostA/alice") == HubAddress("hostA", "alice")
    assert parse_author("hostA/user").persona is None


@pytest.mark.parametrize("author", ["hostA", "../x/alice", "hostA/a[b", "hostA/a:b", "hostA/"])
def test_parse_author_rejects_invalid(author):
    with pytest.raises(ValueError):
        parse_author(author)


def test_split_sender_prefix_valid():
    assert split_sender_prefix("[hostA/alice] hi") == (HubAddress("hostA", "alice"), "hi")
    assert split_sender_prefix("[hostA/user] hi") == (HubAddress("hostA", None), "hi")


@pytest.mark.parametrize("text", ["hostA/alice] hi", "[hostA/alice]hi", "[nope] hi", "[../x/alice] hi", ""])
def test_split_sender_prefix_returns_none_for_malformed(text):
    assert split_sender_prefix(text) is None


# 5. post routing


def test_post_returns_message_id_and_sends_envelope(client, rec, space):
    mid = client.post("hi", space)
    assert mid == id_map.to_message_id(space, NATIVE_ID)
    assert client.last_error is None
    assert len(rec.sent) == 1
    sent = rec.sent[0]
    assert sent.room == "lobby"
    assert sent.sender == HubAddress("hostA", "alice")
    assert sent.kind == "message"
    assert sent.text == "hi"
    assert rec.guard_calls == [("lobby", None)]


def test_post_passes_thread_and_display(config, rec, space):
    display = HubDisplay(name="Alice")
    c = HubClient(config, persona="alice", transport=rec, display=display)
    assert c.post("hi", space, "thr") is not None
    assert rec.sent[0].thread == "thr"
    assert rec.sent[0].display == display
    assert rec.guard_calls == [("lobby", "thr")]


def test_post_extra_values_reach_sent_message(client, rec, space):
    extra = {"to": {"host": "hostB", "persona": "bob"}, "hop": 3, "origin_id": "o-1"}
    assert client.post("hi", space, extra=extra) is not None
    sent = rec.sent[0]
    assert sent.to == HubAddress("hostB", "bob")
    assert sent.hop == 3
    assert sent.origin_id == "o-1"


def test_post_outside_prefix_or_rooms_is_rejected(client, rec, config):
    for bad in ("other.lobby", f"{config.space_prefix}elsewhere"):
        assert client.post("hi", bad) is None
        assert client.last_error == "room"
    assert rec.sent == []


def test_post_applies_outbound_filter(tmp_path, rec, space):
    cfg = HubMediaConfig(
        state_dir=tmp_path / "state",
        pending_dir=tmp_path / "pending",
        events_dir=tmp_path / "events",
        hub_url="http://hub.invalid",
        host_id="hostA",
        token_env="UNUSED_TOKEN_ENV",
        rooms=("lobby",),
        outbound_filter=lambda t: t.upper(),
    )
    HubClient(cfg, persona="alice", transport=rec).post("hi", space)
    assert rec.sent[0].text == "HI"


def test_post_outbound_filter_drop_or_failure(tmp_path, rec, space):
    def make(fn):
        cfg = HubMediaConfig(
            state_dir=tmp_path / "state",
            pending_dir=tmp_path / "pending",
            events_dir=tmp_path / "events",
            hub_url="http://hub.invalid",
            host_id="hostA",
            token_env="UNUSED_TOKEN_ENV",
            rooms=("lobby",),
            outbound_filter=fn,
        )
        return HubClient(cfg, persona="alice", transport=rec)

    dropped = make(lambda t: None)
    assert dropped.post("hi", space) is None
    assert dropped.last_error == "filter"

    def boom(_t):
        raise RuntimeError("x")

    failing = make(boom)
    assert failing.post("hi", space) is None
    assert failing.last_error == "filter"
    assert rec.sent == []


def test_post_transport_failures_set_last_error(config, space):
    class NoGuard(RecordingTransport):
        def guard_context(self, room, thread):
            return None

    class Raising(RecordingTransport):
        def send(self, message):
            raise RuntimeError("down")

    class NoId(RecordingTransport):
        last_error = "http:500:x"

        def send(self, message):
            return None

    c = HubClient(config, persona="alice", transport=NoGuard())
    assert c.post("hi", space) is None
    assert c.last_error == "transport"

    c = HubClient(config, persona="alice", transport=Raising())
    assert c.post("hi", space) is None
    assert c.last_error == "transport"

    c = HubClient(config, persona="alice", transport=NoId())
    assert c.post("hi", space) is None
    assert c.last_error == "http:500:x"


def test_post_guard_rejection_sends_nothing(config, space):
    class Flooded(RecordingTransport):
        def guard_context(self, room, thread):
            return [], 10**9

    t = Flooded()
    c = HubClient(config, persona="alice", transport=t)
    assert c.post("hi", space) is None
    assert c.last_error is not None and c.last_error.startswith("guard:")
    assert t.sent == []


def test_post_retry_reuses_message_id_until_success(config, space):
    class FlakyOnce(RecordingTransport):
        def send(self, message):
            super().send(message)
            return None if len(self.sent) == 1 else NATIVE_ID

    t = FlakyOnce()
    c = HubClient(config, persona="alice", transport=t)
    assert c.post("hi", space) is None
    assert c.post("hi", space) is not None
    assert t.sent[0].id == t.sent[1].id
    assert c.post("again", space) is not None
    assert t.sent[2].id != t.sent[0].id


def test_recording_transport_satisfies_protocol(rec):
    assert isinstance(rec, HubTransport)


def test_upload_and_react_are_unsupported(client, space):
    assert client.upload("/x", space) is False
    assert client.react("m", "+1") is False


# 6. update and status


def test_update_and_set_status_reach_transport(client, rec, space):
    mid = client.post("hi", space)
    assert mid is not None
    assert client.update(mid, "new") is True
    assert client.set_status(mid, Status.DONE) is True
    assert rec.revisions == [
        {"room": "lobby", "message_id": NATIVE_ID, "kind": "update", "text": "new", "status": None},
        {"room": "lobby", "message_id": NATIVE_ID, "kind": "status", "text": None, "status": Status.DONE},
    ]


def test_revise_unknown_message_ids(client, rec, config):
    ids = [
        "no-colon",
        id_map.to_message_id("other.lobby", NATIVE_ID),
        id_map.to_message_id(f"{config.space_prefix}elsewhere", NATIVE_ID),
    ]
    for mid in ids:
        assert client.update(mid, "x") is False
        assert client.last_error == "unknown_message"
        assert client.set_status(mid, Status.DONE) is False
        assert client.last_error == "unknown_message"
    assert rec.revisions == []


def test_revise_failures_surface_transport_error(config, space):
    class Rejecting(RecordingTransport):
        last_error = "http:403:forbidden"

        def revise(self, *a, **k):
            return False

    class Raising(RecordingTransport):
        def revise(self, *a, **k):
            raise RuntimeError("down")

    mid = id_map.to_message_id(space, NATIVE_ID)
    c = HubClient(config, persona="alice", transport=Rejecting())
    assert c.update(mid, "x") is False
    assert c.last_error == "http:403:forbidden"
    assert c.set_status(mid, Status.DONE) is False
    assert c.last_error == "http:403:forbidden"

    c = HubClient(config, persona="alice", transport=Raising())
    assert c.update(mid, "x") is False
    assert c.last_error == "transport"
    assert c.set_status(mid, Status.DONE) is False
    assert c.last_error == "transport"


# 7. malformed extra


@pytest.mark.parametrize(
    "extra",
    [
        {"unknown": 1},
        {"hop": -1},
        {"hop": "1"},
        {"to": "x"},
        {"to": {"host": 3}},
        {"to": {"host": "hostB", "persona": 3}},
        {"origin_id": 3},
    ],
)
def test_post_rejects_malformed_extra(client, rec, space, extra):
    assert client.post("hi", space, extra=extra) is None
    assert client.last_error == "input"
    assert rec.sent == []
    assert rec.guard_calls == []


def test_post_guard_context_exception_sets_transport_error(config, space):
    class Raising(RecordingTransport):
        def guard_context(self, room, thread):
            raise RuntimeError("down")

    t = Raising()
    c = HubClient(config, persona="alice", transport=t)
    assert c.post("hi", space) is None
    assert c.last_error == "transport"
    assert t.sent == []


def test_lost_response_then_different_text_uses_new_id(config, space):
    class LostFirst(RecordingTransport):
        def send(self, message):
            super().send(message)
            return None if len(self.sent) == 1 else NATIVE_ID

    t = LostFirst()
    c = HubClient(config, persona="alice", transport=t)
    assert c.post("first", space) is None
    assert c.post("second", space) is not None
    assert t.sent[0].id != t.sent[1].id


def test_same_text_after_success_is_new_id(config, space, rec):
    c = HubClient(config, persona="alice", transport=rec)
    assert c.post("hi", space) is not None
    assert c.post("hi", space) is not None
    assert rec.sent[0].id != rec.sent[1].id


def test_failed_message_reuses_id_after_other_post_succeeded(config, space):
    class LostFirst(RecordingTransport):
        def send(self, message):
            super().send(message)
            return None if len(self.sent) == 1 else NATIVE_ID

    t = LostFirst()
    c = HubClient(config, persona="alice", transport=t)
    assert c.post("a", space) is None
    assert c.post("b", space) is not None
    assert c.post("a", space) is not None
    assert t.sent[2].id == t.sent[0].id


def test_pending_ids_are_capped(config, space):
    from mltgnt.media.hub.client import _PENDING_ID_CAP

    class AlwaysLost(RecordingTransport):
        def send(self, message):
            super().send(message)
            return None

    c = HubClient(config, persona="alice", transport=AlwaysLost())
    for i in range(_PENDING_ID_CAP + 5):
        assert c.post(f"m{i}", space) is None
    assert len(c._pending_ids) == _PENDING_ID_CAP

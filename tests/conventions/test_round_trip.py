"""Round trips on real files: memory, scheduler state."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.interfaces import id_map
from mltgnt.interfaces.hub import (
    HubAddress,
    HubDisplay,
    HubMessage,
    HubRevision,
    format_author,
    format_sender_prefix,
    parse_author,
    split_sender_prefix,
)
from mltgnt.interfaces.media import Status
from mltgnt.interfaces.turn import Attachment
from mltgnt.scheduler.state import SchedulePaths
from mltgnt.skill.models import MatchKind, make_rationale, rationale_kind
from mltgnt.skill.signals import format_status_line, split_status_lines


@pytest.mark.parametrize(
    ("space", "native_id"),
    [
        ("C0123", "1796695836.207919"),
        ("hub.ops", "00d2a2b9-f930-47a8"),
        ("matrix.ops", "$abc:example.org"),
        ("web", "0f1e"),
    ],
    ids=["slack", "hub", "matrix", "webchat"],
)
def test_message_id_round_trip(space: str, native_id: str) -> None:
    """Issue #9899 AC1."""
    mid = id_map.to_message_id(space, native_id)
    assert id_map.resolve_message_id(mid) == (space, native_id)


@pytest.mark.parametrize(
    "conversation_id",
    [
        "C0123:1796695836.207919",
        "hub.ops:00d2a2b9-f930-47a8",
        "a:b-c",
        "a-b:c",
        "s:x/y",
        "s:..",
    ],
    ids=[
        "slack",
        "hub-uuid",
        "colon-in-thread",
        "hyphen-in-space",
        "slash-in-thread",
        "dots-in-thread",
    ],
)
def test_storage_key_round_trips_conversation_id(conversation_id: str) -> None:
    """Issue #9898 AC2."""
    key = id_map.storage_key(conversation_id)
    assert id_map.conversation_id_from_storage_key(key) == conversation_id
    assert "/" not in key
    assert not key.startswith(".")


def test_storage_key_round_trip_produces_distinct_keys() -> None:
    """Issue #9898 AC2."""
    ids = [
        "C0123:1796695836.207919",
        "hub.ops:00d2a2b9-f930-47a8",
        "a:b-c",
        "a-b:c",
        "s:x/y",
        "s:..",
    ]
    keys = [id_map.storage_key(cid) for cid in ids]
    assert len(set(keys)) == len(keys)


@pytest.mark.parametrize(
    "dt",
    [
        datetime(2026, 9, 25, 12, 30, 15),
        datetime(2026, 9, 25, 12, 30, 15, tzinfo=timezone(timedelta(hours=9))),
    ],
    ids=["naive", "aware"],
)
def test_interval_last_fired_round_trip(tmp_path: Path, dt: datetime) -> None:
    paths = SchedulePaths(tmp_path)
    paths.write_interval_last_fired("job-a", dt)
    loaded = paths.load_all_interval_last_fired()
    assert loaded == {"job-a": dt}
    assert loaded["job-a"].tzinfo == dt.tzinfo


@pytest.mark.parametrize("word", ["ACCEPTED", "ALREADY_APPLIED", "SKIPPED"])
def test_format_status_line_round_trips_through_split_status_lines(word: str) -> None:
    """Issue #9900 AC1."""
    body = "body"
    split = split_status_lines(f"{body}\n{format_status_line(word)}", [word])
    assert split.status == word
    assert split.body == body


@pytest.mark.parametrize("invalid", ["", "not a name", "A\nB"])
def test_format_status_line_rejects_invalid_words(invalid: str) -> None:
    """Issue #9900 AC1."""
    with pytest.raises(ValueError):
        format_status_line(invalid)


def test_rationale_kind_round_trips_make_rationale() -> None:
    """Issue #9900 AC4."""
    for kind in MatchKind:
        if kind is MatchKind.NONE:
            continue
        assert rationale_kind(make_rationale(kind, "x:y")) == kind
    assert make_rationale(MatchKind.NONE) == "none"
    assert rationale_kind("none") == MatchKind.NONE
    assert rationale_kind("foo:bar") is None
    assert rationale_kind("literal") is None


def _hub_message(**overrides: object) -> HubMessage:
    defaults: dict[str, object] = {
        "id": "m-1",
        "ts": None,
        "room": "lobby",
        "thread": None,
        "sender": HubAddress("host-a", None),
        "to": None,
        "text": "hello",
        "attachments": (),
        "hop": 0,
        "origin_id": None,
        "kind": "message",
        "status": None,
        "display": None,
    }
    defaults.update(overrides)
    return HubMessage(**defaults)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "message",
    [
        _hub_message(),
        _hub_message(thread="t-1"),
        _hub_message(to=HubAddress("host-b", None)),
        _hub_message(to=HubAddress("host-b", "persona-y")),
        _hub_message(
            attachments=(
                Attachment(name="a.png", content_type="image/png", uri="file:///a.png"),
                Attachment(name="b.txt"),
            )
        ),
        _hub_message(display=HubDisplay(name="Staff A")),
        _hub_message(display=HubDisplay(name="Staff A", icon_url="https://example.com/a.png")),
        _hub_message(origin_id="o-1"),
    ],
    ids=[
        "minimal",
        "thread",
        "to-host",
        "to-persona",
        "attachments",
        "display-name",
        "display-icon",
        "origin",
    ],
)
def test_hub_post_body_round_trip(message: HubMessage) -> None:
    """Issue #9945 AC5."""
    assert HubMessage.from_post_body(message.to_post_body(), room=message.room) == message


@pytest.mark.parametrize(
    ("revision", "body"),
    [
        (HubRevision(kind="update", text="revised"), {"kind": "update", "text": "revised"}),
        (HubRevision(kind="status", status=Status.DONE), {"kind": "status", "status": "done"}),
    ],
    ids=["update", "status"],
)
def test_hub_patch_body_round_trip(revision: HubRevision, body: dict[str, str]) -> None:
    """Issue #9945 AC5."""
    assert revision.to_patch_body() == body
    assert HubRevision.from_patch_body(body) == revision


@pytest.mark.parametrize(
    "address",
    [
        HubAddress("host-a", "persona-x"),
        HubAddress("host-a", None),
    ],
    ids=["persona", "human"],
)
@pytest.mark.parametrize(
    "body",
    [
        "hello",
        "",
        "[host-b/persona-y] quoted",
        "line1\nline2",
        " x] y",
    ],
    ids=["plain", "empty", "bracket", "newline", "space-and-bracket"],
)
def test_hub_sender_prefix_round_trip(address: HubAddress, body: str) -> None:
    """Issue #9954 AC2."""
    assert parse_author(format_author(address)) == address
    assert split_sender_prefix(format_sender_prefix(address) + body) == (address, body)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello",
        "[note] hello",
        "[host-a/persona-x]hello",
        "x [host-a/persona-x] y",
        "[a b/p] hello",
    ],
)
def test_split_sender_prefix_returns_none_without_prefix(text: str) -> None:
    """Issue #9954 AC3."""
    assert split_sender_prefix(text) is None

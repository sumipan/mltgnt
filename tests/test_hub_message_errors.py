from __future__ import annotations

import pytest

from mltgnt import exceptions
from mltgnt.exceptions import HubMessageError, MltgntError
from mltgnt.interfaces.hub import (
    HubAddress,
    HubDisplay,
    HubMessage,
    HubRevision,
    parse_author,
    validate_identifier,
)



def _msg(kind: str = "message", hop: int = 0) -> HubMessage:
    return HubMessage(
        id="m1",
        ts=None,
        room="r1",
        sender=HubAddress("h", "p"),
        to=None,
        text="hi",
        thread=None,
        kind=kind,
        hop=hop,
        attachments=(),
        origin_id=None,
        status=None,
    )


CASES = [
    ("identifier", lambda: validate_identifier("a b", field="room"), "invalid room: 'a b'"),
    ("author", lambda: parse_author("hostonly"), "invalid author: 'hostonly'"),
    ("address", lambda: HubAddress("h", "a/b"), "invalid persona: 'a/b'"),
    ("display", lambda: HubDisplay(name="  "), "invalid display name: '  '"),
    ("display_map", lambda: HubDisplay.from_mapping({"x": 1}), "invalid display mapping: {'x': 1}"),
    ("to_row", lambda: _msg(kind="bogus").to_row(), "unknown kind: 'bogus'"),
    (
        "post_body",
        lambda: HubMessage.from_post_body(
            {"id": "m", "room": "r", "sender": {"host": "h"}, "text": ""}, room="r"
        ),
        "text must not be empty",
    ),
    ("from_row", lambda: HubMessage.from_row({"kind": "message"}), "invalid room: None"),
    ("to_patch", lambda: HubRevision(kind="update").to_patch_body(), "text is required for update"),
    (
        "from_patch",
        lambda: HubRevision.from_patch_body({"kind": "x"}),
        "kind must be update or status",
    ),
]


@pytest.mark.parametrize("fn,message", [(c[1], c[2]) for c in CASES], ids=[c[0] for c in CASES])
def test_hub_errors_are_typed(fn, message):
    with pytest.raises(HubMessageError) as ei:
        fn()
    exc = ei.value
    assert type(exc) is HubMessageError
    assert isinstance(exc, MltgntError) and isinstance(exc, ValueError)
    assert exc.code == "HUB_MESSAGE_INVALID"
    assert exc.hint
    assert str(exc) == message


def test_from_row_is_both_types():
    with pytest.raises(MltgntError):
        HubMessage.from_row({"kind": "message"})
    with pytest.raises(ValueError):
        HubMessage.from_row({"kind": "message"})


def test_patch_status_keeps_cause():
    with pytest.raises(HubMessageError) as ei:
        HubRevision.from_patch_body({"kind": "status", "status": "nope"})
    assert ei.value.__cause__ is not None


def test_exported():
    assert "HubMessageError" in exceptions.__all__
    assert HubMessageError.code == "HUB_MESSAGE_INVALID"

"""mltgnt.interfaces.id_map (#8540, #9898)."""

from __future__ import annotations

import pytest

from mltgnt.interfaces import id_map


@pytest.mark.parametrize(
    ("space", "thread"),
    [("C123", "1700000000.000100"), ("room", "t:with:colons"), ("s", "1")],
)
def test_round_trip(space: str, thread: str) -> None:
    assert id_map.resolve(id_map.to_conversation_id(space, thread)) == (space, thread)


@pytest.mark.parametrize("bad", ["", "nosep", ":1", "C1:"])
def test_resolve_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValueError):
        id_map.resolve(bad)


@pytest.mark.parametrize(
    ("space", "thread"),
    [
        ("a:b", "t"),
        ("", "t"),
        ("s", ""),
        ("bad:space", "t"),
    ],
)
def test_to_conversation_id_rejects_invalid_space_or_thread(space: str, thread: str) -> None:
    """Issue #9898 AC1."""
    with pytest.raises(ValueError):
        id_map.to_conversation_id(space, thread)


def test_storage_key_matches_slack_legacy_shape() -> None:
    """Issue #9898 AC3."""
    assert id_map.storage_key("C0123:1796695836.207919") == "C0123-1796695836.207919"


@pytest.mark.parametrize(
    "key",
    ["nodash", "a-b-c", "a-b%2dc", "-t"],
)
def test_conversation_id_from_storage_key_rejects_invalid(key: str) -> None:
    """Issue #9898 AC4."""
    with pytest.raises(ValueError):
        id_map.conversation_id_from_storage_key(key)


@pytest.mark.parametrize(
    ("space", "native_id"),
    [
        ("C0123", "1796695836.207919"),
        ("hub.ops", "00d2a2b9-f930-47a8"),
        ("matrix.ops", "$abc:example.org"),
        ("web", "0f1e"),
    ],
)
def test_message_id_round_trips(space: str, native_id: str) -> None:
    """Issue #9899 AC1."""
    assert id_map.resolve_message_id(id_map.to_message_id(space, native_id)) == (
        space,
        native_id,
    )


@pytest.mark.parametrize(
    ("space", "native_id"),
    [("a:b", "x"), ("", "x"), ("s", "")],
)
def test_to_message_id_rejects_invalid_space_or_native_id(space: str, native_id: str) -> None:
    """Issue #9899 AC1."""
    with pytest.raises(ValueError):
        id_map.to_message_id(space, native_id)


@pytest.mark.parametrize("bad", ["nosep", ":1", "C1:"])
def test_resolve_message_id_rejects_malformed(bad: str) -> None:
    """Issue #9899 AC1."""
    with pytest.raises(ValueError):
        id_map.resolve_message_id(bad)

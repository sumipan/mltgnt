"""MediaClient / Status / adapt_client contract (#4027)."""
from __future__ import annotations

import warnings

import pytest

from mltgnt.interfaces.media import MediaClient, Status, adapt_client


class FakeMedia:
    """In-memory MediaClient."""

    def __init__(self) -> None:
        self.posts: list[tuple[str, str, str | None]] = []
        self.reactions: list[tuple[str, str]] = []

    def post(
        self,
        text: str,
        space: str,
        thread: str | None = None,
        *,
        extra: dict[str, object] | None = None,
    ) -> str | None:
        self.posts.append((text, space, thread, extra))
        return "M1"

    def update(self, message_id: str, text: str) -> bool:
        return True

    def set_status(self, message_id: str, status: Status) -> bool:
        return True

    def upload(self, path: str, space: str, thread: str | None = None) -> bool:
        return False

    def react(self, message_id: str, name: str) -> bool:
        self.reactions.append((message_id, name))
        return True


def test_status_values() -> None:
    assert [s.name for s in Status] == ["RECEIVED", "WORKING", "DONE", "FAILED", "CANCELLED"]
    assert all(isinstance(s, str) for s in Status)
    assert Status("done") is Status.DONE


def test_fake_media_satisfies_protocol() -> None:
    assert isinstance(FakeMedia(), MediaClient)


def test_upload_default_returns_false() -> None:
    class Explicit(MediaClient):
        def post(self, text: str, space: str, thread: str | None = None) -> str | None:
            return None

        def update(self, message_id: str, text: str) -> bool:
            return False

        def set_status(self, message_id: str, status: Status) -> bool:
            return False

    assert Explicit().upload("a.txt", "S1") is False


def test_react_default_returns_false() -> None:
    class Explicit(MediaClient):
        def post(self, text: str, space: str, thread: str | None = None) -> str | None:
            return None

        def update(self, message_id: str, text: str) -> bool:
            return False

        def set_status(self, message_id: str, status: Status) -> bool:
            return False

    assert Explicit().react("M1", "bulb") is False


def test_turn_result_reaction_defaults_to_none() -> None:
    from mltgnt.interfaces.turn import TurnResult

    assert TurnResult(kind="reply", text="ok").reaction is None


def test_adapt_client_returns_media_client_as_is_without_warning() -> None:
    client = FakeMedia()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert adapt_client(client) is client


def test_adapt_client_rejects_unknown_object() -> None:
    with pytest.raises(TypeError):
        adapt_client(object())


def test_fake_media_accepts_extra_kwarg() -> None:
    client = FakeMedia()
    assert client.post("hi", "S1", extra={"username": "bot"}) == "M1"
    assert client.posts == [("hi", "S1", None, {"username": "bot"})]


def test_adapt_client_rejects_post_message_only_client() -> None:
    """Issue #8550 AC-2."""

    class PostMessageOnly:
        def post_message(
            self,
            text: str,
            channel: str,
            thread_ts: str | None = None,
            **kwargs: object,
        ) -> bool:
            return True

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError):
            adapt_client(PostMessageOnly())

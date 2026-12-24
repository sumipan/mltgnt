"""Per-room ``auto_reply`` for the hub subscriber and bridge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mltgnt.conversation import session_store, thread_queue
from mltgnt.interfaces.hub import HubAddress, HubMessage
from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.media._core.bridge import MediaBridge
from mltgnt.media._core.hooks import HookRegistry
from mltgnt.media._core.config import MediaConfig
from mltgnt.media.hub.config import HubMediaConfig
from mltgnt.media.hub.inbound import to_media_event
from mltgnt.media.hub.subscriber import HubSubscriber


class FakeTransport:
    def __init__(self, message: HubMessage) -> None:
        self._message = message

    def poll(self, room: str, after: str | None, *, limit: int = 100) -> Any:
        return [self._message], self._message.id


class FakeClient:
    def __init__(self) -> None:
        self.posts: list[tuple[tuple, dict]] = []

    def post(self, *args: Any, **kwargs: Any) -> str:
        self.posts.append((args, kwargs))
        return "posted-1"

    def __getattr__(self, name: str) -> Any:
        return lambda *a, **k: None


class FakeHandler:
    def __init__(self) -> None:
        self.calls: list[TurnInput] = []

    def handle(self, turn: TurnInput) -> TurnResult:
        self.calls.append(turn)
        return TurnResult(kind="reply", text="hi")


def _message(room: str) -> HubMessage:
    return HubMessage(
        id="m1",
        ts=None,
        room=room,
        thread=None,
        sender=HubAddress(host="other", persona=None),
        to=None,
        text="hello",
        attachments=(),
        hop=0,
        origin_id=None,
        kind="message",
        status=None,
    )


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rooms: tuple[Any, ...]):
    import mltgnt.conversation as conv
    from mltgnt.config import ConversationConfig
    from mltgnt.conversation import session_compact, thread_index, thread_persona_store

    for mod in (conv, thread_queue, session_store, thread_index, thread_persona_store, session_compact):
        monkeypatch.setattr(mod, "_active_config", None)
    monkeypatch.setattr(thread_persona_store, "_store_path_override", None)
    conv.configure(
        ConversationConfig(
            queue_dir=tmp_path / "queue",
            sessions_dir=tmp_path / "sessions",
            ledger_dir=tmp_path / "ledger",
            thread_index_dir=tmp_path / "thread_index",
            thread_persona_path=tmp_path / "thread_persona.jsonl",
        )
    )
    config = HubMediaConfig(
        state_dir=tmp_path / "state",
        pending_dir=tmp_path / "pending",
        events_dir=tmp_path / "events",
        hub_url="http://hub.example",
        host_id="me",
        token_env="HUB_TOKEN",
        rooms=rooms,
        cursor_dir=tmp_path / "cursors",
    )
    client = FakeClient()
    handler = FakeHandler()
    hooks = HookRegistry()
    seen: list[Any] = []

    @hooks.on_inbound
    def _hook(event: Any) -> bool:
        seen.append(event)
        return False

    bridge = MediaBridge(client, handler, config, hooks)
    message = _message("general")
    sub = HubSubscriber(config, bridge, transport=FakeTransport(message))
    return sub, seen, client, handler, to_media_event(message, space_prefix=config.space_prefix)


def test_quiet_room_runs_hook_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sub, seen, client, handler, event = _setup(
        tmp_path, monkeypatch, ({"name": "general", "auto_reply": False},)
    )
    assert sub._process_room("general") is True
    assert len(seen) == 1
    assert handler.calls == []
    assert client.posts == []
    assert session_store.load_turns(event.conversation_id) == []
    qdir = tmp_path / "queue"
    assert not qdir.exists() or not any(p for p in qdir.rglob("*.json") if p.name != ".conversation-format.json")


def test_plain_room_starts_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sub, seen, client, handler, _ = _setup(tmp_path, monkeypatch, ("general",))
    assert sub._process_room("general") is True
    assert len(seen) == 1
    assert len(handler.calls) == 1


def test_config_string_rooms_default_auto_reply() -> None:
    cfg = _cfg(("x", {"name": "y"}))
    assert cfg.rooms == ("x", "y")
    assert cfg.auto_reply("x") is True
    assert cfg.no_reply_rooms == frozenset()


def test_config_mapping_marks_no_reply() -> None:
    cfg = _cfg(("x", {"name": "y", "auto_reply": False}))
    assert cfg.no_reply_rooms == frozenset({"y"})
    assert cfg.auto_reply("y") is False
    assert cfg.auto_reply("x") is True


@pytest.mark.parametrize(
    "room",
    [
        {"name": "x", "bogus": 1},
        {"auto_reply": False},
        {"name": 3},
        {"name": "x", "auto_reply": "no"},
        42,
    ],
)
def test_config_invalid_room_raises(room: Any) -> None:
    with pytest.raises(ValueError):
        _cfg((room,))


def _cfg(rooms: tuple[Any, ...]) -> HubMediaConfig:
    p = Path("/nonexistent-unused")
    return HubMediaConfig(
        state_dir=p,
        pending_dir=p,
        events_dir=p,
        hub_url="http://hub.example",
        host_id="me",
        token_env="HUB_TOKEN",
        rooms=rooms,
    )

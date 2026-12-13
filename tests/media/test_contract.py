"""Media contract (#4032): one TurnHandler gives the same turn on each medium.

Reply, delegation, progress and result run on Slack, WebChat, and Matrix fakes;
the TurnResult and what each medium shows must match.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from mltgnt.conversation import session_store, thread_queue
from mltgnt.interfaces import id_map
from mltgnt.interfaces.media import MediaClient, Status
from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.media._core.bridge import MediaBridge
from mltgnt.media._core.pending import PendingStore
from mltgnt.media._core.types import MediaEvent
from mltgnt.media.slack.client import SlackClient
from mltgnt.media.slack.config import SlackMediaConfig
from mltgnt.media.slack.inbound import to_media_event as slack_event
from mltgnt.media.webchat.client import WebChatClient
from mltgnt.media.webchat.config import WebChatMediaConfig
from mltgnt.media.matrix.client import MatrixClient
from mltgnt.media.matrix.config import MatrixMediaConfig
from mltgnt.media.matrix.inbound import to_media_event as matrix_event
from mltgnt.media.webchat.inbound import to_media_event as webchat_event
from tests.media.matrix.fakes import FakeHomeserver
from tests.media.slack.fakes import FakeWebClient

UID = "22222222-2222-2222-2222-222222222222"


class ScriptedHandler:
    """The shared TurnHandler: returns ``result`` for every turn and records the inputs."""

    def __init__(self, result: TurnResult) -> None:
        self.result = result
        self.turns: list[TurnInput] = []

    def handle(self, turn: TurnInput) -> TurnResult:
        self.turns.append(turn)
        return self.result


@dataclass
class Medium:
    name: str
    client: MediaClient
    pending_dir: Path
    receive: Callable[[str], MediaEvent]
    posts: Callable[[], list[str]]
    shown: Callable[[str], str]
    bridge: MediaBridge | None = field(default=None)


def _slack(tmp_path: Path, handler: ScriptedHandler) -> Medium:
    root = tmp_path / "slack"
    config = SlackMediaConfig(state_dir=root / "s", pending_dir=root / "p", events_dir=root / "e")
    web = FakeWebClient()
    client = SlackClient(web, config, default_channel="C1")
    counter = itertools.count(100)

    def receive(text: str) -> MediaEvent:
        return slack_event({"type": "message", "channel": "C1", "user": "U1", "ts": f"{next(counter)}.0", "text": text})

    def shown(message_id: str) -> str:
        _, native = id_map.resolve_message_id(message_id)
        updates = [c["text"] for c in web.calls_of("chat_update") if c["ts"] == native]
        posted = [c["text"] for c in web.calls_of("chat_postMessage")]
        return updates[-1] if updates else posted[int(native.split(".")[0]) - 1]

    medium = Medium(
        "slack",
        client,
        config.pending_dir,
        receive,
        lambda: [c["text"] for c in web.calls_of("chat_postMessage")],
        shown,
    )
    medium.bridge = MediaBridge(client, handler, config)
    return medium


def _webchat(tmp_path: Path, handler: ScriptedHandler) -> Medium:
    root = tmp_path / "webchat"
    config = WebChatMediaConfig(
        state_dir=root / "s", pending_dir=root / "p", events_dir=root / "e", store_dir=root / "w"
    )
    client = WebChatClient(config)
    store = client.store
    counter = itertools.count(1)

    def receive(text: str) -> MediaEvent:
        # what POST /messages does: build the event, then store the incoming message
        event = webchat_event({"text": text, "author": "U1"}, space_id=config.space_id, message_id=f"in{next(counter)}")
        _, native = id_map.resolve_message_id(event.message_id)
        store.append(message_id=native, author=event.author, text=event.text)
        return event

    def shown(message_id: str) -> str:
        _, native = id_map.resolve_message_id(message_id)
        row = store.latest(native)
        return str(row["text"]) if row else ""

    medium = Medium(
        "webchat",
        client,
        config.pending_dir,
        receive,
        lambda: [
            str(row["text"])
            for day in store.days()
            for _, row in store.read_from(day)[0]
            if row["kind"] == "message" and row["author"] == "assistant"
        ],
        shown,
    )
    medium.bridge = MediaBridge(client, handler, config)
    return medium


def _matrix(tmp_path: Path, handler: ScriptedHandler) -> Medium:
    root = tmp_path / "matrix"
    config = MatrixMediaConfig(
        state_dir=root / "s",
        pending_dir=root / "p",
        events_dir=root / "e",
        homeserver_url="http://127.0.0.1:8008",
        user_id="@bot:x",
        rooms={"staff": "!a:x"},
        allowed_senders=("@u:x",),
    )
    fake = FakeHomeserver()
    client = MatrixClient(config, transport=fake)
    counter = itertools.count(1)

    def receive(text: str) -> MediaEvent:
        eid = f"$in{next(counter)}"
        event = {
            "type": "m.room.message",
            "event_id": eid,
            "sender": "@u:x",
            "content": {"msgtype": "m.text", "body": text},
        }
        return matrix_event(event, room_id="!a:x", config=config, files=lambda _u, _i: None)

    def posts() -> list[str]:
        out: list[str] = []
        for body in fake.send_bodies():
            relates = body.get("m.relates_to")
            if isinstance(relates, dict) and relates.get("rel_type") == "m.replace":
                continue
            if body.get("msgtype") == "m.text" and "m.new_content" not in body:
                body_text = body.get("body")
                if isinstance(body_text, str):
                    out.append(body_text)
        return out

    def shown(message_id: str) -> str:
        _, native = id_map.resolve_message_id(message_id)
        for body in reversed(fake.send_bodies()):
            rel = body.get("m.relates_to")
            if isinstance(rel, dict) and rel.get("rel_type") == "m.replace" and rel.get("event_id") == native:
                nc = body.get("m.new_content")
                if isinstance(nc, dict) and isinstance(nc.get("body"), str):
                    return nc["body"]
        return posts()[-1] if posts() else ""

    medium = Medium(
        "matrix",
        client,
        config.pending_dir,
        receive,
        posts,
        shown,
    )
    medium.bridge = MediaBridge(client, handler, config)
    return medium


FACTORIES = (_slack, _webchat, _matrix)


@pytest.fixture(autouse=True)
def _conversation_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(thread_queue, "THREAD_QUEUE_DIR", tmp_path / "queue")
    monkeypatch.setattr(thread_queue, "_config_provider", None)
    monkeypatch.setattr(session_store, "_sessions_dir_override", tmp_path / "sessions")


def _media(tmp_path: Path, result: TurnResult) -> tuple[ScriptedHandler, list[Medium]]:
    handler = ScriptedHandler(result)
    return handler, [factory(tmp_path, handler) for factory in FACTORIES]


def _bridge(medium: Medium) -> MediaBridge:
    assert medium.bridge is not None
    return medium.bridge


def test_reply_is_the_same_on_both_media(tmp_path: Path) -> None:
    handler, media = _media(tmp_path, TurnResult(kind="reply", text="pong"))
    n = len(media)
    results = [_bridge(m).handle_event(m.receive("ping")) for m in media]
    assert results == [TurnResult(kind="reply", text="pong")] * n
    assert [t.text for t in handler.turns] == ["ping"] * n
    for medium in media:
        assert medium.posts() == ["pong"], medium.name


def test_delegation_is_the_same_on_both_media(tmp_path: Path) -> None:
    _handler, media = _media(tmp_path, TurnResult(kind="task", task_ref=UID))
    n = len(media)
    results = [_bridge(m).handle_event(m.receive("do it")) for m in media]
    assert results == [TurnResult(kind="task", task_ref=UID)] * n
    for medium in media:
        assert medium.posts() == [], medium.name
        pending = PendingStore(medium.pending_dir).load(UID)
        assert pending is not None and pending["state"] == "running", medium.name


def test_result_is_the_same_on_both_media(tmp_path: Path) -> None:
    _handler, media = _media(tmp_path, TurnResult(kind="task", task_ref=UID))
    for medium in media:
        bridge = _bridge(medium)
        assert bridge.handle_event(medium.receive("do it")) == TurnResult(kind="task", task_ref=UID)
        assert bridge.deliver_result(UID, "job done") is not None
        assert bridge.deliver_result(UID, "job done") is None
        assert medium.posts() == ["job done"], medium.name
        assert PendingStore(medium.pending_dir).load(UID) is None, medium.name


@pytest.mark.parametrize(
    "factory",
    FACTORIES,
    ids=["slack", "webchat", "matrix"],
)
def test_bare_native_id_is_rejected_for_message_ops(tmp_path: Path, factory) -> None:
    """Issue #9899 AC5."""
    handler = ScriptedHandler(TurnResult(kind="reply", text="ok"))
    medium = factory(tmp_path, handler)
    bare = "1796695836.207919"
    assert medium.client.update(bare, "x") is False
    assert medium.client.set_status(bare, Status.WORKING) is False
    assert medium.client.react(bare, "bulb") is False



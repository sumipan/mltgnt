"""MediaBridge.start_turn: a turn without an inbound message."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

import mltgnt.conversation as conv
from mltgnt.config import ConversationConfig
from mltgnt.conversation import session_compact, session_store, thread_index, thread_persona_store, thread_queue
from mltgnt.interfaces import id_map
from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.media._core.bridge import MediaBridge
from mltgnt.media._core.config import MediaConfig
from mltgnt.media._core.pending import PendingStore

SPACE = "space-a"
THREAD = "thread-1"
CONV = id_map.to_conversation_id(SPACE, THREAD)


class Client:
    def __init__(self) -> None:
        self.posts: list[tuple[str, str, str | None]] = []

    def post(self, text: str, space: str, thread: str | None = None, *, extra: Any = None) -> str | None:
        self.posts.append((text, space, thread))
        return f"{space}:p{len(self.posts)}"

    def update(self, message_id: str, text: str) -> bool:
        return True

    def set_status(self, message_id: str, status: Any) -> bool:
        return True

    def upload(self, path: str, space: str, thread: str | None = None) -> bool:
        return False

    def react(self, message_id: str, name: str) -> bool:
        return False


class Handler:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[TurnInput] = []
        self.fail = fail

    def handle(self, turn: TurnInput) -> TurnResult:
        self.calls.append(turn)
        if self.fail:
            raise RuntimeError("boom")
        return TurnResult(kind="reply", text=f"reply {len(self.calls)}")


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MediaConfig:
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
    return MediaConfig(state_dir=tmp_path / "state", pending_dir=tmp_path / "pending", events_dir=tmp_path / "events")


def _bridge(client: Client, handler: Handler, config: MediaConfig) -> MediaBridge:
    bridge = MediaBridge(client, handler, config)
    for t in threading.enumerate():
        if t.name == "media-bridge-recovery":
            t.join(timeout=10)
    return bridge


def test_idle_thread_runs_turn_and_records_reply(config: MediaConfig) -> None:
    client, handler = Client(), Handler()
    bridge = _bridge(client, handler, config)
    assert bridge.start_turn(SPACE, THREAD, "go on", persona_id="guide", key="k1") == "ran"
    assert len(handler.calls) == 1
    assert handler.calls[0].text == "go on"
    assert handler.calls[0].persona_id == "guide"
    assert client.posts == [("reply 1", SPACE, THREAD)]
    turns = [t for t in session_store.load_turns(CONV) if t.get("kind") == "turn"]
    assert [(t["role"], t["content"]) for t in turns] == [("user", "go on"), ("assistant", "reply 1")]
    assert turns[-1].get("persona") == "guide"


def test_running_thread_queues_and_release_drains(config: MediaConfig) -> None:
    client, handler = Client(), Handler()
    bridge = _bridge(client, handler, config)
    assert thread_queue.admit(CONV, "first", message_ts="m0").status == "accepted"
    assert bridge.start_turn(SPACE, THREAD, "follow up", key="k2") == "queued"
    assert handler.calls == []
    bridge.release(SPACE, CONV)
    assert len(handler.calls) == 1
    assert "follow up" in handler.calls[0].text


def test_handler_failure_returns_failed(config: MediaConfig) -> None:
    client, handler = Client(), Handler(fail=True)
    bridge = _bridge(client, handler, config)
    assert bridge.start_turn(SPACE, THREAD, "go", key="k3") == "failed"


def test_unexpected_error_returns_failed_and_leaves_conversation_idle(config: MediaConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    client, handler = Client(), Handler()
    bridge = _bridge(client, handler, config)
    real_save = PendingStore.save

    def save(self: PendingStore, uid: str, record: dict[str, Any]) -> None:
        if record.get("state") == "in_flight":
            raise OSError("disk full")
        real_save(self, uid, record)

    monkeypatch.setattr(PendingStore, "save", save)
    assert bridge.start_turn(SPACE, THREAD, "go", key="k4") == "failed"
    assert thread_queue.read_state(CONV)["status"] != "running"
    monkeypatch.setattr(PendingStore, "save", real_save)
    assert bridge.start_turn(SPACE, THREAD, "go", key="k5") == "ran"

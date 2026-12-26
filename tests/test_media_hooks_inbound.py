"""``on_inbound`` hook failures: remaining hooks run, event counts as handled."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

from mltgnt.conversation import session_store, thread_queue
from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.media._core.bridge import MediaBridge
from mltgnt.media._core.hooks import HookRegistry
from mltgnt.media._core.types import MediaEvent
from mltgnt.media.hub.config import HubMediaConfig


def _event() -> MediaEvent:
    return MediaEvent(space_id="s1", conversation_id="c1", message_id="m1", author="u", text="hi")


def _bridge_event() -> MediaEvent:
    return MediaEvent(space_id="s1", conversation_id="s1:c1", message_id="s1:m1", author="u", text="hi")


class FakeClient:
    def post(self, *args: Any, **kwargs: Any) -> str:
        return "posted-1"

    def __getattr__(self, name: str) -> Any:
        return lambda *a, **k: None


class FakeHandler:
    def __init__(self) -> None:
        self.calls: list[TurnInput] = []

    def handle(self, turn: TurnInput) -> TurnResult:
        self.calls.append(turn)
        return TurnResult(kind="reply", text="hi")


def _recorder(calls: list[str], name: str, result: bool = False, raises: bool = False):
    def hook(event: MediaEvent) -> bool:
        calls.append(name)
        if raises:
            raise RuntimeError("boom")
        return result

    hook.__qualname__ = f"hook_{name}"
    return hook


def test_raise_runs_later_hooks_and_handles() -> None:
    reg = HookRegistry()
    calls: list[str] = []
    reg.on_inbound(_recorder(calls, "a"))
    reg.on_inbound(_recorder(calls, "b", raises=True))
    reg.on_inbound(_recorder(calls, "c"))
    assert reg.run_on_inbound(_event()) is True
    assert calls == ["a", "b", "c"]


def test_raise_then_true_still_runs_rest() -> None:
    reg = HookRegistry()
    calls: list[str] = []
    reg.on_inbound(_recorder(calls, "a"))
    reg.on_inbound(_recorder(calls, "b", raises=True))
    reg.on_inbound(_recorder(calls, "c", result=True))
    reg.on_inbound(_recorder(calls, "d"))
    assert reg.run_on_inbound(_event()) is True
    assert calls == ["a", "b", "c", "d"]


def test_one_error_record_per_raising_hook(caplog: pytest.LogCaptureFixture) -> None:
    reg = HookRegistry()
    calls: list[str] = []
    reg.on_inbound(_recorder(calls, "a"))
    reg.on_inbound(_recorder(calls, "b", raises=True))
    reg.on_inbound(_recorder(calls, "c"))
    with caplog.at_level(logging.ERROR, logger="mltgnt.media._core.hooks"):
        reg.run_on_inbound(_event())
    records = [r for r in caplog.records if r.name == "mltgnt.media._core.hooks"]
    assert len(records) == 1
    msg = records[0].getMessage()
    for part in ("hook_b", "RuntimeError", "boom", "c1", "m1"):
        assert part in msg


def test_first_true_stops_without_exception() -> None:
    reg = HookRegistry()
    calls: list[str] = []
    reg.on_inbound(_recorder(calls, "a"))
    reg.on_inbound(_recorder(calls, "b", result=True))
    reg.on_inbound(_recorder(calls, "c"))
    assert reg.run_on_inbound(_event()) is True
    assert calls == ["a", "b"]


def test_all_false_returns_false() -> None:
    reg = HookRegistry()
    calls: list[str] = []
    reg.on_inbound(_recorder(calls, "a"))
    reg.on_inbound(_recorder(calls, "b"))
    assert reg.run_on_inbound(_event()) is False
    assert calls == ["a", "b"]


def _bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hooks: HookRegistry):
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
        rooms=("general",),
        cursor_dir=tmp_path / "cursors",
    )
    handler = FakeHandler()
    return MediaBridge(FakeClient(), handler, config, hooks), handler


def test_bridge_raising_hook_starts_no_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hooks = HookRegistry()
    calls: list[str] = []
    hooks.on_inbound(_recorder(calls, "a", raises=True))
    bridge, handler = _bridge(tmp_path, monkeypatch, hooks)
    assert bridge.handle_event(_bridge_event()) is None
    assert handler.calls == []


def test_bridge_raise_then_true_starts_no_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hooks = HookRegistry()
    calls: list[str] = []
    hooks.on_inbound(_recorder(calls, "a", raises=True))
    hooks.on_inbound(_recorder(calls, "b", result=True))
    hooks.on_inbound(_recorder(calls, "c"))
    bridge, handler = _bridge(tmp_path, monkeypatch, hooks)
    assert bridge.handle_event(_bridge_event()) is None
    assert calls == ["a", "b", "c"]
    assert handler.calls == []


def test_bridge_no_raise_starts_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hooks = HookRegistry()
    calls: list[str] = []
    hooks.on_inbound(_recorder(calls, "a"))
    bridge, handler = _bridge(tmp_path, monkeypatch, hooks)
    bridge.handle_event(_bridge_event())
    assert len(handler.calls) == 1


def test_bridge_auto_reply_false_runs_all_hooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hooks = HookRegistry()
    calls: list[str] = []
    hooks.on_inbound(_recorder(calls, "a"))
    hooks.on_inbound(_recorder(calls, "b", raises=True))
    hooks.on_inbound(_recorder(calls, "c"))
    bridge, handler = _bridge(tmp_path, monkeypatch, hooks)
    assert bridge.handle_event(_bridge_event(), auto_reply=False) is None
    assert calls == ["a", "b", "c"]
    assert handler.calls == []

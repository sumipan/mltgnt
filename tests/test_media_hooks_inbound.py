"""Hooks only notify: every hook runs, the turn goes on, old-style results log an error."""

from __future__ import annotations

import logging
from dataclasses import replace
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


def _recorder(calls: list[str], name: str, result: Any = None, raises: bool = False) -> Any:
    def hook(event: MediaEvent) -> Any:
        calls.append(name)
        if raises:
            raise RuntimeError("boom")
        return result

    hook.__qualname__ = f"hook_{name}"
    return hook


def _hook_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == "mltgnt.media._core.hooks"]


def test_run_on_inbound_runs_all_and_returns_none() -> None:
    reg = HookRegistry()
    calls: list[str] = []
    reg.on_inbound(_recorder(calls, "a", result=True))
    reg.on_inbound(_recorder(calls, "b", raises=True))
    reg.on_inbound(_recorder(calls, "c"))
    assert reg.run_on_inbound(_event()) is None
    assert calls == ["a", "b", "c"]


def test_run_before_dispatch_returns_none() -> None:
    reg = HookRegistry()
    reg.before_dispatch(lambda turn: None)
    assert reg.run_before_dispatch(_turn()) is None


def _turn() -> TurnInput:
    return TurnInput(conversation_id="s1:c1", message_id="s1:m1", text="hi", persona_id=None)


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


def test_bridge_true_hook_logs_and_turn_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hooks = HookRegistry()
    calls: list[str] = []
    hooks.on_inbound(_recorder(calls, "a", result=True))
    hooks.on_inbound(_recorder(calls, "b"))
    bridge, handler = _bridge(tmp_path, monkeypatch, hooks)
    with caplog.at_level(logging.WARNING):
        bridge.handle_event(_bridge_event())
    assert calls == ["a", "b"]
    assert len(handler.calls) == 1
    records = _hook_records(caplog)
    assert len(records) == 1
    assert records[0].levelno == logging.ERROR
    assert "hook_a" in records[0].getMessage()
    assert "auto_reply=False" in records[0].getMessage()


def test_bridge_raising_hook_runs_rest_and_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hooks = HookRegistry()
    calls: list[str] = []
    hooks.on_inbound(_recorder(calls, "a", raises=True))
    hooks.on_inbound(_recorder(calls, "b"))
    bridge, handler = _bridge(tmp_path, monkeypatch, hooks)
    with caplog.at_level(logging.WARNING):
        bridge.handle_event(_bridge_event())
    assert calls == ["a", "b"]
    assert len(handler.calls) == 1
    records = _hook_records(caplog)
    assert len(records) == 1
    msg = records[0].getMessage()
    for part in ("hook_a", "RuntimeError", "boom", "s1:c1", "s1:m1"):
        assert part in msg
    assert "turn not started" not in msg


def test_bridge_quiet_hooks_log_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hooks = HookRegistry()
    calls: list[str] = []
    hooks.on_inbound(_recorder(calls, "a"))
    hooks.on_inbound(_recorder(calls, "b", result=False))
    hooks.before_dispatch(lambda turn: None)
    hooks.before_dispatch(lambda turn: turn)
    bridge, handler = _bridge(tmp_path, monkeypatch, hooks)
    with caplog.at_level(logging.WARNING):
        bridge.handle_event(_bridge_event())
    assert len(handler.calls) == 1
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_bridge_before_dispatch_replacement_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hooks = HookRegistry()

    def changer(turn: TurnInput) -> Any:
        return replace(turn, text="changed")

    hooks.before_dispatch(changer)
    bridge, handler = _bridge(tmp_path, monkeypatch, hooks)
    with caplog.at_level(logging.WARNING):
        bridge.handle_event(_bridge_event())
    assert [t.text for t in handler.calls] == ["hi"]
    records = _hook_records(caplog)
    assert len(records) == 1
    assert "changer" in records[0].getMessage()
    assert "TurnHandler.handle" in records[0].getMessage()


def test_bridge_before_dispatch_raise_keeps_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hooks = HookRegistry()

    def bad(turn: TurnInput) -> None:
        raise RuntimeError("boom")

    hooks.before_dispatch(bad)
    bridge, handler = _bridge(tmp_path, monkeypatch, hooks)
    with caplog.at_level(logging.WARNING):
        bridge.handle_event(_bridge_event())
    assert [t.text for t in handler.calls] == ["hi"]
    records = _hook_records(caplog)
    assert len(records) == 1
    assert "bad" in records[0].getMessage()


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

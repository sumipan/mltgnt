"""mltgnt.media._core.bridge (#4031): round trips over the Slack fake."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.bridges.ghdag_bridge import run_job
from mltgnt.config.language import EN
from mltgnt.conversation import session_store, thread_queue
from mltgnt.interfaces.turn import HistoryMessage, TurnHandler, TurnInput, TurnResult
from mltgnt.media._core.bridge import MediaBridge
from mltgnt.media._core.hooks import HookRegistry
from mltgnt.media._core.pending import PendingStore
from mltgnt.media._core.types import MediaEvent
from mltgnt.media.slack.client import SlackClient
from mltgnt.media.slack.config import SlackMediaConfig
from mltgnt.media.slack.inbound import to_media_event
from tests.media.slack.fakes import FakeSlackApiError, FakeWebClient
from tests.test_ghdag_bridge_run_job import _fake_api_enqueue, _make_jobs_dir, _setup_success

UID = "11111111-1111-1111-1111-111111111111"
CID = "C1:100.0"
WORKING = "woman-raising-hand"
DONE = "ok_woman"
FAILED = "x"


class RecordingHandler:
    """Return ``results`` in order (the last one repeats); ``on_handle`` runs inside ``handle``."""

    def __init__(self, *results: TurnResult, on_handle=None, error: BaseException | None = None) -> None:
        self.results = list(results) or [TurnResult(kind="reply", text="pong")]
        self.turns: list[TurnInput] = []
        self.on_handle = on_handle
        self.error = error

    def handle(self, turn: TurnInput) -> TurnResult:
        self.turns.append(turn)
        if self.on_handle is not None:
            hook, self.on_handle = self.on_handle, None
            hook()
        if self.error is not None:
            raise self.error
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


@pytest.fixture(autouse=True)
def _conversation_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(thread_queue, "THREAD_QUEUE_DIR", tmp_path / "queue")
    monkeypatch.setattr(thread_queue, "_config_provider", None)
    monkeypatch.setattr(session_store, "_sessions_dir_override", tmp_path / "sessions")


def _config(tmp_path: Path) -> SlackMediaConfig:
    return SlackMediaConfig(state_dir=tmp_path / "s", pending_dir=tmp_path / "p", events_dir=tmp_path / "e")


def _bridge(
    tmp_path: Path,
    handler: TurnHandler,
    web: FakeWebClient | None = None,
    hooks: HookRegistry | None = None,
) -> tuple[MediaBridge, FakeWebClient]:
    web = web or FakeWebClient()
    config = _config(tmp_path)
    client = SlackClient(web, config, default_channel="C1")
    return MediaBridge(client, handler, config, hooks or HookRegistry()), web


def _bridge_slack_inbound(
    tmp_path: Path,
    handler: TurnHandler,
    web: FakeWebClient | None = None,
) -> tuple[MediaBridge, FakeWebClient]:
    """SlackClient without default_channel; events from ``to_media_event`` (#9030)."""
    web = web or FakeWebClient()
    config = _config(tmp_path)
    client = SlackClient(web, config)
    return MediaBridge(client, handler, config), web


def _slack_inbound_event(text: str, ts: str, *, thread_ts: str | None = None) -> MediaEvent:
    event: dict[str, str] = {"type": "message", "channel": "C1", "user": "U1", "text": text, "ts": ts}
    if thread_ts is not None:
        event["thread_ts"] = thread_ts
    return to_media_event(event)


def _reactions_for_ts(web: FakeWebClient, ts: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for call in web.calls_of("reactions_add"):
        if call.get("timestamp") == ts:
            out.append({"channel": str(call.get("channel") or ""), "name": str(call.get("name") or "")})
    return out


def _event(text: str = "ping", ts: str = "100.0", cid: str = CID) -> MediaEvent:
    return MediaEvent(space_id="C1", conversation_id=cid, message_id=f"C1:{ts}", author="U1", text=text)


def _reactions(web: FakeWebClient, ts: str) -> list[str]:
    return [c["name"] for c in web.calls_of("reactions_add") if c["timestamp"] == ts]


def _roles(cid: str = CID) -> list[tuple[str, str]]:
    return [(t["role"], t["content"]) for t in session_store.load_turns(cid)]


def _wait_recovery(bridge: MediaBridge) -> None:
    bridge._recovery_thread.join()


def _dead_child_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_in_flight_record_exists_during_handle_and_removed_after_reply(
    tmp_path: Path,
) -> None:
    """Issue #10250 AC1."""
    store = PendingStore(tmp_path / "p")

    def during_handle() -> None:
        items = store.items()
        assert len(items) == 1
        _uid, record = items[0]
        assert record["state"] == "in_flight"
        assert record["space"] == "C1"
        assert record["thread"] == "100.0"
        assert record["conversation_id"] == CID
        assert record["message_ids"] == ["C1:100.0"]
        assert isinstance(record["pid"], int)

    handler = RecordingHandler(
        TurnResult(kind="reply", text="pong"),
        on_handle=during_handle,
    )
    bridge, _web = _bridge(tmp_path, handler)
    _wait_recovery(bridge)
    bridge.handle_event(_event())
    assert store.items() == []


def test_in_flight_uuid_recorded_from_run_job(tmp_path: Path) -> None:
    """Issue #10250 AC4."""
    jobs_dir = _make_jobs_dir(tmp_path)
    exec_line = _setup_success(jobs_dir, body="body")
    step_uuid = json.loads(exec_line)["uuid"]
    store = PendingStore(tmp_path / "p")

    class RunJobInTurn(RecordingHandler):
        def handle(self, turn: TurnInput) -> TurnResult:
            with patch(
                "ghdag.pipeline.TaskQueue",
                return_value=_fake_api_enqueue(exec_line),
            ):
                run_job(
                    "prompt",
                    "cursor",
                    "auto",
                    30.0,
                    f"idem-{uuid.uuid4()}",
                    jobs_dir,
                    jobs_dir / "done",
                )
            for _uid, record in store.items():
                if record.get("state") == "in_flight":
                    task = record.get("task") or {}
                    assert task.get("uuid") == step_uuid
            return TurnResult(kind="reply", text="pong")

    bridge, _web = _bridge(tmp_path, RunJobInTurn())
    _wait_recovery(bridge)
    bridge.handle_event(_event())


def test_recovery_posts_finished_task_result(tmp_path: Path) -> None:
    """Issue #10250 AC5."""
    jobs_dir = _make_jobs_dir(tmp_path)
    exec_line = _setup_success(jobs_dir, body="pong")
    task_uuid = json.loads(exec_line)["uuid"]
    store = PendingStore(tmp_path / "p")
    store.save(
        "turn-dead",
        {
            "state": "in_flight",
            "space": "C1",
            "thread": "100.0",
            "conversation_id": CID,
            "message_ids": ["C1:100.0"],
            "persona_id": None,
            "pid": _dead_child_pid(),
            "task": {
                "uuid": task_uuid,
                "jobs_dir": str(jobs_dir),
                "exec_done_dir": str(jobs_dir / "done"),
                # The result already exists, so the wait returns at once; no clock needed.
                "deadline": float("inf"),
            },
        },
    )
    bridge, web = _bridge(tmp_path, RecordingHandler())
    _wait_recovery(bridge)
    assert [post["text"] for post in web.calls_of("chat_postMessage")] == ["pong"]
    assert store.items() == []


def test_recovery_posts_interrupted_line_without_task(tmp_path: Path) -> None:
    """Issue #10250 AC6."""
    store = PendingStore(tmp_path / "p")
    store.save(
        "turn-dead",
        {
            "state": "in_flight",
            "space": "C1",
            "thread": "100.0",
            "conversation_id": CID,
            "message_ids": ["C1:100.0"],
            "persona_id": None,
            "pid": _dead_child_pid(),
        },
    )
    bridge, web = _bridge(tmp_path, RecordingHandler())
    _wait_recovery(bridge)
    assert [post["text"] for post in web.calls_of("chat_postMessage")] == [
        EN.turn_interrupted_text
    ]
    assert store.items() == []


def test_recovery_skips_record_of_live_process(tmp_path: Path) -> None:
    """Issue #10250 AC7."""
    store = PendingStore(tmp_path / "p")
    store.save(
        "turn-live",
        {
            "state": "in_flight",
            "space": "C1",
            "thread": "100.0",
            "conversation_id": CID,
            "message_ids": ["C1:100.0"],
            "persona_id": None,
            "pid": os.getpid(),
        },
    )
    bridge, web = _bridge(tmp_path, RecordingHandler())
    _wait_recovery(bridge)
    assert web.calls_of("chat_postMessage") == []
    assert store.load("turn-live") is not None


def test_reply_strips_source_marker_before_post_and_session_store(tmp_path: Path) -> None:
    """Issue #8825 AC-3: reply post and session use stripped text; returned TurnResult is unchanged."""
    raw = "[[source]]\nbody"
    handler = RecordingHandler(TurnResult(kind="reply", text=raw))
    bridge, web = _bridge(tmp_path, handler)

    result = bridge.handle_event(_event())

    assert result == TurnResult(kind="reply", text=raw)
    assert web.calls_of("chat_postMessage") == [{"channel": "C1", "text": "body", "thread_ts": "100.0"}]
    assert _roles() == [("user", "ping"), ("assistant", "body")]


def test_deliver_result_strips_source_marker_before_post_session_and_hook(tmp_path: Path) -> None:
    """Issue #8825 AC-4: delegated result body is stripped for post, session, and on_result."""
    seen: list[str] = []
    hooks = HookRegistry()
    hooks.on_result(lambda uid, body: seen.append(body))
    bridge, web = _bridge(
        tmp_path,
        RecordingHandler(TurnResult(kind="task", task_ref=UID)),
        hooks=hooks,
    )
    bridge.handle_event(_event())
    assert bridge.deliver_result(UID, "[[source]]\nbody") == "C1:1.000100"
    assert web.calls_of("chat_postMessage") == [
        {"channel": "C1", "text": "body", "thread_ts": "100.0"}
    ]
    assert _roles() == [("user", "ping"), ("assistant", "body")]
    assert seen == ["body"]


def test_reply_round_trip(tmp_path: Path) -> None:
    handler = RecordingHandler(TurnResult(kind="reply", text="pong"))
    bridge, web = _bridge(tmp_path, handler)

    result = bridge.handle_event(_event())

    assert result == TurnResult(kind="reply", text="pong")
    assert web.calls_of("chat_postMessage") == [{"channel": "C1", "text": "pong", "thread_ts": "100.0"}]
    assert _roles() == [("user", "ping"), ("assistant", "pong")]
    assert _reactions(web, "100.0") == [WORKING, DONE]
    assert handler.turns[0].conversation_id == CID
    assert thread_queue.read_state(CID)["status"] == "idle"


def test_handle_event_passes_author_to_turn_input(tmp_path: Path) -> None:
    """Issue #7323: MediaEvent.author becomes TurnInput.author_id."""
    handler = RecordingHandler(TurnResult(kind="reply", text="pong"))
    bridge, _web = _bridge(tmp_path, handler)
    bridge.handle_event(
        MediaEvent(space_id="C1", conversation_id=CID, message_id="C1:100.0", author="alice", text="hi")
    )
    assert handler.turns[0].author_id == "alice"
    handler.turns.clear()
    bridge.handle_event(
        MediaEvent(space_id="C1", conversation_id=CID, message_id="C1:101.0", author="", text="anon")
    )
    assert handler.turns[0].author_id is None


def test_history_carries_earlier_turns(tmp_path: Path) -> None:
    handler = RecordingHandler(TurnResult(kind="reply", text="pong"))
    bridge, _web = _bridge(tmp_path, handler)
    bridge.handle_event(_event("one", "100.0"))
    bridge.handle_event(_event("two", "101.0"))
    assert handler.turns[0].history == ()
    assert handler.turns[1].history == (
        HistoryMessage(role="user", text="one"),
        HistoryMessage(role="assistant", text="pong"),
    )


def test_deliver_result_twice_posts_once(tmp_path: Path) -> None:
    bridge, web = _bridge(tmp_path, RecordingHandler(TurnResult(kind="task", task_ref=UID)))
    bridge.handle_event(_event())
    assert bridge.deliver_result(UID, "body") == "C1:1.000100"
    assert bridge.deliver_result(UID, "body") is None
    assert len(web.calls_of("chat_postMessage")) == 1


def test_deliver_result_keeps_pending_when_post_fails(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #10207 AC1."""
    web = FakeWebClient(errors={"chat_postMessage": FakeSlackApiError("channel_not_found")})
    delivered: list[str] = []
    hooks = HookRegistry()
    hooks.on_result(lambda uid, body: delivered.append(uid))
    bridge, _web = _bridge(tmp_path, RecordingHandler(TurnResult(kind="task", task_ref=UID)), web, hooks)
    bridge.handle_event(_event())
    with caplog.at_level("ERROR", logger="mltgnt.media._core.bridge"):
        assert bridge.deliver_result(UID, "body") is None
    assert PendingStore(tmp_path / "p").load(UID) is not None
    assert delivered == []
    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1
    assert "body" not in caplog.text


def test_task_without_ref_fails(tmp_path: Path) -> None:
    bridge, web = _bridge(tmp_path, RecordingHandler(TurnResult(kind="task")))
    assert bridge.handle_event(_event()) == TurnResult(kind="task")
    assert _reactions(web, "100.0")[-1] == FAILED
    assert thread_queue.read_state(CID)["status"] == "idle"


def test_on_inbound_true_skips_handler(tmp_path: Path) -> None:
    handler = RecordingHandler()
    hooks = HookRegistry()
    hooks.on_inbound(lambda event: True)
    bridge, web = _bridge(tmp_path, handler, hooks=hooks)
    assert bridge.handle_event(_event()) is None
    assert handler.turns == []
    assert web.calls == []
    assert _roles() == []


def test_after_post_exception_does_not_stop_reply(tmp_path: Path) -> None:
    seen: list[str | None] = []
    hooks = HookRegistry()

    def boom(result: TurnResult, message_id: str | None) -> None:
        raise RuntimeError("boom")

    hooks.after_post(boom)
    hooks.after_post(lambda result, message_id: seen.append(message_id))
    bridge, _web = _bridge(tmp_path, RecordingHandler(TurnResult(kind="reply", text="pong")), hooks=hooks)
    assert bridge.handle_event(_event()) == TurnResult(kind="reply", text="pong")
    assert seen == ["C1:1.000100"]


def test_before_dispatch_replaces_turn(tmp_path: Path) -> None:
    handler = RecordingHandler()
    hooks = HookRegistry()
    hooks.before_dispatch(lambda t: TurnInput(conversation_id=t.conversation_id, text="rewritten", persona_id="p1"))
    bridge, _web = _bridge(tmp_path, handler, hooks=hooks)
    bridge.handle_event(_event())
    assert handler.turns[0].text == "rewritten"
    assert session_store.load_turns(CID)[-1]["persona"] == "p1"


def test_second_event_while_delegated_is_queued(tmp_path: Path) -> None:
    handler = RecordingHandler(TurnResult(kind="task", task_ref=UID))
    bridge, web = _bridge(tmp_path, handler)
    bridge.handle_event(_event("first", "100.0"))
    assert bridge.handle_event(_event("second", "101.0")) is None
    assert len(handler.turns) == 1
    assert _reactions(web, "101.0") == [DONE]  # RECEIVED maps to the same reaction


def test_queued_message_runs_after_delivery(tmp_path: Path) -> None:
    handler = RecordingHandler(TurnResult(kind="task", task_ref=UID), TurnResult(kind="reply", text="r2"))
    bridge, web = _bridge(tmp_path, handler)
    bridge.handle_event(_event("first", "100.0"))
    bridge.handle_event(_event("second", "101.0"))
    bridge.deliver_result(UID, "job done")
    assert len(handler.turns) == 2
    assert [p["text"] for p in web.calls_of("chat_postMessage")] == ["job done", "r2"]
    assert thread_queue.read_state(CID)["status"] == "idle"


def test_handler_exception_marks_failed_and_releases(tmp_path: Path) -> None:
    bridge, web = _bridge(tmp_path, RecordingHandler(error=RuntimeError("boom")))
    assert bridge.handle_event(_event()) is None
    assert _reactions(web, "100.0")[-1] == FAILED
    assert web.calls_of("chat_postMessage") == []
    assert thread_queue.read_state(CID)["status"] == "idle"


def test_reply_post_failure_marks_failed(tmp_path: Path) -> None:
    web = FakeWebClient(errors={"chat_postMessage": FakeSlackApiError("channel_not_found")})
    seen: list[str | None] = []
    hooks = HookRegistry()
    hooks.after_post(lambda result, message_id: seen.append(message_id))
    bridge, _web = _bridge(tmp_path, RecordingHandler(), web, hooks)
    assert bridge.handle_event(_event()) == TurnResult(kind="reply", text="pong")
    assert _reactions(web, "100.0")[-1] == FAILED
    assert _roles() == [("user", "ping")]
    assert seen == [None]


def test_reply_applies_persona_reaction(tmp_path: Path) -> None:
    handler = RecordingHandler(TurnResult(kind="reply", text="pong", reaction="bulb"))
    bridge, web = _bridge(tmp_path, handler)
    result = bridge.handle_event(_event())
    assert result == TurnResult(kind="reply", text="pong", reaction="bulb")
    persona = [c for c in web.calls_of("reactions_add") if c["name"] == "bulb" and c["timestamp"] == "100.0"]
    assert len(persona) == 1


def test_task_applies_persona_reaction(tmp_path: Path) -> None:
    handler = RecordingHandler(TurnResult(kind="task", task_ref=UID, reaction="eyes"))
    bridge, web = _bridge(tmp_path, handler)
    bridge.handle_event(_event())
    persona = [c for c in web.calls_of("reactions_add") if c["name"] == "eyes" and c["timestamp"] == "100.0"]
    assert len(persona) == 1


def test_reaction_none_skips_react(tmp_path: Path) -> None:
    bridge, web = _bridge(tmp_path, RecordingHandler(TurnResult(kind="reply", text="pong")))
    bridge.handle_event(_event())
    persona = [c for c in web.calls_of("reactions_add") if c["name"] not in (WORKING, DONE, FAILED)]
    assert persona == []


def test_reaction_failure_still_returns_reply(tmp_path: Path) -> None:
    web = FakeWebClient(errors={"reactions_add": FakeSlackApiError("invalid_name")})
    bridge, _web = _bridge(tmp_path, RecordingHandler(TurnResult(kind="reply", text="pong", reaction="bulb")), web)
    assert bridge.handle_event(_event()) == TurnResult(kind="reply", text="pong", reaction="bulb")


def test_reaction_already_reacted_is_success(tmp_path: Path) -> None:
    web = FakeWebClient(errors={"reactions_add": FakeSlackApiError("already_reacted")})
    bridge, _web = _bridge(tmp_path, RecordingHandler(TurnResult(kind="reply", text="pong", reaction="bulb")), web)
    assert bridge.handle_event(_event()) == TurnResult(kind="reply", text="pong", reaction="bulb")


def test_delegation_saves_post_options_to_pending(tmp_path: Path) -> None:
    options = {"username": "bot"}
    bridge, _web = _bridge(
        tmp_path,
        RecordingHandler(TurnResult(kind="task", task_ref=UID, post_options=options)),
    )
    bridge.handle_event(_event())
    pending = PendingStore(tmp_path / "p").load(UID)
    assert pending is not None
    assert pending["post_options"] == options


def test_deliver_result_falls_back_to_pending_post_options(tmp_path: Path) -> None:
    blocks = [{"type": "section", "text": {"type": "plain_text", "text": "job done"}}]
    bridge, web = _bridge(
        tmp_path,
        RecordingHandler(TurnResult(kind="task", task_ref=UID, post_options={"blocks": blocks})),
    )
    bridge.handle_event(_event())
    bridge.deliver_result(UID, "job done")
    assert web.calls_of("chat_postMessage") == [
        {"channel": "C1", "text": "job done", "thread_ts": "100.0", "blocks": blocks},
    ]


def test_deliver_result_explicit_empty_post_options_skips_pending(tmp_path: Path) -> None:
    blocks = [{"type": "section"}]
    bridge, web = _bridge(
        tmp_path,
        RecordingHandler(TurnResult(kind="task", task_ref=UID, post_options={"blocks": blocks})),
    )
    bridge.handle_event(_event())
    bridge.deliver_result(UID, "job done", post_options={})
    assert web.calls_of("chat_postMessage") == [
        {"channel": "C1", "text": "job done", "thread_ts": "100.0"},
    ]


def test_release_runs_queued_message_as_turn(tmp_path: Path) -> None:
    """Issue #8776 AC-1: release drains the queue after a bridge restart."""
    handler = RecordingHandler(
        TurnResult(kind="task", task_ref=UID),
        TurnResult(kind="reply", text="r2"),
    )
    bridge_before, web = _bridge(tmp_path, handler)
    bridge_before.handle_event(_event("first", "100.0"))
    bridge_before.handle_event(_event("second", "101.0"))
    assert len(handler.turns) == 1
    bridge_after, _web = _bridge(tmp_path, handler, web=web)
    bridge_after.release("C1", CID)
    assert len(handler.turns) == 2
    assert "second" in handler.turns[1].text
    assert [p["text"] for p in web.calls_of("chat_postMessage")] == ["r2"]
    assert thread_queue.read_state(CID)["status"] == "idle"


def test_release_with_empty_queue_sets_idle(tmp_path: Path) -> None:
    """Issue #8776 AC-2: release with no queued messages clears running state."""
    handler_before = RecordingHandler(TurnResult(kind="task", task_ref=UID))
    bridge_before, web = _bridge(tmp_path, handler_before)
    bridge_before.handle_event(_event("first", "100.0"))
    assert thread_queue.read_state(CID)["status"] == "running"
    handler_after = RecordingHandler()
    bridge_after, _web = _bridge(tmp_path, handler_after, web=web)
    bridge_after.release("C1", CID)
    assert len(handler_before.turns) == 1
    assert handler_after.turns == []
    assert web.calls_of("chat_postMessage") == []
    assert thread_queue.read_state(CID)["status"] == "idle"


def test_slack_inbound_message_gets_working_status_without_default_channel(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #9030 AC-3: composite message_id locates channel without default_channel."""
    bridge, web = _bridge_slack_inbound(tmp_path, RecordingHandler())
    with caplog.at_level("WARNING"):
        bridge.handle_event(_slack_inbound_event("ping", "111.222"))
    assert {"channel": "C1", "name": WORKING} in _reactions_for_ts(web, "111.222")
    assert "unknown channel for message" not in caplog.text


def test_slack_queued_message_gets_received_then_working(tmp_path: Path) -> None:
    """Issue #9030 AC-4: queued inbound message gets received, then working when drained."""
    handler = RecordingHandler(TurnResult(kind="task", task_ref=UID), TurnResult(kind="reply", text="r2"))
    bridge, web = _bridge_slack_inbound(tmp_path, handler)
    bridge.handle_event(_slack_inbound_event("first", "111.222"))
    bridge.handle_event(_slack_inbound_event("second", "111.333", thread_ts="111.222"))
    assert {"channel": "C1", "name": DONE} in _reactions_for_ts(web, "111.333")
    bridge.deliver_result(UID, "job done")
    assert {"channel": "C1", "name": WORKING} in _reactions_for_ts(web, "111.333")


def test_slack_delegated_result_marks_done_on_inbound_message(tmp_path: Path) -> None:
    """Issue #9030 AC-5: deliver_result stamps DONE on the delegated inbound message."""
    bridge, web = _bridge_slack_inbound(tmp_path, RecordingHandler(TurnResult(kind="task", task_ref=UID)))
    bridge.handle_event(_slack_inbound_event("do it", "111.222"))
    bridge.deliver_result(UID, "job done")
    names = [c["name"] for c in _reactions_for_ts(web, "111.222")]
    assert WORKING in names
    assert DONE in names


def test_deliver_result_invalid_post_options_keeps_pending(tmp_path: Path) -> None:
    bridge, web = _bridge(
        tmp_path,
        RecordingHandler(TurnResult(kind="task", task_ref=UID, post_options={"unknown": 1})),
    )
    bridge.handle_event(_event())
    assert bridge.deliver_result(UID, "job done") is None
    assert PendingStore(tmp_path / "p").load(UID) is not None
    assert web.calls_of("chat_postMessage") == []

"""MediaBridge: in-flight recovery, delegated result delivery, release and handler failure."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import mltgnt.conversation as conv
from mltgnt.config import ConversationConfig
from mltgnt.conversation import session_compact, session_store, thread_index, thread_persona_store, thread_queue
from mltgnt.interfaces import id_map
from mltgnt.interfaces.media import Status
from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.media._core.bridge import _PROCESS_TOKEN, MediaBridge
from mltgnt.media._core.config import MediaConfig
from mltgnt.media._core.hooks import HookRegistry
from mltgnt.media._core.pending import PendingStore
from mltgnt.media._core.types import MediaEvent

SPACE = "space-a"
THREAD = "thread-1"
CONV = id_map.to_conversation_id(SPACE, THREAD)


class RecordingClient:
    def __init__(self) -> None:
        self.posts: list[tuple[str, str, str | None]] = []
        self.statuses: list[tuple[str, Status]] = []
        self.fail_post = False
        self.extras: list[Any] = []
        self.extra_mode = "accept"  # "none": post returns None / "raise": ValueError when extra is set

    def post(self, text: str, space: str, thread: str | None = None, *, extra: Any = None) -> str | None:
        if self.fail_post:
            return None
        if extra is not None and self.extra_mode == "none":
            return None
        if extra is not None and self.extra_mode == "raise":
            raise ValueError("bad extra")
        self.extras.append(extra)
        self.posts.append((text, space, thread))
        return f"{space}:posted-{len(self.posts)}"

    def update(self, message_id: str, text: str) -> bool:
        return True

    def set_status(self, message_id: str, status: Status) -> bool:
        self.statuses.append((message_id, status))
        return True

    def upload(self, path: str, space: str, thread: str | None = None) -> bool:
        return False

    def react(self, message_id: str, name: str) -> bool:
        return False


class ScriptedHandler:
    def __init__(self, *results: TurnResult | Exception) -> None:
        self._results = list(results)
        self.calls: list[TurnInput] = []

    def handle(self, turn: TurnInput) -> TurnResult:
        self.calls.append(turn)
        item = self._results.pop(0) if self._results else TurnResult(kind="reply", text="ok")
        if isinstance(item, Exception):
            raise item
        return item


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


def _bridge(client: RecordingClient, handler: ScriptedHandler, config: MediaConfig, hooks: HookRegistry | None = None) -> MediaBridge:
    bridge = MediaBridge(client, handler, config, hooks)
    for t in threading.enumerate():
        if t.name == "media-bridge-recovery":
            t.join(timeout=10)
    return bridge


def _event(text: str = "hello", message_id: str = "m1") -> MediaEvent:
    return MediaEvent(space_id=SPACE, conversation_id=CONV, message_id=message_id, author="u", text=text)


def _record(pid: int, task: dict[str, Any] | None = None) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "state": "in_flight",
        "space": SPACE,
        "thread": THREAD,
        "conversation_id": CONV,
        "message_ids": ["m1", "m2"],
        "persona_id": None,
        "pid": pid,
    }
    if task is not None:
        rec["task"] = task
    return rec


def _task(tmp_path: Path) -> dict[str, Any]:
    return {
        "uuid": "job-1",
        "jobs_dir": str(tmp_path / "jobs"),
        "exec_done_dir": str(tmp_path / "done"),
        "deadline": time.time() + 3600,
    }


@pytest.fixture
def dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


@pytest.fixture
def live_pid():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    yield proc.pid
    proc.terminate()
    proc.wait()


def _fake_wait(monkeypatch: pytest.MonkeyPatch, outcome: str, body: str = "") -> None:
    result = SimpleNamespace(
        outcome=outcome, final_body=body, reply=None, output_tail="", done="", stderr_path=None, resumed=False
    )
    monkeypatch.setattr("ghdag.pipeline.wait_result", lambda *a, **k: result)


def _make_running() -> None:
    thread_queue.admit(CONV, "stuck", message_ts="m0")
    assert thread_queue.read_state(CONV)["status"] == "running"


def test_recovery_posts_finished_job_result_and_releases(config, tmp_path, dead_pid, monkeypatch) -> None:
    store = PendingStore(config.pending_dir)
    store.save("turn-x", _record(dead_pid, _task(tmp_path)))
    _make_running()
    _fake_wait(monkeypatch, "success", "job result body")
    client = RecordingClient()
    _bridge(client, ScriptedHandler(), config)
    assert client.posts == [("job result body", SPACE, THREAD)]
    assert store.load("turn-x") is None
    assert thread_queue.read_state(CONV)["status"] == "idle"


@pytest.mark.parametrize("with_task", [False, True])
def test_recovery_posts_interrupted_text_when_job_missing_or_failed(
    config, tmp_path, dead_pid, monkeypatch, with_task
) -> None:
    store = PendingStore(config.pending_dir)
    store.save("turn-x", _record(dead_pid, _task(tmp_path) if with_task else None))
    _make_running()
    _fake_wait(monkeypatch, "failed_exit")
    client = RecordingClient()
    _bridge(client, ScriptedHandler(), config)
    assert client.posts == [(config.language.turn_interrupted_text, SPACE, THREAD)]
    assert [s for _, s in client.statuses] == [Status.FAILED, Status.FAILED]
    assert {m for m, _ in client.statuses} == {"m1", "m2"}
    assert store.load("turn-x") is None
    assert thread_queue.read_state(CONV)["status"] == "idle"


def test_recovery_leaves_record_of_live_process(config, live_pid) -> None:
    store = PendingStore(config.pending_dir)
    store.save("turn-x", _record(live_pid))
    client = RecordingClient()
    _bridge(client, ScriptedHandler(), config)
    assert client.posts == []
    assert store.load("turn-x") is not None


def _delegate(client: RecordingClient, hooks: HookRegistry | None = None, config: MediaConfig | None = None) -> MediaBridge:
    handler = ScriptedHandler(TurnResult(kind="task", task_ref="uid-1"))
    bridge = _bridge(client, handler, config, hooks)
    result = bridge.handle_event(_event())
    assert result is not None and result.kind == "task"
    return bridge


def test_delegated_turn_keeps_conversation_running_until_result_delivered(config) -> None:
    client = RecordingClient()
    results: list[tuple[str, str]] = []
    hooks = HookRegistry()
    hooks.on_result(lambda uid, body: results.append((uid, body)))
    bridge = _delegate(client, hooks, config)
    assert thread_queue.read_state(CONV)["status"] == "running"
    posted = bridge.deliver_result("uid-1", "the answer")
    assert posted is not None
    assert client.posts == [("the answer", SPACE, THREAD)]
    assert results == [("uid-1", "the answer")]
    assert thread_queue.read_state(CONV)["status"] == "idle"


def test_deliver_result_can_be_retried_after_failed_post(config) -> None:
    client = RecordingClient()
    bridge = _delegate(client, None, config)
    client.fail_post = True
    assert bridge.deliver_result("uid-1", "the answer") is None
    assert thread_queue.read_state(CONV)["status"] == "running"
    client.fail_post = False
    assert bridge.deliver_result("uid-1", "the answer") is not None
    assert client.posts == [("the answer", SPACE, THREAD)]
    assert thread_queue.read_state(CONV)["status"] == "idle"


def test_deliver_result_for_unknown_uid_posts_nothing(config) -> None:
    client = RecordingClient()
    bridge = _bridge(client, ScriptedHandler(), config)
    assert bridge.deliver_result("unknown", "body") is None
    assert client.posts == []


def test_release_runs_queued_message_as_next_turn(config) -> None:
    client = RecordingClient()
    handler = ScriptedHandler(TurnResult(kind="reply", text="second reply"))
    bridge = _bridge(client, handler, config)
    _make_running()
    thread_queue.admit(CONV, "queued question", message_ts="m2")
    bridge.release(SPACE, CONV)
    assert len(handler.calls) == 1
    assert "queued question" in handler.calls[0].text
    assert client.posts == [("second reply", SPACE, THREAD)]
    assert thread_queue.read_state(CONV)["status"] == "idle"


def test_handler_failure_marks_message_failed_and_leaves_conversation_idle(config) -> None:
    client = RecordingClient()
    bridge = _bridge(client, ScriptedHandler(RuntimeError("boom")), config)
    assert bridge.handle_event(_event()) is None
    assert ("m1", Status.FAILED) in client.statuses
    assert client.posts == []
    assert thread_queue.read_state(CONV)["status"] == "idle"


def test_already_posted_reply_is_not_posted_again(config: MediaConfig) -> None:
    client = RecordingClient()
    handler = ScriptedHandler(TurnResult(kind="reply", text="body", posted_message_id="m-posted"))
    hooks = HookRegistry()
    seen: list[tuple[TurnResult, str | None]] = []
    hooks.after_post(lambda result, mid: seen.append((result, mid)))
    bridge = _bridge(client, handler, config, hooks)
    bridge.handle_event(_event())
    assert client.posts == []
    assistant = [t for t in session_store.load_turns(CONV) if t["role"] == "assistant"]
    assert [t["content"] for t in assistant] == ["body"]
    assert ("m1", Status.DONE) in client.statuses
    assert len(seen) == 1 and seen[0][1] == "m-posted"


def test_posted_message_id_validation() -> None:
    with pytest.raises(TypeError):
        TurnResult(kind="task", task_ref="t", posted_message_id="m1")
    with pytest.raises(TypeError):
        TurnResult(kind="reply", posted_message_id="")


# --- tool blocks, stored options, plain retry ------------------------------------

OPTIONS = {"username": "Alpha", "icon_emoji": ":a:", "icon_url": "http://x/a.png"}
_CLOSED = 'interim words\n```mltgnt-tool\n{"tool": "x"}\n```\n'


@pytest.mark.parametrize(
    "body",
    [
        _CLOSED,
        _CLOSED + 'more\n```mltgnt-tool\n{"tool": "y"}\n```\n',
        "interim words\n```mltgnt-tool\nnot json at all\n```\n",
        'interim words\n```mltgnt-tool\n{"tool": "x"}\n',
    ],
)
def test_recovery_does_not_post_tool_block_output(config, tmp_path, dead_pid, monkeypatch, body) -> None:
    store = PendingStore(config.pending_dir)
    store.save("turn-x", _record(dead_pid, _task(tmp_path)))
    _make_running()
    _fake_wait(monkeypatch, "success", body)
    ran: list[Any] = []
    monkeypatch.setattr("mltgnt.skill.command_tools.run_tool", lambda *a, **k: ran.append(a))
    results: list[Any] = []
    hooks = HookRegistry()
    hooks.on_result(lambda uid, text: results.append(text))
    client = RecordingClient()
    handler = ScriptedHandler()
    _bridge(client, handler, config, hooks)
    assert client.posts == [(config.language.turn_interrupted_text, SPACE, THREAD)]
    assert [s for _, s in client.statuses] == [Status.FAILED, Status.FAILED]
    assert {m for m, _ in client.statuses} == {"m1", "m2"}
    assert thread_queue.read_state(CONV)["status"] == "idle"
    assert store.load("turn-x") is None and store.load("job-1") is None
    assert [t for t in session_store.load_turns(CONV) if t.get("role") == "assistant"] == []
    assert ran == [] and handler.calls == [] and results == []


def test_recovery_posts_reply_and_notice_with_stored_options(config, tmp_path, dead_pid, monkeypatch) -> None:
    store = PendingStore(config.pending_dir)
    rec = _record(dead_pid, _task(tmp_path))
    rec["post_options"] = dict(OPTIONS)
    store.save("turn-x", rec)
    _make_running()
    _fake_wait(monkeypatch, "success", "complete reply")
    client = RecordingClient()
    _bridge(client, ScriptedHandler(), config)
    assert client.posts == [("complete reply", SPACE, THREAD)]
    assert client.extras == [OPTIONS]


@pytest.mark.parametrize("kind", ["missing", "tool"])
def test_interrupted_notice_uses_stored_options(config, tmp_path, dead_pid, monkeypatch, kind) -> None:
    store = PendingStore(config.pending_dir)
    rec = _record(dead_pid, _task(tmp_path) if kind == "tool" else None)
    rec["post_options"] = dict(OPTIONS)
    store.save("turn-x", rec)
    _make_running()
    _fake_wait(monkeypatch, "success", _CLOSED)
    client = RecordingClient()
    _bridge(client, ScriptedHandler(), config)
    assert client.posts == [(config.language.turn_interrupted_text, SPACE, THREAD)]
    assert client.extras == [OPTIONS]


@pytest.mark.parametrize("mode", ["none", "raise"])
@pytest.mark.parametrize("kind", ["reply", "notice"])
def test_recovery_posts_plain_when_options_rejected(config, tmp_path, dead_pid, monkeypatch, mode, kind) -> None:
    store = PendingStore(config.pending_dir)
    rec = _record(dead_pid, _task(tmp_path) if kind == "reply" else None)
    rec["post_options"] = dict(OPTIONS)
    store.save("turn-x", rec)
    _make_running()
    _fake_wait(monkeypatch, "success", "complete reply")
    client = RecordingClient()
    client.extra_mode = mode
    _bridge(client, ScriptedHandler(), config)
    expected = "complete reply" if kind == "reply" else config.language.turn_interrupted_text
    assert client.posts == [(expected, SPACE, THREAD)]
    assert client.extras == [None]


def test_recovery_ignores_post_options_that_are_not_a_dict(config, tmp_path, dead_pid, monkeypatch, caplog) -> None:
    store = PendingStore(config.pending_dir)
    rec = _record(dead_pid, _task(tmp_path))
    rec["post_options"] = ["not", "a", "dict"]
    store.save("turn-x", rec)
    _make_running()
    _fake_wait(monkeypatch, "success", "complete reply")
    client = RecordingClient()
    with caplog.at_level("WARNING"):
        _bridge(client, ScriptedHandler(), config)
    assert client.posts == [("complete reply", SPACE, THREAD)]
    assert client.extras == [None]
    assert any("turn-x" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


def test_recovery_without_post_options_posts_without_extra(config, tmp_path, dead_pid, monkeypatch) -> None:
    PendingStore(config.pending_dir).save("turn-x", _record(dead_pid, _task(tmp_path)))
    _make_running()
    _fake_wait(monkeypatch, "success", "complete reply")
    client = RecordingClient()
    _bridge(client, ScriptedHandler(), config)
    assert client.extras == [None]


# --- process token, per-record errors, unexpected errors ---------------------------


def _fail_in_flight_save(monkeypatch: pytest.MonkeyPatch) -> None:
    real_save = PendingStore.save

    def save(self: PendingStore, uid: str, record: dict[str, Any]) -> None:
        if record.get("state") == "in_flight":
            raise OSError("disk full")
        real_save(self, uid, record)

    monkeypatch.setattr(PendingStore, "save", save)


@pytest.mark.parametrize("token", [None, "foreign-token"])
def test_recovery_recovers_same_pid_record_of_earlier_process(config, token) -> None:
    rec = _record(os.getpid())
    if token is not None:
        rec["process_token"] = token
    PendingStore(config.pending_dir).save("turn-x", rec)
    _make_running()
    client = RecordingClient()
    handler = ScriptedHandler()
    bridge = _bridge(client, handler, config)
    assert client.posts == [(config.language.turn_interrupted_text, SPACE, THREAD)]
    assert [s for _, s in client.statuses] == [Status.FAILED, Status.FAILED]
    assert PendingStore(config.pending_dir).load("turn-x") is None
    assert bridge.handle_event(_event("again", "m3")) is not None
    assert len(handler.calls) == 1


def test_recovery_leaves_record_of_current_process_token(config) -> None:
    store = PendingStore(config.pending_dir)
    rec = _record(os.getpid())
    rec["process_token"] = _PROCESS_TOKEN
    store.save("turn-x", rec)
    client = RecordingClient()
    _bridge(client, ScriptedHandler(), config)
    _bridge(client, ScriptedHandler(), config)  # another bridge on the same pending_dir
    assert client.posts == []
    assert store.load("turn-x") is not None


def test_recovery_error_of_one_record_does_not_stop_the_others(config, tmp_path, dead_pid, monkeypatch, caplog) -> None:
    store = PendingStore(config.pending_dir)
    first = _record(dead_pid, {**_task(tmp_path), "uuid": "job-a"})
    second = _record(dead_pid, None)
    second["conversation_id"] = "other-conv"
    second["thread"] = "thread-2"
    store.save("turn-a", first)
    store.save("turn-b", second)
    _make_running()

    def wait_result(exec_done, jobs, uuid, **kwargs):
        raise RuntimeError("wait exploded")

    monkeypatch.setattr("ghdag.pipeline.wait_result", wait_result)
    client = RecordingClient()
    with caplog.at_level(logging.ERROR):
        _bridge(client, ScriptedHandler(), config)
    assert any(r.levelno == logging.ERROR and "turn-a" in r.getMessage() and r.exc_info for r in caplog.records)
    assert (config.language.turn_interrupted_text, SPACE, "thread-2") in client.posts
    assert thread_queue.read_state(CONV)["status"] == "idle"
    assert store.load("turn-b") is None


def test_handle_event_survives_in_flight_save_error(config, monkeypatch, caplog) -> None:
    client = RecordingClient()
    handler = ScriptedHandler()
    bridge = _bridge(client, handler, config)
    with monkeypatch.context() as m:
        _fail_in_flight_save(m)
        with caplog.at_level(logging.ERROR):
            assert bridge.handle_event(_event()) is None
    assert any(r.levelno == logging.ERROR for r in caplog.records)
    assert handler.calls == []
    assert ("m1", Status.FAILED) in client.statuses
    assert thread_queue.read_state(CONV)["status"] != "running"
    assert bridge.handle_event(_event("again", "m2")) is not None
    assert len(handler.calls) == 1


def test_release_drained_turn_error_does_not_leave_conversation_running(config, monkeypatch, caplog) -> None:
    client = RecordingClient()
    bridge = _bridge(client, ScriptedHandler(), config)
    _make_running()
    thread_queue.admit(CONV, "queued question", message_ts="m2")
    _fail_in_flight_save(monkeypatch)
    with caplog.at_level(logging.ERROR):
        bridge.release(SPACE, CONV)
    assert ("m2", Status.FAILED) in client.statuses
    assert thread_queue.read_state(CONV)["status"] != "running"


def test_release_building_drained_turn_error_is_handled(config, monkeypatch, caplog) -> None:
    client = RecordingClient()
    handler = ScriptedHandler()
    bridge = _bridge(client, handler, config)
    _make_running()
    thread_queue.admit(CONV, "queued question", message_ts="m2")
    monkeypatch.setattr(bridge, "_history", lambda cid: (_ for _ in ()).throw(OSError("unreadable")))
    with caplog.at_level(logging.ERROR):
        bridge.release(SPACE, CONV)
    assert handler.calls == []
    assert ("m2", Status.FAILED) in client.statuses
    assert thread_queue.read_state(CONV)["status"] != "running"


def test_deliver_result_keeps_pending_record_when_post_raises(config, monkeypatch, caplog) -> None:
    client = RecordingClient()
    bridge = _delegate(client, None, config)
    real_post = client.post

    def boom(*a: Any, **k: Any) -> str | None:
        raise RuntimeError("network down")

    monkeypatch.setattr(client, "post", boom)
    with caplog.at_level(logging.ERROR):
        assert bridge.deliver_result("uid-1", "the answer") is None
    assert any("uid-1" in r.getMessage() and r.exc_info for r in caplog.records)
    assert PendingStore(config.pending_dir).load("uid-1") is not None
    assert thread_queue.read_state(CONV)["status"] == "running"
    monkeypatch.setattr(client, "post", real_post)
    assert bridge.deliver_result("uid-1", "the answer") is not None
    assert client.posts == [("the answer", SPACE, THREAD)]
    assert thread_queue.read_state(CONV)["status"] == "idle"


def test_deliver_result_after_post_error_in_append_turn_still_releases(config, monkeypatch, caplog) -> None:
    client = RecordingClient()
    bridge = _delegate(client, None, config)
    real_append = session_store.append_turn

    def append_turn(cid: str, role: str, *a: Any, **k: Any) -> Any:
        if role == "assistant":
            raise OSError("disk full")
        return real_append(cid, role, *a, **k)

    monkeypatch.setattr(session_store, "append_turn", append_turn)
    with caplog.at_level(logging.ERROR):
        posted = bridge.deliver_result("uid-1", "the answer")
    assert posted == f"{SPACE}:posted-1"
    assert len(client.posts) == 1
    assert thread_queue.read_state(CONV)["status"] == "idle"
    assert any(r.levelno == logging.ERROR for r in caplog.records)


def test_delegated_task_stays_running_even_when_marking_working_fails(config, monkeypatch) -> None:
    client = RecordingClient()

    def set_status(message_id: str, status: Status) -> bool:
        # Admission marks the message working too; fail only once the task record exists.
        if status is Status.WORKING and PendingStore(config.pending_dir).load("uid-1") is not None:
            raise OSError("status down")
        return True

    monkeypatch.setattr(client, "set_status", set_status)
    bridge = _delegate(client, None, config)
    assert thread_queue.read_state(CONV)["status"] == "running"
    assert PendingStore(config.pending_dir).load("uid-1") is not None
    assert bridge.deliver_result("uid-1", "done") is not None
    assert thread_queue.read_state(CONV)["status"] == "idle"


def test_append_turn_error_after_post_still_marks_message_done(config, monkeypatch) -> None:
    client = RecordingClient()
    real_append = session_store.append_turn

    def append_turn(cid: str, role: str, *a: Any, **k: Any) -> Any:
        if role == "assistant":
            raise OSError("disk full")
        return real_append(cid, role, *a, **k)

    monkeypatch.setattr(session_store, "append_turn", append_turn)
    bridge = _bridge(client, ScriptedHandler(TurnResult(kind="reply", text="body")), config)
    bridge.handle_event(_event())
    assert len(client.posts) == 1
    assert ("m1", Status.DONE) in client.statuses

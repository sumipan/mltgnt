"""SlackClient behavior against a recording web client."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import pytest

import mltgnt.conversation as conv
from mltgnt.config import ConversationConfig
from mltgnt.conversation import session_compact, session_store, thread_index, thread_persona_store, thread_queue
from mltgnt.interfaces import id_map
from mltgnt.media._core.types import MediaEvent
from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.media._core.bridge import MediaBridge
from mltgnt.interfaces.media import Status
from mltgnt.media.slack.client import SlackClient
from mltgnt.media.slack.config import SlackMediaConfig


class ApiError(Exception):
    def __init__(self, error: str) -> None:
        super().__init__(error)
        self.response = {"error": error}


class Recorder:
    """Stands in for the Slack WebClient. Scripts: method -> list of results."""

    def __init__(self, scripts: dict | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.scripts = {k: list(v) for k, v in (scripts or {}).items()}
        self._n = 0

    def _do(self, method: str, kwargs: dict):
        self.calls.append((method, kwargs))
        queue = self.scripts.get(method)
        if queue:
            result = queue.pop(0)
        elif method == "chat_postMessage":
            self._n += 1
            result = {"ts": f"100.{self._n}"}
        else:
            result = {"ok": True}
        if isinstance(result, BaseException):
            raise result
        return result

    def chat_postMessage(self, **kw):
        return self._do("chat_postMessage", kw)

    def chat_update(self, **kw):
        return self._do("chat_update", kw)

    def files_upload_v2(self, **kw):
        return self._do("files_upload_v2", kw)

    def reactions_add(self, **kw):
        return self._do("reactions_add", kw)

    def reactions_remove(self, **kw):
        return self._do("reactions_remove", kw)

    def of(self, method: str) -> list[dict]:
        return [kw for m, kw in self.calls if m == method]


def make(tmp_path: Path, scripts=None, **cfg):
    config = SlackMediaConfig(
        state_dir=tmp_path / "state",
        pending_dir=tmp_path / "pending",
        events_dir=tmp_path / "events",
        **cfg,
    )
    web = Recorder(scripts)
    return SlackClient(web, config), web


# --- post: chunking / threading ---


def test_post_single_chunk(tmp_path):
    client, web = make(tmp_path, chunk_max_chars=100)
    assert client.post("hello", "C1") == "C1:100.1"
    assert web.of("chat_postMessage") == [{"channel": "C1", "text": "hello"}]


def test_post_splits_on_newline_and_drops_it(tmp_path):
    client, web = make(tmp_path, chunk_max_chars=6)
    assert client.post("aaaa\nbbbb", "C1") == "C1:100.1"
    calls = web.of("chat_postMessage")
    assert [c["text"] for c in calls] == ["aaaa", "bbbb"]
    assert "thread_ts" not in calls[0]
    assert calls[1]["thread_ts"] == "100.1"


def test_post_prefers_last_newline_within_limit(tmp_path):
    client, web = make(tmp_path, chunk_max_chars=8)
    client.post("aa\nbb\ncccccc", "C1")
    assert [c["text"] for c in web.of("chat_postMessage")] == ["aa\nbb", "cccccc"]


def test_post_hard_cut_without_newline(tmp_path):
    client, web = make(tmp_path, chunk_max_chars=4)
    client.post("abcdefghij", "C1")
    assert [c["text"] for c in web.of("chat_postMessage")] == ["abcd", "efgh", "ij"]


def test_post_uses_given_thread_for_all_chunks(tmp_path):
    client, web = make(tmp_path, chunk_max_chars=4)
    client.post("abcdefgh", "C1", thread="9.9")
    assert [c["thread_ts"] for c in web.of("chat_postMessage")] == ["9.9", "9.9"]


# --- post: extra ---


def test_post_extra_placement(tmp_path):
    client, web = make(tmp_path, chunk_max_chars=4)
    extra = {
        "username": "bot",
        "icon_emoji": ":x:",
        "icon_url": "http://i",
        "blocks": [{"type": "divider"}],
        "reply_broadcast": True,
    }
    client.post("abcdefgh", "C1", extra=extra)
    first, second = web.of("chat_postMessage")
    for k in extra:
        assert first[k] == extra[k]
    for k in ("username", "icon_emoji", "icon_url"):
        assert second[k] == extra[k]
    assert "blocks" not in second
    assert "reply_broadcast" not in second


def test_post_invalid_extra_raises_without_call(tmp_path):
    client, web = make(tmp_path)
    with pytest.raises(ValueError):
        client.post("x", "C1", extra={"bogus": 1})
    assert web.calls == []


def test_update_invalid_extra_raises_without_call(tmp_path):
    client, web = make(tmp_path)
    with pytest.raises(ValueError):
        client.update("C1:1.0", "x", extra={"username": "u"})
    assert web.calls == []


# --- post: errors ---


def test_post_first_chunk_error_returns_none(tmp_path):
    client, web = make(tmp_path, {"chat_postMessage": [ApiError("boom")]}, chunk_max_chars=4)
    assert client.post("abcdefgh", "C1") is None
    assert len(web.calls) == 1


def test_post_later_chunk_error_returns_none_and_logs(tmp_path, caplog):
    scripts = {"chat_postMessage": [{"ts": "5.5"}, ApiError("boom")]}
    client, _ = make(tmp_path, scripts, chunk_max_chars=4)
    with caplog.at_level(logging.ERROR, logger="mltgnt.media.slack.client"):
        assert client.post("abcdefgh", "C1") is None
    records = [r for r in caplog.records if r.name == "mltgnt.media.slack.client"]
    assert len(records) == 1
    assert records[0].levelno == logging.ERROR
    assert "posted 1 of 2" in records[0].getMessage()


class _Handler:
    def handle(self, turn: TurnInput) -> TurnResult:
        return TurnResult(kind="reply", text="abcdefgh")


def test_bridge_marks_failed_when_later_chunk_fails(tmp_path, monkeypatch):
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
    scripts = {"chat_postMessage": [{"ts": "5.5"}, ApiError("boom")]}
    client, web = make(tmp_path, scripts, chunk_max_chars=4)
    bridge = MediaBridge(client, _Handler(), client._config)
    for t in threading.enumerate():
        if t.name == "media-bridge-recovery":
            t.join(timeout=10)
    conversation_id = id_map.to_conversation_id("C1", "9.9")
    bridge.handle_event(
        MediaEvent(space_id="C1", conversation_id=conversation_id, message_id="C1:9.9", author="u", text="hi")
    )
    failed = client._config.status_reactions[Status.FAILED]
    assert {"channel": "C1", "timestamp": "9.9", "name": failed} in web.of("reactions_add")
    turns = [t for t in session_store.load_turns(conversation_id) if t.get("kind") == "turn"]
    assert [t["role"] for t in turns] == ["user"]


@pytest.mark.parametrize("resp", [{}, {"ts": ""}, {"ts": "  "}, {"ts": None}])
def test_post_missing_ts_returns_none(tmp_path, resp):
    client, _ = make(tmp_path, {"chat_postMessage": [resp]})
    assert client.post("x", "C1") is None


# --- update / upload ---


def test_update_calls_api(tmp_path):
    client, web = make(tmp_path)
    blocks = [{"type": "divider"}]
    assert client.update("C1:12.5", "new", extra={"blocks": blocks}) is True
    assert web.of("chat_update") == [{"channel": "C1", "ts": "12.5", "text": "new", "blocks": blocks}]


def test_update_error_and_invalid_id(tmp_path):
    client, web = make(tmp_path, {"chat_update": [ApiError("x")]})
    assert client.update("C1:1.0", "t") is False
    assert client.update("nocolon", "t") is False
    assert len(web.calls) == 1


def test_upload_kwargs(tmp_path):
    client, web = make(tmp_path)
    assert client.upload("/a/b/file.txt", "C1") is True
    assert web.of("files_upload_v2") == [
        {"channel": "C1", "file": "/a/b/file.txt", "filename": "file.txt", "title": "file.txt"}
    ]


def test_upload_title_and_thread(tmp_path):
    client, web = make(tmp_path)
    client.upload("/a/file.txt", "C1", "3.3", title="T")
    call = web.of("files_upload_v2")[0]
    assert call["title"] == "T"
    assert call["thread_ts"] == "3.3"


def test_upload_error(tmp_path):
    client, _ = make(tmp_path, {"files_upload_v2": [ApiError("x")]})
    assert client.upload("/a/f", "C1") is False


# --- react / unreact ---


def test_react_ok_and_already_reacted(tmp_path):
    client, web = make(tmp_path, {"reactions_add": [{"ok": True}, ApiError("already_reacted")]})
    assert client.react("C1:1.0", "eyes") is True
    assert client.react("C1:1.0", "eyes") is True
    assert web.of("reactions_add")[0] == {"channel": "C1", "timestamp": "1.0", "name": "eyes"}


def test_react_other_error_and_bad_id(tmp_path):
    client, web = make(tmp_path, {"reactions_add": [ApiError("ratelimited")]})
    assert client.react("C1:1.0", "eyes") is False
    assert client.react("nocolon", "eyes") is False
    assert len(web.calls) == 1


def test_unreact_no_reaction_is_success(tmp_path):
    client, _ = make(tmp_path, {"reactions_remove": [ApiError("no_reaction")]})
    assert client.unreact("C1:1.0", "eyes") is True


def test_unreact_other_error_and_bad_id(tmp_path):
    client, web = make(tmp_path, {"reactions_remove": [ApiError("other")]})
    assert client.unreact("C1:1.0", "eyes") is False
    assert client.unreact("nocolon", "eyes") is False
    assert len(web.calls) == 1


# --- set_status ---

REACTIONS = {Status.RECEIVED: "eyes", Status.WORKING: "gear", Status.DONE: "done"}


def test_set_status_removes_others_and_adds_one(tmp_path):
    client, web = make(tmp_path, status_reactions=REACTIONS)
    assert client.set_status("C1:1.0", Status.WORKING) is True
    assert sorted(c["name"] for c in web.of("reactions_remove")) == ["done", "eyes"]
    assert [c["name"] for c in web.of("reactions_add")] == ["gear"]


def test_set_status_already_reacted_is_success(tmp_path):
    client, _ = make(tmp_path, {"reactions_add": [ApiError("already_reacted")]}, status_reactions=REACTIONS)
    assert client.set_status("C1:1.0", Status.DONE) is True


def test_set_status_add_error(tmp_path):
    client, _ = make(tmp_path, {"reactions_add": [ApiError("other")]}, status_reactions=REACTIONS)
    assert client.set_status("C1:1.0", Status.DONE) is False


def test_set_status_unconfigured_makes_no_call(tmp_path):
    client, web = make(tmp_path, status_reactions=REACTIONS)
    assert client.set_status("C1:1.0", Status.FAILED) is False
    assert web.calls == []

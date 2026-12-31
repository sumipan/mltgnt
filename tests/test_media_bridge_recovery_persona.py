"""A persona turn under MediaBridge stores its post options so recovery can use them."""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import mltgnt.config
import mltgnt.conversation as conv
from mltgnt.agent.persona_turn import PersonaTurnConfig, PersonaTurnHandler
from mltgnt.config import ConversationConfig
from mltgnt.conversation import session_compact, session_store, thread_index, thread_persona_store, thread_queue
from mltgnt.interfaces import id_map
from mltgnt.interfaces.media import Status
from mltgnt.media._core.bridge import MediaBridge
from mltgnt.media._core.config import MediaConfig
from mltgnt.media._core.pending import PendingStore
from mltgnt.media._core.types import MediaEvent

SPACE = "space-a"
THREAD = "thread-1"
CONV = id_map.to_conversation_id(SPACE, THREAD)
EXPECTED = {"username": "Alpha Bot", "icon_emoji": ":robot_face:", "icon_url": "http://example.test/a.png"}

_BODY = """\
## Background
b

## Values
v

## Reaction patterns
r

## Tone
t

## Output format
o
"""


class Client:
    def __init__(self) -> None:
        self.posts: list[tuple[str, Any]] = []

    def post(self, text: str, space: str, thread: str | None = None, *, extra: Any = None) -> str | None:
        self.posts.append((text, extra))
        return f"{space}:p{len(self.posts)}"

    def update(self, message_id: str, text: str) -> bool:
        return True

    def set_status(self, message_id: str, status: Status) -> bool:
        return True

    def upload(self, path: str, space: str, thread: str | None = None) -> bool:
        return False

    def react(self, message_id: str, name: str) -> bool:
        return False


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MediaConfig:
    monkeypatch.setattr(mltgnt.config, "_host_roots", None)
    monkeypatch.setattr(mltgnt.config, "_notes_commit_config", None)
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


def _join() -> None:
    for t in threading.enumerate():
        if t.name == "media-bridge-recovery":
            t.join(timeout=10)


def test_persona_options_are_stored_and_used_by_recovery(config, tmp_path, monkeypatch) -> None:
    personas = tmp_path / "personas"
    personas.mkdir()
    (personas / "alpha.md").write_text(
        "---\npersona:\n  name: alpha\nops:\n  engine: claude\n  slack:\n"
        "    username: Alpha Bot\n    icon_emoji: ':robot_face:'\n    icon_url: http://example.test/a.png\n---\n"
        + _BODY,
        encoding="utf-8",
    )
    handler = PersonaTurnHandler(
        PersonaTurnConfig(
            persona_dir=personas,
            jobs_dir=tmp_path / "jobs",
            exec_done_dir=tmp_path / "done",
            persona="alpha",
        )
    )
    store = PendingStore(config.pending_dir)
    seen: list[dict[str, Any]] = []

    def fake_job(*args: Any, **kwargs: Any) -> tuple[bool, str]:
        records = [r for _, r in store.items() if r.get("state") == "in_flight"]
        assert len(records) == 1
        seen.append(records[0])
        return True, "reply text"

    monkeypatch.setattr("mltgnt.agent.persona_turn._run_turn_job", fake_job)
    client = Client()
    bridge = MediaBridge(client, handler, config)
    _join()
    bridge.handle_event(
        MediaEvent(space_id=SPACE, conversation_id=CONV, message_id="m1", author="u", text="hello")
    )
    assert seen[0]["post_options"] == EXPECTED

    # Recovery: the saved record, dead pid, finished task.
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    record = dict(seen[0])
    record["pid"] = proc.pid
    record["task"] = {
        "uuid": "job-1",
        "jobs_dir": str(tmp_path / "jobs"),
        "exec_done_dir": str(tmp_path / "done"),
        "deadline": time.time() + 3600,
    }
    store.save("turn-old", record)
    thread_queue.admit(CONV, "stuck", message_ts="m0")
    result = SimpleNamespace(
        outcome="success", final_body="complete reply", reply=None, output_tail="", done="", stderr_path=None, resumed=False
    )
    monkeypatch.setattr("ghdag.pipeline.wait_result", lambda *a, **k: result)
    client2 = Client()
    MediaBridge(client2, handler, config)
    _join()
    assert client2.posts == [("complete reply", EXPECTED)]

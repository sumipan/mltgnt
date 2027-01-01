"""PersonaTurnHandler.handle: fresh, resume, error, command-tool and notes-commit flows."""
from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest
from ghdag.dag import DONE_RESUME_FAILED
from ghdag.llm import ENGINE_SPECS

import mltgnt.config
from mltgnt.exceptions import ConfigError
import mltgnt.conversation
from mltgnt.agent.persona_turn import PersonaTurnConfig, PersonaTurnHandler
from mltgnt.bridges import ghdag_bridge
from mltgnt.bridges.ghdag_bridge import RESUME_UNAVAILABLE
from mltgnt.bridges.permission import uses_command_tools
from mltgnt.config import (
    ConversationConfig,
    HostRoots,
    MemoryConfig,
    NotesCommitConfig,
    set_host_roots,
    set_notes_commit_config,
)
from mltgnt.conversation import (
    session_compact,
    session_store,
    thread_index,
    thread_persona_store,
    thread_queue,
)
from mltgnt.interfaces.turn import HistoryMessage, TurnInput, TurnResult
from mltgnt.memory import append_turn_episodes, format_timestamp

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
CONV = "space-a:thread-1"


def _now() -> datetime:
    return NOW


_PERSONA_BODY = """\
## Background
Background text.

## Values
Values text.

## Reaction patterns
Reaction text.

## Tone
Tone text.

## Output format
Output text.
"""


def _write_persona(directory: Path, name: str, engine: str = "claude") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.md"
    path.write_text(
        f"---\npersona:\n  name: {name}\nops:\n  engine: {engine}\n---\n"
        f"{_PERSONA_BODY}",
        encoding="utf-8",
    )
    return path


@dataclass
class Call:
    prompt: str
    persona_name: str | None
    permission: object
    from_task: str | None


@dataclass
class FakeEnqueue:
    """Records each job and answers from ``replies`` (the last reply repeats)."""

    replies: list[tuple[bool, str]] = field(default_factory=lambda: [(True, "raw reply")])
    task_uuid: str | None = None
    resume_errors: list[str | None] = field(default_factory=list)
    side_effect: object = None
    calls: list[Call] = field(default_factory=list)

    def __call__(
        self,
        prompt,
        engine,
        model,
        timeout,
        idempotency_key,
        jobs_dir,
        exec_done_dir,
        *,
        persona_name=None,
        persona_dir=None,
        permission=None,
    ):
        run = ghdag_bridge.current_resume_run()
        self.calls.append(
            Call(prompt, persona_name, permission, run.from_task if run else None)
        )
        index = len(self.calls) - 1
        if run is not None:
            err = self.resume_errors[index] if index < len(self.resume_errors) else None
            if err is not None:
                run.resume_error = err
            else:
                run.task_uuid = self.task_uuid
                run.resumed = run.from_task is not None
        if callable(self.side_effect):
            self.side_effect()
        return self.replies[min(index, len(self.replies) - 1)]


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(mltgnt.config, "_host_roots", None)
    monkeypatch.setattr(mltgnt.config, "_notes_commit_config", None)
    for module in (
        mltgnt.conversation,
        session_store,
        session_compact,
        thread_index,
        thread_persona_store,
        thread_queue,
    ):
        monkeypatch.setattr(module, "_active_config", None)
    base = tmp_path / "conv"
    mltgnt.conversation.configure(
        ConversationConfig(
            queue_dir=base / "queue",
            sessions_dir=base / "sessions",
            ledger_dir=base / "ledger",
            thread_index_dir=base / "index",
            thread_persona_path=base / "persona.jsonl",
        )
    )


@pytest.fixture
def persona_dir(tmp_path):
    directory = tmp_path / "personas"
    _write_persona(directory, "alpha")
    return directory


@pytest.fixture
def memory(tmp_path):
    return MemoryConfig(
        chat_dir=tmp_path / "chat",
        chat_memory_dir=tmp_path / "chat" / "memory",
        commit_debounce_sec=None,
    )


def _config(tmp_path, persona_dir, memory=None, **kw) -> PersonaTurnConfig:
    kw.setdefault("persona", "alpha")
    return PersonaTurnConfig(
        persona_dir=persona_dir,
        jobs_dir=tmp_path / "jobs",
        exec_done_dir=tmp_path / "done",
        memory=memory,
        **kw,
    )


_MP: list = []


@pytest.fixture(autouse=True)
def _monkeypatch_holder(monkeypatch):
    _MP[:] = [monkeypatch]
    yield
    _MP.clear()


def _handler(config, enqueue, **hooks) -> PersonaTurnHandler:
    _MP[0].setattr("mltgnt.agent.persona_turn._run_turn_job", enqueue)
    return PersonaTurnHandler(config, now=_now, **hooks)


def _turn(text="hello there", **kw) -> TurnInput:
    return TurnInput(conversation_id=CONV, text=text, **kw)


def _episode_file(memory: MemoryConfig, stem="alpha") -> Path:
    return memory.chat_memory_dir / stem / "episodes.jsonl"


def _episode_text(memory: MemoryConfig, stem="alpha") -> str:
    path = _episode_file(memory, stem)
    return path.read_text(encoding="utf-8") if path.exists() else ""


# --- 1. fresh prompt ------------------------------------------------------------


def test_fresh_prompt_has_instruction_turn_text_and_memory(tmp_path, persona_dir, memory):
    (memory.chat_memory_dir / "alpha").mkdir(parents=True)
    assert append_turn_episodes(
        memory,
        "alpha",
        user_text="earlier question",
        assistant_text="earlier answer zebra",
        space_id="space-a",
        thread_key="thread-1",
        message_id="m0",
        timestamp=format_timestamp(datetime(2026, 1, 1, 10, 0, tzinfo=UTC)),
    )
    fake = FakeEnqueue()
    handler = _handler(
        _config(tmp_path, persona_dir, memory, thread_tail_entries=4),
        fake,
        instruction="Answer in one line.",
    )

    handler.handle(_turn("what is new"))

    assert len(fake.calls) == 1
    prompt = fake.calls[0].prompt
    assert "Answer in one line." in prompt
    assert "what is new" in prompt
    assert "earlier answer zebra" in prompt
    assert fake.calls[0].persona_name == "alpha"


def test_thread_tail_is_omitted_by_default(tmp_path, persona_dir, memory):
    (memory.chat_memory_dir / "alpha").mkdir(parents=True)
    append_turn_episodes(
        memory,
        "alpha",
        user_text="earlier question",
        assistant_text="earlier answer zebra",
        space_id="space-a",
        thread_key="thread-1",
        message_id="m0",
        timestamp=format_timestamp(datetime(2026, 1, 1, 10, 0, tzinfo=UTC)),
    )
    fake = FakeEnqueue()
    _handler(_config(tmp_path, persona_dir, memory), fake).handle(_turn())
    assert "earlier answer zebra" not in fake.calls[0].prompt


def test_history_and_extend_prompt_reach_the_prompt(tmp_path, persona_dir):
    fake = FakeEnqueue()
    handler = _handler(
        _config(tmp_path, persona_dir),
        fake,
        extend_prompt=lambda turn: "EXTRA-CONTEXT",
    )
    history = (HistoryMessage(role="user", text="old line quokka"),)
    handler.handle(_turn(history=history))
    prompt = fake.calls[0].prompt
    assert "old line quokka" in prompt
    assert "EXTRA-CONTEXT" in prompt


def test_path_persona_is_loaded_and_named(tmp_path, persona_dir):
    path = _write_persona(tmp_path / "elsewhere", "gamma")
    fake = FakeEnqueue()
    _handler(_config(tmp_path, persona_dir, persona=path), fake).handle(_turn())
    assert fake.calls[0].persona_name == "gamma"


# --- 2. postprocess and episode -------------------------------------------------


def test_postprocess_output_is_returned_and_recorded(tmp_path, persona_dir, memory):
    fake = FakeEnqueue(replies=[(True, "raw reply")])
    handler = _handler(
        _config(tmp_path, persona_dir, memory),
        fake,
        postprocess=lambda turn, text: text.upper() + " done",
    )

    result = handler.handle(_turn("user words"))

    assert result.text == "RAW REPLY done"
    stored = _episode_text(memory)
    assert "user words" in stored
    assert "RAW REPLY done" in stored
    assert "raw reply" not in stored


def test_postprocess_may_return_a_turn_result(tmp_path, persona_dir):
    fake = FakeEnqueue()
    handler = _handler(
        _config(tmp_path, persona_dir),
        fake,
        postprocess=lambda turn, text: TurnResult(kind="reply", text="x", reaction="ok"),
    )
    assert handler.handle(_turn()).reaction == "ok"

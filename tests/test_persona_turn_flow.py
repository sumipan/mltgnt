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


# --- 3. should_record removed ---------------------------------------------------


@pytest.mark.parametrize("value", [None, lambda turn, text: False])
def test_should_record_is_rejected(tmp_path, persona_dir, memory, value):
    with pytest.raises(ConfigError) as exc:
        _handler(
            _config(tmp_path, persona_dir, memory),
            FakeEnqueue(),
            should_record=value,
        )
    assert exc.value.code == "CONFIG_INVALID"
    assert "TurnInput(record=" in exc.value.hint


def test_misspelled_keyword_raises_type_error(tmp_path, persona_dir, memory):
    with pytest.raises(TypeError):
        _handler(
            _config(tmp_path, persona_dir, memory),
            FakeEnqueue(),
            should_recrod=None,
        )


def test_default_turn_writes_episode(tmp_path, persona_dir, memory):
    _handler(_config(tmp_path, persona_dir, memory), FakeEnqueue()).handle(_turn())
    assert "raw reply" in _episode_text(memory)


def test_turn_record_false_writes_no_episode(tmp_path, persona_dir, memory):
    fake = FakeEnqueue()
    _handler(_config(tmp_path, persona_dir, memory), fake).handle(
        _turn(record=False)
    )
    assert "raw reply" not in _episode_text(memory)


# --- 4. resume ------------------------------------------------------------------


def _resume_handler(tmp_path, persona_dir, fake, memory=None, **hooks):
    return _handler(
        _config(tmp_path, persona_dir, memory, session_mode="resume"), fake, **hooks
    )


def test_resume_second_turn_continues_the_saved_session(tmp_path, persona_dir):
    fake = FakeEnqueue(replies=[(True, "first"), (True, "second")], task_uuid="uuid-1")
    handler = _resume_handler(tmp_path, persona_dir, fake)

    handler.handle(_turn("one"))
    result = handler.handle(_turn("two"))

    assert fake.calls[0].from_task is None
    assert fake.calls[1].from_task == "uuid-1"
    assert result.text == "second"
    assert "two" in fake.calls[1].prompt


@pytest.mark.parametrize("failure", [RESUME_UNAVAILABLE, DONE_RESUME_FAILED])
def test_resume_failure_retries_fresh_and_returns_reply(tmp_path, persona_dir, failure):
    fake = FakeEnqueue(
        replies=[(True, "first"), (False, "ignored"), (True, "fresh reply")],
        task_uuid="uuid-1",
        resume_errors=[None, failure, None],
    )
    handler = _resume_handler(tmp_path, persona_dir, fake)

    handler.handle(_turn("one"))
    result = handler.handle(_turn("two"))

    assert [c.from_task for c in fake.calls] == [None, "uuid-1", None]
    assert result.text == "fresh reply"
    assert "two" in fake.calls[2].prompt


def test_resume_records_episode(tmp_path, persona_dir, memory):
    fake = FakeEnqueue(task_uuid="uuid-1")
    handler = _resume_handler(tmp_path, persona_dir, fake, memory)
    handler.handle(_turn("remember me"))
    stored = _episode_text(memory)
    assert "remember me" in stored and "raw reply" in stored


def test_resume_without_task_uuid_starts_fresh_next_time(tmp_path, persona_dir):
    fake = FakeEnqueue(task_uuid=None)
    handler = _resume_handler(tmp_path, persona_dir, fake)
    handler.handle(_turn("one"))
    handler.handle(_turn("two"))
    assert [c.from_task for c in fake.calls] == [None, None]


# --- 5. job failure -------------------------------------------------------------


def test_fresh_failure_calls_on_error_and_returns_its_result(tmp_path, persona_dir, memory):
    seen: list[tuple[str, str]] = []
    custom = TurnResult(kind="reply", text="custom failure")

    def on_error(turn, code):
        seen.append((turn.text, code))
        return custom

    fake = FakeEnqueue(replies=[(False, "TIMEOUT")])
    handler = _handler(_config(tmp_path, persona_dir, memory), fake, on_error=on_error)

    result = handler.handle(_turn("boom"))
    assert result.text == "custom failure"
    assert result.error == "TIMEOUT"
    assert seen == [("boom", "TIMEOUT")]
    assert "boom" not in _episode_text(memory)


@pytest.mark.parametrize("with_hook", [True, False])
def test_fresh_failure_default_text(tmp_path, persona_dir, with_hook):
    fake = FakeEnqueue(replies=[(False, "TIMEOUT")])
    hooks = {"on_error": (lambda turn, code: None)} if with_hook else {}
    result = _handler(_config(tmp_path, persona_dir), fake, **hooks).handle(_turn())
    assert result.text == "(error: TIMEOUT)"
    assert result.error == "TIMEOUT"


def test_fresh_success_has_no_error(tmp_path, persona_dir):
    fake = FakeEnqueue(replies=[(True, "fine")])
    result = _handler(_config(tmp_path, persona_dir), fake).handle(_turn())
    assert result.error is None


def test_resume_failure_calls_on_error(tmp_path, persona_dir):
    custom = TurnResult(kind="reply", text="custom failure")
    seen: list[str] = []

    def on_error(turn, code):
        seen.append(code)
        return custom

    fake = FakeEnqueue(replies=[(False, "TIMEOUT")], task_uuid="uuid-1")
    handler = _resume_handler(tmp_path, persona_dir, fake, on_error=on_error)
    result = handler.handle(_turn())
    assert result.text == "custom failure"
    assert result.error == "TIMEOUT"
    assert seen == ["TIMEOUT"]


@pytest.mark.parametrize("with_hook", [True, False])
def test_resume_failure_default_text(tmp_path, persona_dir, with_hook):
    fake = FakeEnqueue(replies=[(False, "TIMEOUT")], task_uuid="uuid-1")
    hooks = {"on_error": (lambda turn, code: None)} if with_hook else {}
    result = _resume_handler(tmp_path, persona_dir, fake, **hooks).handle(_turn())
    assert result.text == "(error: TIMEOUT)"
    assert result.error == "TIMEOUT"


def test_failed_resume_turn_does_not_keep_a_session(tmp_path, persona_dir):
    fake = FakeEnqueue(
        replies=[(False, "TIMEOUT"), (True, "ok")], task_uuid="uuid-1"
    )
    handler = _resume_handler(tmp_path, persona_dir, fake)
    handler.handle(_turn("one"))
    handler.handle(_turn("two"))
    assert [c.from_task for c in fake.calls] == [None, None]


# --- 6. per-turn persona and memory dir ------------------------------------------


def test_persona_by_space_selects_persona_per_space(tmp_path, persona_dir):
    _write_persona(persona_dir, "beta")
    fake = FakeEnqueue()
    handler = _handler(
        _config(
            tmp_path,
            persona_dir,
            persona=None,
            persona_by_space={"space-a": "alpha", "space-b": "beta"},
        ),
        fake,
        resolve_space=lambda turn: (turn.conversation_id, "t"),
    )
    handler.handle(TurnInput(conversation_id="space-a", text="one"))
    handler.handle(TurnInput(conversation_id="space-b", text="two"))
    assert [c.persona_name for c in fake.calls] == ["alpha", "beta"]


def test_turn_message_id_is_stored_as_episode_message_id(tmp_path, persona_dir, memory):
    fake = FakeEnqueue()
    handler = _handler(_config(tmp_path, persona_dir, memory), fake)
    handler.handle(_turn("with id", message_id="m-1"))
    assert "m-1" in _episode_text(memory)


def test_turn_without_message_id_stores_generated_id(tmp_path, persona_dir, memory):
    import json

    fake = FakeEnqueue()
    handler = _handler(_config(tmp_path, persona_dir, memory), fake)
    handler.handle(_turn("no id"))
    rows = [
        json.loads(line)
        for line in _episode_text(memory).splitlines()
        if line.strip()
    ]
    refs = [r["ref"] for r in rows if isinstance(r.get("ref"), dict)]
    assert refs and all(isinstance(r.get("message"), str) and r["message"] for r in refs)


# --- 7. command tools and notes commit -------------------------------------------


def _roots(tmp_path) -> HostRoots:
    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir(exist_ok=True)
    host.mkdir(exist_ok=True)
    roots = HostRoots(notes=notes, host=host)
    set_host_roots(roots)
    return roots


def _write_command_skill(host: Path, command: str) -> None:
    skill_dir = host / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: demo\ncommands:\n"
        f"  - name: {command}\n    run: [echo]\n---\nBody.\n",
        encoding="utf-8",
    )


def _command_tool_engine() -> str:
    for engine in ENGINE_SPECS:
        if uses_command_tools(engine):
            return engine
    pytest.skip("no engine uses command tools")


@pytest.mark.parametrize("session_mode", ["fresh", "resume"])
def test_command_tool_engine_gets_permission_and_tool_contract(
    tmp_path, session_mode
):
    engine = _command_tool_engine()
    roots = _roots(tmp_path)
    _write_command_skill(roots.host, "demo-cmd")
    directory = tmp_path / "personas"
    _write_persona(directory, "alpha", engine=engine)
    fake = FakeEnqueue(task_uuid="uuid-1")
    handler = _handler(
        _config(tmp_path, directory, session_mode=session_mode), fake
    )

    result = handler.handle(_turn())

    assert result.text == "raw reply"
    assert fake.calls[0].permission is not None
    assert "demo-cmd" in fake.calls[0].prompt


def test_chat_turn_does_not_offer_unlisted_skill_command(tmp_path):
    engine = _command_tool_engine()
    roots = _roots(tmp_path)
    _write_command_skill(roots.host, "demo-cmd")
    directory = tmp_path / "personas"
    directory.mkdir(parents=True)
    (directory / "alpha.md").write_text(
        f"---\npersona:\n  name: alpha\nops:\n  engine: {engine}\n"
        f"  skills: [other-skill]\n---\n{_PERSONA_BODY}",
        encoding="utf-8",
    )
    fake = FakeEnqueue()
    handler = _handler(_config(tmp_path, directory), fake)

    handler.handle(_turn())

    assert "demo-cmd" not in fake.calls[0].prompt


def test_default_turn_job_passes_permission_model_and_key(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mltgnt.agent import persona_turn

    directory = tmp_path / "personas"
    directory.mkdir()
    (directory / "alpha.md").write_text(
        "---\npersona:\n  name: alpha\nops:\n  engine: claude\n  model: model-x\n---\n"
        f"{_PERSONA_BODY}",
        encoding="utf-8",
    )
    calls = []

    def fake_run_job(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(outcome="ok", body="hi", code=None, detail=None)

    monkeypatch.setattr(persona_turn.ghdag_bridge, "run_job", fake_run_job)
    config = _config(tmp_path, directory, permission="perm")
    result = PersonaTurnHandler(config, now=_now).handle(_turn())

    assert result.text == "hi"
    args, kwargs = calls[0]
    assert len(args) == 7
    assert args[1] == "claude"
    assert args[2] == "model-x"
    assert args[4]
    assert args[5] == tmp_path / "jobs"
    assert args[6] == tmp_path / "done"
    assert kwargs == {"permission": "perm"}


def test_engine_without_command_tools_does_not_get_tool_contract(tmp_path, persona_dir):
    roots = _roots(tmp_path)
    _write_command_skill(roots.host, "demo-cmd")
    fake = FakeEnqueue()
    _handler(_config(tmp_path, persona_dir), fake).handle(_turn())
    assert "demo-cmd" not in fake.calls[0].prompt


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _init_notes_repo(notes: Path) -> None:
    _git(notes, "init", "-q")
    _git(notes, "config", "user.email", "t@example.invalid")
    _git(notes, "config", "user.name", "tester")
    _git(notes, "config", "commit.gpgsign", "false")
    (notes / "seed.md").write_text("seed\n", encoding="utf-8")
    _git(notes, "add", "-A")
    _git(notes, "commit", "-q", "-m", "seed")


def test_notes_commit_includes_job_files_but_not_the_memory_dir(tmp_path, persona_dir):
    roots = _roots(tmp_path)
    _init_notes_repo(roots.notes)
    set_notes_commit_config(NotesCommitConfig(subject_prefix="notes"))
    memory = MemoryConfig(
        chat_dir=roots.notes / "chat",
        chat_memory_dir=roots.notes / "memory",
        commit_debounce_sec=None,
    )

    def write_note():
        (roots.notes / "written-by-job.md").write_text("note\n", encoding="utf-8")

    fake = FakeEnqueue(side_effect=write_note)
    handler = _handler(_config(tmp_path, persona_dir, memory), fake)

    handler.handle(_turn("commit please"))

    assert _episode_file(memory).exists()
    committed = _git(roots.notes, "show", "--name-only", "--format=%s", "HEAD")
    assert "written-by-job.md" in committed
    assert "episodes.jsonl" not in committed
    assert _git(roots.notes, "log", "--format=%s", "-1").startswith("notes: turn alpha")


def test_notes_are_not_committed_without_notes_commit_config(tmp_path, persona_dir):
    roots = _roots(tmp_path)
    _init_notes_repo(roots.notes)

    def write_note():
        (roots.notes / "written-by-job.md").write_text("note\n", encoding="utf-8")

    fake = FakeEnqueue(side_effect=write_note)
    _handler(_config(tmp_path, persona_dir), fake).handle(_turn())

    assert _git(roots.notes, "log", "--format=%s").strip() == "seed"


def test_turn_context_text_precedes_extend_prompt(tmp_path, persona_dir):
    roots = _roots(tmp_path)
    skill_dir = roots.host / "skills" / "ctx-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: ctx-skill\ndescription: d\nturn_context:\n"
        "  run: [echo, CTX-A]\n---\nBody.\n",
        encoding="utf-8",
    )
    fake = FakeEnqueue()
    handler = _handler(
        _config(tmp_path, persona_dir),
        fake,
        extend_prompt=lambda turn: "EXTRA-CONTEXT",
    )
    handler.handle(_turn())
    prompt = fake.calls[0].prompt
    assert "CTX-A" in prompt
    assert prompt.index("CTX-A") < prompt.index("EXTRA-CONTEXT")


def _ctx_skills(tmp_path, *names):
    roots = _roots(tmp_path)
    for name in names:
        d = roots.host / "skills" / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d\nturn_context:\n"
            f"  run: [echo, CTX-{name}]\n---\nBody.\n",
            encoding="utf-8",
        )
    return roots


def _persona_with_skills(directory, skills):
    directory.mkdir(parents=True, exist_ok=True)
    listed = "[" + ", ".join(skills) + "]"
    (directory / "alpha.md").write_text(
        f"---\npersona:\n  name: alpha\nops:\n  engine: claude\n  skills: {listed}\n---\n"
        f"{_PERSONA_BODY}",
        encoding="utf-8",
    )


def _prompt(tmp_path, persona_dir, **kw) -> str:
    fake = FakeEnqueue()
    _handler(_config(tmp_path, persona_dir), fake, **kw).handle(_turn())
    return fake.calls[0].prompt


def test_turn_context_skills_none_keeps_all(tmp_path, persona_dir):
    _ctx_skills(tmp_path, "a", "b")
    prompt = _prompt(tmp_path, persona_dir)
    assert "CTX-a" in prompt and "CTX-b" in prompt


@pytest.mark.parametrize("empty", [(), set()])
def test_turn_context_skills_empty_runs_nothing(tmp_path, persona_dir, empty):
    roots = _ctx_skills(tmp_path)
    marker = tmp_path / "marker"
    d = roots.host / "skills" / "a"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        "---\nname: a\ndescription: d\nturn_context:\n"
        f"  run: [touch, {marker}]\n---\nBody.\n",
        encoding="utf-8",
    )
    prompt = _prompt(tmp_path, persona_dir, turn_context_skills=empty)
    assert not marker.exists()
    assert "turn_context" not in prompt


def test_turn_context_skills_without_persona_list(tmp_path, persona_dir):
    _ctx_skills(tmp_path, "a", "b")
    prompt = _prompt(tmp_path, persona_dir, turn_context_skills={"a"})
    assert "CTX-a" in prompt and "CTX-b" not in prompt


def test_turn_context_skills_intersect_persona_list(tmp_path):
    _ctx_skills(tmp_path, "a", "b", "c")
    directory = tmp_path / "personas"
    _persona_with_skills(directory, ["a", "b"])
    prompt = _prompt(tmp_path, directory, turn_context_skills=["b", "c"])
    assert "CTX-b" in prompt
    assert "CTX-a" not in prompt and "CTX-c" not in prompt


def _empty_skills_persona(tmp_path, engine="claude"):
    directory = tmp_path / "personas"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "alpha.md").write_text(
        f"---\npersona:\n  name: alpha\nops:\n  engine: {engine}\n  skills: []\n---\n"
        f"{_PERSONA_BODY}",
        encoding="utf-8",
    )
    return directory


@pytest.mark.parametrize("ctx", [None, {"a"}])
def test_turn_context_empty_persona_list_runs_nothing(tmp_path, ctx):
    _ctx_skills(tmp_path, "a", "b")
    directory = _empty_skills_persona(tmp_path)
    prompt = _prompt(tmp_path, directory, turn_context_skills=ctx)
    assert "CTX-a" not in prompt and "CTX-b" not in prompt


def test_chat_permission_empty_persona_list_has_no_skill_command(tmp_path):
    engine = next(
        e for e in ENGINE_SPECS if not uses_command_tools(e) and e != "shell"
    )
    roots = _roots(tmp_path)
    _write_command_skill(roots.host, "demo-cmd")
    directory = _empty_skills_persona(tmp_path, engine)
    fake = FakeEnqueue()
    handler = _handler(_config(tmp_path, directory), fake)
    from mltgnt.persona import load_persona

    persona = load_persona("alpha", persona_dir=directory)
    permission = handler._job_permission(persona, engine)
    assert permission is not None
    assert "Bash(echo:*)" not in permission.allowed_tools
    assert not any("demo-skill" in t for t in permission.allowed_tools)

    (directory / "beta.md").write_text(
        f"---\npersona:\n  name: beta\nops:\n  engine: {engine}\n---\n"
        f"{_PERSONA_BODY}",
        encoding="utf-8",
    )
    beta = load_persona("beta", persona_dir=directory)
    baseline = handler._job_permission(beta, engine)
    assert baseline is not None
    assert "Bash(echo:*)" in baseline.allowed_tools


def test_command_tools_empty_persona_list_offers_nothing(tmp_path):
    engine = _command_tool_engine()
    roots = _roots(tmp_path)
    _write_command_skill(roots.host, "demo-cmd")
    directory = _empty_skills_persona(tmp_path, engine)
    fake = FakeEnqueue()
    handler = _handler(_config(tmp_path, directory), fake)
    from mltgnt.persona import load_persona

    persona = load_persona("alpha", persona_dir=directory)
    assert not handler._command_tools(persona, engine)
    handler.handle(_turn())
    assert "mltgnt-tool" not in fake.calls[0].prompt
    assert "demo-cmd" not in fake.calls[0].prompt


def test_turn_context_skills_plain_str_rejected(tmp_path, persona_dir):
    with pytest.raises(ConfigError) as exc:
        PersonaTurnHandler(_config(tmp_path, persona_dir), turn_context_skills="a")
    assert exc.value.hint


@pytest.mark.parametrize("deny", [(), ("MLTGNT_*",)])
def test_turn_context_script_sees_conversation_and_persona(
    tmp_path, persona_dir, monkeypatch, deny
):
    import mltgnt.agent.persona_turn as pt

    roots = _roots(tmp_path)
    d = roots.host / "skills" / "a"
    (d / "scripts").mkdir(parents=True)
    (d / "scripts" / "c.py").write_text(
        "import os\nprint('ENV', os.environ['MLTGNT_CONVERSATION_ID'], os.environ['MLTGNT_PERSONA'])\n",
        encoding="utf-8",
    )
    (d / "SKILL.md").write_text(
        "---\nname: a\ndescription: d\nside_effects: {}\nturn_context:\n"
        f"  run: [{sys.executable}, scripts/c.py]\n---\nBody.\n",
        encoding="utf-8",
    )

    class _Cfg:
        task_env_deny = deny

    monkeypatch.setattr(pt, "load_project_config", lambda: _Cfg())
    prompt = _prompt(tmp_path, persona_dir)
    assert f"ENV {CONV} alpha" in prompt


# --- attachments ----------------------------------------------------------------


def _atts():
    from mltgnt.interfaces.turn import Attachment

    return (
        Attachment(name="a.png", uri="file:///a.png"),
        Attachment(name="b.png", uri="file:///b.png"),
    )


def test_attachments_follow_the_message_text_in_order(tmp_path, persona_dir):
    fake = FakeEnqueue()
    _handler(_config(tmp_path, persona_dir), fake, instruction="INSTR").handle(
        _turn("look at these", attachments=_atts())
    )
    prompt = fake.calls[0].prompt
    block = (
        "Attachments sent with this message:\n"
        "- a.png: file:///a.png\n- b.png: file:///b.png"
    )
    assert "look at these\n\n" + block + "\n\nINSTR" in prompt


def test_attachment_without_uri_is_named_as_unreadable(tmp_path, persona_dir):
    from mltgnt.interfaces.turn import Attachment

    fake = FakeEnqueue()
    atts = (Attachment(name="none.png", uri=None), Attachment(name="empty.png", uri=""))
    _handler(_config(tmp_path, persona_dir), fake).handle(_turn("x", attachments=atts))
    prompt = fake.calls[0].prompt
    assert "- none.png: could not be read" in prompt
    assert "- empty.png: could not be read" in prompt


def test_attachment_name_with_line_break_stays_on_one_line(tmp_path, persona_dir):
    from mltgnt.interfaces.turn import Attachment

    fake = FakeEnqueue()
    atts = (Attachment(name="a\nb {x}.png", uri="file:///a"),)
    _handler(_config(tmp_path, persona_dir), fake).handle(_turn("x", attachments=atts))
    assert "- a b {x}.png: file:///a" in fake.calls[0].prompt.splitlines()


def test_attachment_block_is_added_when_text_is_empty(tmp_path, persona_dir):
    fake = FakeEnqueue()
    _handler(_config(tmp_path, persona_dir), fake).handle(_turn("", attachments=_atts()))
    assert "- a.png: file:///a.png" in fake.calls[0].prompt


def test_no_attachments_leaves_the_prompt_without_a_block(tmp_path, persona_dir):
    fake = FakeEnqueue()
    handler = _handler(_config(tmp_path, persona_dir), fake, instruction="INSTR")
    handler.handle(_turn("hello"))
    handler.handle(_turn("hello", attachments=()))
    assert "Attachments sent" not in fake.calls[1].prompt
    assert fake.calls[0].prompt == fake.calls[1].prompt


def test_attachment_wording_comes_from_the_current_language_pack(tmp_path, persona_dir):
    import dataclasses

    from mltgnt.config.language import EN, set_language_pack
    from mltgnt.interfaces.turn import Attachment

    pack = dataclasses.replace(
        EN,
        attachments_heading="FILES:",
        attachment_line="* {name} @ {uri}",
        attachment_unreadable_line="* {name} unreadable",
    )
    fake = FakeEnqueue()
    atts = (Attachment(name="a", uri="u"), Attachment(name="b"))
    set_language_pack(pack)
    try:
        _handler(_config(tmp_path, persona_dir), fake).handle(
            _turn("x", attachments=atts)
        )
    finally:
        set_language_pack(EN)
    assert "FILES:\n* a @ u\n* b unreadable" in fake.calls[0].prompt

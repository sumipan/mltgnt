"""PersonaTurnHandler.handle: session key, rewrites, memory scopes, persona by space, errors."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest

import mltgnt.config
import mltgnt.conversation
from mltgnt.agent.persona_turn import (
    PersonaTurnConfig,
    PersonaTurnHandler,
    RewriteRequest,
)
from mltgnt.bridges import ghdag_bridge
from mltgnt.config import ConversationConfig, HostRoots, MemoryConfig
from mltgnt.conversation import (
    session_compact,
    session_store,
    thread_index,
    thread_persona_store,
    thread_queue,
)
from mltgnt.exceptions import ConfigError, MltgntError
from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.memory import append_turn_episodes, format_timestamp

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
CONV = "space-a:thread-1"
ADDENDUM = "\nREWRITE-ADDENDUM"


def _now() -> datetime:
    return NOW


def _write_persona(directory: Path, name: str, model: str = "model-one") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.md"
    path.write_text(
        f"---\npersona:\n  name: {name}\nops:\n  engine: claude\n  model: {model}\n---\n"
        f"## Background\nBody of {name}.\n\n## Tone\nPlain.\n",
        encoding="utf-8",
    )
    return path


@dataclass
class Call:
    prompt: str
    engine: str
    model: str | None
    timeout: float
    key: str
    persona_name: str | None
    from_task: str | None


@dataclass
class Enqueue:
    """Records jobs; answers from ``replies`` (last repeats); raises on chosen calls."""

    replies: list[tuple[bool, str]] = field(default_factory=lambda: [(True, "raw")])
    raise_on: dict[int, MltgntError] = field(default_factory=dict)
    resume_errors: dict[int, str] = field(default_factory=dict)
    task_uuid: str | None = "uuid-1"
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
        index = len(self.calls)
        self.calls.append(
            Call(
                prompt,
                engine,
                model,
                timeout,
                idempotency_key,
                persona_name,
                run.from_task if run else None,
            )
        )
        if index in self.raise_on:
            raise self.raise_on[index]
        if run is not None:
            if index in self.resume_errors:
                run.resume_error = self.resume_errors[index]
            else:
                run.task_uuid = self.task_uuid
                run.resumed = run.from_task is not None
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


def _config(tmp_path, persona_dir, **kw) -> PersonaTurnConfig:
    kw.setdefault("persona", "alpha")
    return PersonaTurnConfig(
        persona_dir=persona_dir,
        jobs_dir=tmp_path / "jobs",
        exec_done_dir=tmp_path / "done",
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


def _turn(text="hello there", conv=CONV, **kw) -> TurnInput:
    return TurnInput(conversation_id=conv, text=text, **kw)


def _rewrite(**kw) -> RewriteRequest:
    kw.setdefault("fallback", "fallback text")
    return RewriteRequest(addendum=ADDENDUM, **kw)


def _ask_once(text: str, request: RewriteRequest):
    """postprocess: rewrite the first raw reply, accept the next."""

    def post(turn, content):
        return request if content == "raw" else f"post:{content}"

    return post


MODES = pytest.mark.parametrize("mode", ["fresh", "resume"])


# --- 1. session key -------------------------------------------------------------


def test_resume_does_not_continue_a_session_saved_for_another_model(tmp_path, persona_dir):
    fake = Enqueue(replies=[(True, "first"), (True, "second")])
    config = _config(tmp_path, persona_dir, session_mode="resume")
    handler = _handler(config, fake)

    handler.handle(_turn("one"))
    _write_persona(persona_dir, "alpha", model="model-two")
    handler.handle(_turn("two"))

    assert fake.calls[1].from_task is None
    assert fake.calls[1].model == "model-two"
    assert "Body of alpha" in fake.calls[1].prompt


# --- 2. rewrite and fallback ----------------------------------------------------


@MODES
@pytest.mark.parametrize("use_then", [False, True])
def test_rewrite_reruns_job_and_reply_comes_from_then_or_postprocess(
    tmp_path, persona_dir, mode, use_then
):
    fake = Enqueue(replies=[(True, "raw"), (True, "second")])
    request = _rewrite(then=(lambda turn, c: f"then:{c}") if use_then else None)
    handler = _handler(
        _config(tmp_path, persona_dir, session_mode=mode, max_rewrites=1),
        fake,
        postprocess=_ask_once("", request),
    )

    result = handler.handle(_turn())

    assert result.text == ("then:second" if use_then else "post:second")
    assert len(fake.calls) == 2
    assert fake.calls[1].prompt.endswith(ADDENDUM)
    assert fake.calls[1].key != fake.calls[0].key
    if mode == "resume":
        assert fake.calls[0].from_task is None
        assert fake.calls[1].from_task == fake.calls[0].from_task


def test_resume_rewrite_reuses_the_session_of_the_first_run(tmp_path, persona_dir):
    fake = Enqueue(replies=[(True, "first"), (True, "raw"), (True, "second")])
    asked = _ask_once("", _rewrite())
    handler = _handler(
        _config(tmp_path, persona_dir, session_mode="resume", max_rewrites=1),
        fake,
        postprocess=lambda turn, c: asked(turn, c),
    )

    handler.handle(_turn("one"))
    result = handler.handle(_turn("two"))

    assert [c.from_task for c in fake.calls] == [None, "uuid-1", "uuid-1"]
    assert result.text == "post:second"


def _fallbacks():
    return [
        ("text", "fallback text", "fallback text"),
        ("result", TurnResult(kind="reply", text="from result"), "from result"),
        ("func-text", lambda: "from func", "from func"),
        (
            "func-result",
            lambda: TurnResult(kind="reply", text="from func result"),
            "from func result",
        ),
    ]


@MODES
@pytest.mark.parametrize("fb,expected", [(f[1], f[2]) for f in _fallbacks()], ids=[f[0] for f in _fallbacks()])
@pytest.mark.parametrize("cause", ["limit", "failed", "raised"])
def test_rewrite_that_cannot_run_returns_the_fallback(
    tmp_path, persona_dir, mode, fb, expected, cause
):
    fake = Enqueue(
        replies=[(True, "raw"), (False, "boom")] if cause == "failed" else [(True, "raw")],
        raise_on={1: MltgntError("job failed", code="JOB_X")} if cause == "raised" else {},
    )
    handler = _handler(
        _config(
            tmp_path,
            persona_dir,
            session_mode=mode,
            max_rewrites=0 if cause == "limit" else 1,
        ),
        fake,
        postprocess=_ask_once("", _rewrite(fallback=fb)),
    )

    result = handler.handle(_turn())

    assert result.text == expected
    assert len(fake.calls) == (1 if cause == "limit" else 2)


# --- 3. memory ------------------------------------------------------------------


def _seed(memory, thread, peer, text):
    (memory.chat_memory_dir / "alpha").mkdir(parents=True, exist_ok=True)
    assert append_turn_episodes(
        memory,
        "alpha",
        user_text=text,
        assistant_text=f"answer {text}",
        space_id="space-a",
        thread_key=thread,
        message_id=f"m-{text}",
        timestamp=format_timestamp(datetime(2026, 1, 2, 1, 0, tzinfo=UTC)),
        peer=peer,
    )


@pytest.mark.parametrize(
    "scope,expect_mine,expect_other_peer",
    [("persona", True, True), ("peer", True, False)],
)
def test_recent_scope_selects_entries_from_other_threads(
    tmp_path, persona_dir, memory, scope, expect_mine, expect_other_peer
):
    _seed(memory, "thread-2", "user-me", "mine-entry")
    _seed(memory, "thread-3", "user-other", "other-entry")
    fake = Enqueue()
    handler = _handler(
        _config(tmp_path, persona_dir, memory=memory, recent_scope=scope), fake
    )

    handler.handle(_turn(author_id="user-me"))

    prompt = fake.calls[0].prompt
    assert ("mine-entry" in prompt) is expect_mine
    assert ("other-entry" in prompt) is expect_other_peer


def test_default_scope_leaves_out_other_threads(tmp_path, persona_dir, memory):
    _seed(memory, "thread-2", "user-me", "mine-entry")
    fake = Enqueue()
    handler = _handler(_config(tmp_path, persona_dir, memory=memory), fake)

    handler.handle(_turn(author_id="user-me"))

    assert "mine-entry" not in fake.calls[0].prompt


def test_unreadable_memory_does_not_stop_the_turn(tmp_path, persona_dir, memory):
    (memory.chat_memory_dir / "alpha" / "episodes.jsonl").mkdir(parents=True)
    fake = Enqueue()
    handler = _handler(
        _config(tmp_path, persona_dir, memory=memory, recent_scope="persona"), fake
    )

    result = handler.handle(_turn("still here"))

    assert result.text == "raw"
    assert "still here" in fake.calls[0].prompt


# --- 4. persona by space --------------------------------------------------------


def test_persona_by_space_picks_mapped_persona_or_default(tmp_path, persona_dir):
    _write_persona(persona_dir, "beta")
    fake = Enqueue()
    config = _config(
        tmp_path, persona_dir, persona="alpha", persona_by_space={"space-b": "beta"}
    )
    handler = _handler(config, fake)

    handler.handle(_turn(conv="space-b:thread-1"))
    handler.handle(_turn(conv="space-c:thread-1"))

    assert [c.persona_name for c in fake.calls] == ["beta", "alpha"]


def test_unlisted_space_without_default_persona_is_a_config_error(tmp_path, persona_dir):
    _write_persona(persona_dir, "beta")
    fake = Enqueue()
    config = _config(tmp_path, persona_dir, persona=None, persona_by_space={"space-b": "beta"})
    handler = _handler(config, fake)

    with pytest.raises(ConfigError, match="space-z"):
        handler.handle(_turn(conv="space-z:thread-1"))
    assert fake.calls == []


def test_resolve_space_hook_decides_the_persona_space(tmp_path, persona_dir):
    _write_persona(persona_dir, "beta")
    fake = Enqueue()
    config = _config(tmp_path, persona_dir, persona_by_space={"custom": "beta"})
    handler = _handler(config, fake, resolve_space=lambda turn: ("custom", "t"))

    handler.handle(_turn())

    assert fake.calls[0].persona_name == "beta"


# --- 5. job arguments -----------------------------------------------------------


@MODES
def test_job_gets_persona_engine_model_and_timeout(tmp_path, persona_dir, mode):
    fake = Enqueue()
    handler = _handler(
        _config(tmp_path, persona_dir, session_mode=mode, timeout_sec=42), fake
    )

    handler.handle(_turn())

    call = fake.calls[0]
    assert (call.engine, call.model, call.timeout) == ("claude", "model-one", 42)


# --- 6. errors ------------------------------------------------------------------


@MODES
def test_enqueue_error_becomes_reply_with_code(tmp_path, persona_dir, mode):
    fake = Enqueue(raise_on={0: MltgntError("job failed", code="JOB_X")})
    handler = _handler(_config(tmp_path, persona_dir, session_mode=mode), fake)

    result = handler.handle(_turn())

    assert result.kind == "reply"
    assert "JOB_X" in result.text
    assert result.error == "JOB_X"


@MODES
def test_enqueue_error_goes_to_on_error_hook(tmp_path, persona_dir, mode):
    fake = Enqueue(raise_on={0: MltgntError("job failed", code="JOB_X")})
    seen: list[str] = []

    def on_error(turn, code):
        seen.append(code)
        return TurnResult(kind="reply", text="handled")

    handler = _handler(
        _config(tmp_path, persona_dir, session_mode=mode), fake, on_error=on_error
    )

    result = handler.handle(_turn())
    assert result.text == "handled"
    assert result.error == "JOB_X"
    assert seen == ["JOB_X"]


def test_resume_enqueue_error_on_resumed_run_reports_code(tmp_path, persona_dir):
    fake = Enqueue(raise_on={1: MltgntError("job failed", code="JOB_X")})
    handler = _handler(_config(tmp_path, persona_dir, session_mode="resume"), fake)

    handler.handle(_turn("one"))
    result = handler.handle(_turn("two"))

    assert "JOB_X" in result.text
    assert result.error == "JOB_X"


@pytest.mark.parametrize("with_hook", [False, True])
def test_resume_enqueue_error_on_fresh_retry_reports_code(tmp_path, persona_dir, with_hook):
    fake = Enqueue(
        resume_errors={1: ghdag_bridge.RESUME_UNAVAILABLE},
        raise_on={2: MltgntError("job failed", code="JOB_Y")},
    )
    hooks = {"on_error": lambda turn, code: TurnResult(kind="reply", text=f"h:{code}")} if with_hook else {}
    handler = _handler(
        _config(tmp_path, persona_dir, session_mode="resume"), fake, **hooks
    )

    handler.handle(_turn("one"))
    result = handler.handle(_turn("two"))

    assert result.text == ("h:JOB_Y" if with_hook else "(error: JOB_Y)")
    assert result.error == "JOB_Y"
    assert fake.calls[2].from_task is None


def test_resume_job_failure_with_empty_content_reports_generic_error(tmp_path, persona_dir):
    fake = Enqueue(replies=[(False, "")])
    handler = _handler(_config(tmp_path, persona_dir, session_mode="resume"), fake)

    result = handler.handle(_turn())

    assert result.kind == "reply"
    assert result.text
    assert result.error == "FAILED"


def test_resumed_prompt_carries_extend_prompt_text(tmp_path, persona_dir):
    fake = Enqueue(replies=[(True, "first"), (True, "second")])
    handler = _handler(
        _config(tmp_path, persona_dir, session_mode="resume"),
        fake,
        extend_prompt=lambda turn: "EXTRA-CONTEXT",
    )

    handler.handle(_turn("one"))
    handler.handle(_turn("two"))

    assert fake.calls[1].from_task == "uuid-1"
    assert "EXTRA-CONTEXT" in fake.calls[1].prompt


def _ctx_skill(tmp_path, counter):
    host = tmp_path / "host"
    skill_dir = host / "skills" / "ctx-skill"
    skill_dir.mkdir(parents=True)
    (tmp_path / "notes").mkdir(exist_ok=True)
    mltgnt.config.set_host_roots(HostRoots(notes=tmp_path / "notes", host=host))
    script = skill_dir / "scripts" / "ctx.py"
    script.parent.mkdir()
    script.write_text(
        f"with open({str(counter)!r}, 'a') as f:\n    f.write('x' + chr(10))\n"
        "print('CTX-A')\n",
        encoding="utf-8",
    )
    (skill_dir / "SKILL.md").write_text(
        "---\nname: ctx-skill\ndescription: d\nside_effects: {}\nturn_context:\n"
        f"  run: [{sys.executable}, scripts/ctx.py]\n---\nBody.\n",
        encoding="utf-8",
    )


def test_resumed_prompt_carries_turn_context_text(tmp_path, persona_dir):
    counter = tmp_path / "count"
    _ctx_skill(tmp_path, counter)
    fake = Enqueue(replies=[(True, "first"), (True, "second")])
    handler = _handler(_config(tmp_path, persona_dir, session_mode="resume"), fake)

    handler.handle(_turn("one"))
    handler.handle(_turn("two"))

    assert fake.calls[1].from_task == "uuid-1"
    assert "CTX-A" in fake.calls[1].prompt


def test_resume_fallback_runs_turn_context_once(tmp_path, persona_dir):
    counter = tmp_path / "count"
    _ctx_skill(tmp_path, counter)
    fake = Enqueue(resume_errors={1: ghdag_bridge.RESUME_UNAVAILABLE})
    handler = _handler(_config(tmp_path, persona_dir, session_mode="resume"), fake)

    handler.handle(_turn("one"))
    counter.unlink()
    handler.handle(_turn("two"))

    assert len(fake.calls) == 3
    assert fake.calls[2].from_task is None
    assert "CTX-A" in fake.calls[2].prompt
    assert len(counter.read_text().splitlines()) == 1


def _extra_skill(tmp_path, name):
    d = tmp_path / "host" / "skills" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: d\nturn_context:\n"
        f"  run: [echo, CTX-{name}]\n---\nBody.\n",
        encoding="utf-8",
    )


def test_resumed_turn_context_skills_filter(tmp_path, persona_dir):
    _ctx_skill(tmp_path, tmp_path / "count")
    _extra_skill(tmp_path, "other")
    fake = Enqueue(replies=[(True, "first"), (True, "second")])
    handler = _handler(
        _config(tmp_path, persona_dir, session_mode="resume"),
        fake,
        turn_context_skills={"other"},
    )

    handler.handle(_turn("one"))
    handler.handle(_turn("two"))

    assert fake.calls[1].from_task == "uuid-1"
    assert "CTX-other" in fake.calls[1].prompt
    assert "CTX-A" not in fake.calls[1].prompt


def test_resumed_turn_context_env_and_fallback_once(tmp_path, persona_dir):
    counter = tmp_path / "count"
    _ctx_skill(tmp_path, counter)
    script = tmp_path / "host" / "skills" / "ctx-skill" / "scripts" / "ctx.py"
    script.write_text(
        f"import os\nwith open({str(counter)!r}, 'a') as f:\n    f.write('x' + chr(10))\n"
        "print('ENV', os.environ['MLTGNT_CONVERSATION_ID'], os.environ['MLTGNT_PERSONA'])\n",
        encoding="utf-8",
    )
    fake = Enqueue(resume_errors={1: ghdag_bridge.RESUME_UNAVAILABLE})
    handler = _handler(
        _config(tmp_path, persona_dir, session_mode="resume"),
        fake,
        turn_context_skills={"ctx-skill"},
    )

    handler.handle(_turn("one"))
    counter.unlink()
    handler.handle(_turn("two"))

    assert fake.calls[2].from_task is None
    assert f"ENV {CONV} alpha" in fake.calls[2].prompt
    assert len(counter.read_text().splitlines()) == 1


# --- attachments ----------------------------------------------------------------


def _att_turn(text="hello there"):
    from mltgnt.interfaces.turn import Attachment

    return _turn(
        text,
        attachments=(
            Attachment(name="a.png", uri="file:///a.png"),
            Attachment(name="b.png", uri=None),
        ),
    )


_ATT_LINES = ("- a.png: file:///a.png", "- b.png: could not be read")


def _has_block(prompt: str) -> bool:
    return all(line in prompt.splitlines() for line in _ATT_LINES)


def test_resumed_prompt_carries_the_attachment_block(tmp_path, persona_dir):
    fake = Enqueue(replies=[(True, "first"), (True, "second")])
    handler = _handler(
        _config(tmp_path, persona_dir, session_mode="resume"),
        fake,
        extend_prompt=lambda turn: "EXTRA-CONTEXT",
    )
    handler.handle(_turn("one"))
    handler.handle(_att_turn("two"))

    assert fake.calls[1].from_task == "uuid-1"
    prompt = fake.calls[1].prompt
    assert _has_block(prompt)
    assert prompt.index("two") < prompt.index("Attachments sent") < prompt.index("EXTRA-CONTEXT")


def test_fresh_retry_after_failed_resume_carries_the_attachment_block(tmp_path, persona_dir):
    fake = Enqueue(
        replies=[(True, "first"), (True, "second")],
        resume_errors={1: "RESUME_UNAVAILABLE"},
    )
    handler = _handler(_config(tmp_path, persona_dir, session_mode="resume"), fake)
    handler.handle(_turn("one"))
    handler.handle(_att_turn("two"))

    assert [c.from_task for c in fake.calls][1] == "uuid-1"
    assert len(fake.calls) == 3
    assert fake.calls[2].from_task is None
    assert _has_block(fake.calls[1].prompt)
    assert _has_block(fake.calls[2].prompt)


@MODES
def test_rewrite_rerun_carries_the_attachment_block(tmp_path, persona_dir, mode):
    fake = Enqueue(replies=[(True, "raw"), (True, "second")])
    handler = _handler(
        _config(tmp_path, persona_dir, session_mode=mode, max_rewrites=1),
        fake,
        postprocess=_ask_once("", _rewrite()),
    )
    handler.handle(_att_turn())

    assert len(fake.calls) == 2
    assert _has_block(fake.calls[0].prompt)
    assert _has_block(fake.calls[1].prompt)
    assert fake.calls[1].prompt.endswith(ADDENDUM)

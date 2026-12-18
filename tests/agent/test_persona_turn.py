"""PersonaTurnHandler — standard one-turn flow (#7434)."""
from __future__ import annotations

import logging
import re
import textwrap
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from ghdag.llm import Permission

from mltgnt.agent import turn_session
from mltgnt.agent.persona_turn import (
    PersonaTurnConfig,
    PersonaTurnHandler,
    RewriteRequest,
)
from mltgnt.bridges import ghdag_bridge
from mltgnt.conversation import session_store as conversation_session_store
from mltgnt.conversation.session_store import (
    TurnSessionRecord,
    load_turn_session,
)
from mltgnt.config import MemoryConfig
from mltgnt.interfaces.turn import HistoryMessage, TurnInput, TurnResult
from mltgnt.memory import MemoryEntry, MemoryRef, entry_to_json, parse_jsonl
from mltgnt.memory.context import TRUNCATED_MARK, recent_episodes_text
from mltgnt.memory.turn_records import direct_dedupe_base

PERSONA_CONTENT = textwrap.dedent("""\
    ---
    persona:
      name: persona-a
    ops:
      engine: claude
      model: claude-sonnet-4-6
    ---

    ## Basic information

    persona-a is a test persona.

    ## Values

    Curious.

    ## Reaction patterns

    Answers questions.

    ## Tone

    Friendly.

    ## Output format

    Be concise.
""")


def _persona_dir(tmp_path: Path) -> Path:
    d = tmp_path / "agents"
    d.mkdir(exist_ok=True)
    (d / "persona-a.md").write_text(PERSONA_CONTENT, encoding="utf-8")
    return d


def _memory_dir(tmp_path: Path) -> Path:
    d = tmp_path / "memory" / "persona-a"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _turn_config(tmp_path: Path, **overrides: object) -> PersonaTurnConfig:
    jobs = tmp_path / "jobs"
    jobs.mkdir(exist_ok=True)
    (jobs / "done").mkdir(exist_ok=True)
    base = dict(
        persona_dir=tmp_path / "agents",
        jobs_dir=jobs,
        exec_done_dir=jobs / "done",
        memory=MemoryConfig(chat_dir=tmp_path, chat_memory_dir=tmp_path / "memory"),
    )
    base.update(overrides)
    return PersonaTurnConfig(**base)


def _episode(
    space: str,
    thread: str,
    message_id: str,
    role: str,
    content: str,
    *,
    peer: str | None = None,
) -> MemoryEntry:
    key = f"{direct_dedupe_base(space, thread, message_id)}:{role}"
    return MemoryEntry(
        ts=datetime(2026, 11, 19, 10, 0, tzinfo=UTC),
        role=role,
        content=content,
        source="direct",
        key=key,
        ref=MemoryRef(space=space, thread=thread, message=message_id),
        peer=peer,
    )


def _write_episodes(path: Path, entries: list[MemoryEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _mark_store(path.parent.parent)
    path.write_text("".join(entry_to_json(e) + "\n" for e in entries), encoding="utf-8")


def _mark_store(store_dir: Path) -> None:
    """Mark ``store_dir`` as a memory format version 2 store."""
    store_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / ".memory-format.json").write_text('{"version": 2}', encoding="utf-8")


def _handler(
    tmp_path: Path,
    *,
    enqueue,
    instruction: str | None = None,
    extend_prompt=None,
    postprocess=None,
    before_llm=None,
    on_error=None,
    should_record=None,
    episode_id=None,
    resolve_space=None,
    now=None,
    memory_dir: bool = True,
    **config_kw: object,
) -> PersonaTurnHandler:
    _persona_dir(tmp_path)
    if memory_dir:
        _memory_dir(tmp_path)
    fixed = datetime(2026, 11, 19, 12, 0)
    clock = now or (lambda: fixed)
    return PersonaTurnHandler(
        _turn_config(tmp_path, **config_kw),
        resolve_persona=lambda _turn: "persona-a",
        instruction=instruction,
        extend_prompt=extend_prompt,
        postprocess=postprocess,
        before_llm=before_llm,
        on_error=on_error,
        should_record=should_record,
        episode_id=episode_id,
        resolve_space=resolve_space,
        enqueue=enqueue,
        now=clock,
    )


def _history_text(index: int, *, width: int = 1000) -> str:
    tag = f"H{index:02d}"
    pad = width - len(tag)
    assert pad >= 0
    return tag + ("x" * pad)


def test_history_fits_newest_within_total_chars(tmp_path: Path) -> None:
    """Issue #10307 AC1."""
    prompts: list[str] = []

    def enqueue(prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        prompts.append(prompt)
        return True, "ok"

    history = tuple(
        HistoryMessage(role="user" if i % 2 == 0 else "assistant", text=_history_text(i))
        for i in range(20)
    )
    handler = _handler(tmp_path, enqueue=enqueue, history_turns=20, memory_dir=False)
    handler.handle(
        TurnInput(conversation_id="C1:1.0", text="current", history=history),
    )
    prompt = prompts[0]
    for i in range(14):
        assert _history_text(i) not in prompt
    for i in range(14, 20):
        assert _history_text(i) in prompt
    assert prompt.index(_history_text(14)) < prompt.index(_history_text(19))


def test_history_entry_over_limit_is_truncated_with_mark(tmp_path: Path) -> None:
    """Issue #10307 AC2."""
    prompts: list[str] = []
    body = "y" * 5000

    def enqueue(prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        prompts.append(prompt)
        return True, "ok"

    handler = _handler(tmp_path, enqueue=enqueue, memory_dir=False)
    handler.handle(
        TurnInput(
            conversation_id="C1:1.0",
            text="current",
            history=(HistoryMessage(role="user", text=body),),
        ),
    )
    prompt = prompts[0]
    truncated = "y" * 1200 + TRUNCATED_MARK
    assert truncated in prompt
    assert body[1200:] not in prompt


def test_long_newest_entry_counts_after_truncation(tmp_path: Path) -> None:
    """Issue #10307 AC3."""
    prompts: list[str] = []
    newest = "z" * 10_000
    prior = [_history_text(i) for i in range(3)]

    def enqueue(prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        prompts.append(prompt)
        return True, "ok"

    history = tuple(
        [HistoryMessage(role="user", text=t) for t in prior]
        + [HistoryMessage(role="assistant", text=newest)]
    )
    handler = _handler(tmp_path, enqueue=enqueue, memory_dir=False)
    handler.handle(
        TurnInput(conversation_id="C1:1.0", text="current", history=history),
    )
    prompt = prompts[0]
    for t in prior:
        assert t in prompt
    assert "z" * 1200 + TRUNCATED_MARK in prompt
    assert "z" * 1201 not in prompt


def test_turn_text_and_core_not_truncated(tmp_path: Path) -> None:
    """Issue #10307 AC5."""
    import json

    mem = _memory_dir(tmp_path)
    entry = {
        "id": "m_2026-11-19_0001",
        "ts": "2026-11-19T00:00:00+00:00",
        "kind": "caveat",
        "content": "core-fact-unchanged",
        "subject": "test",
        "source": "test",
        "status": "active",
    }
    _mark_store(mem.parent)
    (mem / "semantic.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")
    turn_body = "T" * 10_000
    prompts: list[str] = []

    def enqueue(prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        prompts.append(prompt)
        return True, "ok"

    handler = _handler(tmp_path, enqueue=enqueue, core_heading="## CORE")
    handler.handle(TurnInput(conversation_id="C1:1.0", text=turn_body))

    prompt = prompts[0]
    assert turn_body in prompt
    assert "## CORE" in prompt
    assert "core-fact-unchanged" in prompt


def test_handle_builds_prompt_in_order_and_returns_reply(tmp_path: Path) -> None:
    captured: list[str] = []

    def enqueue(prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        captured.append(prompt)
        return True, "model reply"

    handler = _handler(tmp_path, enqueue=enqueue, instruction="Reply briefly.")
    turn = TurnInput(
        conversation_id="C1:1.0",
        text="current message",
        history=(
            HistoryMessage(role="user", text="history one"),
            HistoryMessage(role="assistant", text="history two"),
        ),
    )

    result = handler.handle(turn)

    assert result == TurnResult(kind="reply", text="model reply")
    prompt = captured[0]
    assert prompt.index("history one") < prompt.index("history two")
    assert prompt.index("history two") < prompt.index("current message")
    assert prompt.index("current message") < prompt.index("Reply briefly.")


def test_recent_scope_thread_peer_persona(tmp_path: Path) -> None:
    mem = _memory_dir(tmp_path)
    _write_episodes(
        mem / "episodes.jsonl",
        [
            _episode("C1", "thread-alice", "a1", "user", "alice-only-body", peer="alice"),
            _episode("C1", "thread-bob", "b1", "user", "bob-only-body", peer="bob"),
        ],
    )
    _persona_dir(tmp_path)
    fixed = datetime(2026, 11, 19, 12, 0)

    def make_handler(scope: str) -> tuple[PersonaTurnHandler, list[str]]:
        prompts: list[str] = []

        def enqueue(prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
            prompts.append(prompt)
            return True, "ok"

        handler = PersonaTurnHandler(
            _turn_config(tmp_path, recent_scope=scope),
            resolve_persona=lambda _t: "persona-a",
            enqueue=enqueue,
            now=lambda: fixed,
        )
        return handler, prompts

    for scope, author, expect_alice, expect_bob in (
        ("thread", "alice", False, False),
        ("peer", "alice", True, False),
        ("persona", "alice", True, True),
    ):
        handler, prompts = make_handler(scope)
        handler.handle(
            TurnInput(conversation_id="C1:1.0", text="hello", author_id=author),
        )
        prompt = prompts[0]
        assert ("alice-only-body" in prompt) == expect_alice, scope
        assert ("bob-only-body" in prompt) == expect_bob, scope

    handler, prompts = make_handler("peer")
    handler.handle(TurnInput(conversation_id="C1:1.0", text="hello", author_id=None))
    prompt = prompts[0]
    assert "alice-only-body" not in prompt
    assert "bob-only-body" not in prompt


def test_episode_is_recorded_with_peer(tmp_path: Path) -> None:
    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "assistant line"

    handler = _handler(tmp_path, enqueue=enqueue)
    handler.handle(
        TurnInput(conversation_id="C1:1.0", text="user line", author_id="alice"),
    )

    path = tmp_path / "memory" / "persona-a" / "episodes.jsonl"
    entries = parse_jsonl(path)
    assert len(entries) == 2
    assert entries[0].content == "user line"
    assert entries[1].content == "assistant line"
    assert all(e.peer == "alice" for e in entries)


def test_failed_job_returns_error_and_records_nothing(tmp_path: Path) -> None:
    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return False, "timeout (300s)"

    handler = _handler(tmp_path, enqueue=enqueue)
    result = handler.handle(
        TurnInput(conversation_id="C1:1.0", text="user line", author_id="alice"),
    )

    assert result == TurnResult(kind="reply", text="(error: timeout (300s))")
    assert not (tmp_path / "memory" / "persona-a" / "episodes.jsonl").exists()


def test_postprocess_can_replace_the_result(tmp_path: Path) -> None:
    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "raw reply"

    def postprocess(_turn: TurnInput, _text: str) -> TurnResult:
        return TurnResult(kind="reply", text="X", reaction="eyes")

    handler = _handler(tmp_path, enqueue=enqueue, postprocess=postprocess)
    result = handler.handle(
        TurnInput(conversation_id="C1:1.0", text="user line", author_id="alice"),
    )

    assert result == TurnResult(kind="reply", text="X", reaction="eyes")
    entries = parse_jsonl(tmp_path / "memory" / "persona-a" / "episodes.jsonl")
    assert entries[1].content == "X"


def test_handle_uses_host_default_engine_when_persona_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #8544 AC5."""
    d = tmp_path / "agents"
    d.mkdir(exist_ok=True)
    no_engine = textwrap.dedent("""\
        ---
        persona:
          name: persona-noengine
        ---

        ## Basic information

        persona-noengine is a test persona.

        ## Values

        Curious.

        ## Reaction patterns

        Answers questions.

        ## Tone

        Friendly.

        ## Output format

        Be concise.
    """)
    (d / "persona-noengine.md").write_text(no_engine, encoding="utf-8")
    _memory_dir(tmp_path)
    engines: list[str] = []

    def enqueue(_prompt: str, engine: str, *_args, **_kwargs) -> tuple[bool, str]:
        engines.append(engine)
        return True, "ok"

    monkeypatch.setenv("MLTGNT_DEFAULT_ENGINE", "cursor")
    handler = PersonaTurnHandler(
        _turn_config(tmp_path),
        resolve_persona=lambda _turn: "persona-noengine",
        enqueue=enqueue,
    )
    handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert engines == ["cursor"]


def test_before_llm_result_skips_llm_and_memory(tmp_path: Path) -> None:
    """Issue #9333 AC1."""
    calls: list[str] = []

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        calls.append("llm")
        return True, "nope"

    def before_llm(_turn: TurnInput) -> TurnResult:
        return TurnResult(kind="reply", text="stop")

    handler = _handler(tmp_path, enqueue=enqueue, before_llm=before_llm)
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result == TurnResult(kind="reply", text="stop")
    assert calls == []
    assert not (tmp_path / "memory" / "persona-a" / "episodes.jsonl").exists()


def test_rewrite_request_runs_llm_again_with_addendum(tmp_path: Path) -> None:
    """Issue #9333 AC2."""
    prompts: list[str] = []
    keys: list[str] = []
    phase = {"n": 0}

    def enqueue(prompt: str, *_args, **kwargs) -> tuple[bool, str]:
        prompts.append(prompt)
        key = _args[3] if len(_args) > 3 else kwargs.get("idempotency_key")
        if key is not None:
            keys.append(str(key))
        return True, "body"

    def postprocess(_turn: TurnInput, _text: str):
        phase["n"] += 1
        if phase["n"] == 1:
            return RewriteRequest(addendum="\nFIX", fallback="fb")
        return "ok"

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        postprocess=postprocess,
        max_rewrites=1,
    )
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result == TurnResult(kind="reply", text="ok")
    assert len(prompts) == 2
    assert prompts[1] == prompts[0] + "\nFIX"
    assert keys[1].endswith(":r1")


def test_rewrite_request_over_limit_returns_fallback(tmp_path: Path) -> None:
    """Issue #9333 AC3."""
    calls: list[str] = []

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        calls.append("llm")
        return True, "x"

    def postprocess(_turn: TurnInput, _text: str) -> RewriteRequest:
        return RewriteRequest(addendum="x", fallback="fb")

    handler = _handler(tmp_path, enqueue=enqueue, postprocess=postprocess)
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result == TurnResult(kind="reply", text="fb")
    assert calls == ["llm"]


def test_failed_rewrite_job_returns_fallback(tmp_path: Path) -> None:
    """Issue #9333 AC4."""
    calls = {"n": 0}
    errors: list[str] = []

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        calls["n"] += 1
        if calls["n"] == 1:
            return True, "first"
        return False, "timeout"

    def postprocess(_turn: TurnInput, _text: str) -> RewriteRequest:
        return RewriteRequest(addendum="\nFIX", fallback="fb")

    def on_error(_turn: TurnInput, msg: str) -> TurnResult | None:
        errors.append(msg)
        return TurnResult(kind="reply", text="E")

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        postprocess=postprocess,
        on_error=on_error,
        max_rewrites=1,
    )
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result == TurnResult(kind="reply", text="fb")
    assert errors == []


def test_on_error_result_replaces_error_reply(tmp_path: Path) -> None:
    """Issue #9333 AC5."""
    seen: list[str] = []

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return False, "timeout (300s)"

    def on_error(_turn: TurnInput, msg: str) -> TurnResult:
        seen.append(msg)
        return TurnResult(kind="reply", text="E")

    handler = _handler(tmp_path, enqueue=enqueue, on_error=on_error)
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result == TurnResult(kind="reply", text="E")
    assert seen == ["timeout (300s)"]


def test_on_error_none_keeps_error_reply(tmp_path: Path) -> None:
    """Issue #9333 AC6."""

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return False, "timeout (300s)"

    def on_error(_turn: TurnInput, _msg: str) -> None:
        return None

    handler = _handler(tmp_path, enqueue=enqueue, on_error=on_error)
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result == TurnResult(kind="reply", text="(error: timeout (300s))")


def test_should_record_false_skips_episode(tmp_path: Path) -> None:

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "reply"

    def should_record(_turn: TurnInput, _text: str) -> bool:
        return False

    handler = _handler(tmp_path, enqueue=enqueue, should_record=should_record)
    result = handler.handle(
        TurnInput(conversation_id="C1:1.0", text="user line", author_id="alice"),
    )

    assert result == TurnResult(kind="reply", text="reply")
    assert not (tmp_path / "memory" / "persona-a" / "episodes.jsonl").exists()


def test_episode_id_is_used_as_message_id(tmp_path: Path) -> None:

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "assistant line"

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        episode_id=lambda _turn: "m-1",
    )
    handler.handle(
        TurnInput(conversation_id="C1:1.0", text="user line", author_id="alice"),
    )

    entries = parse_jsonl(tmp_path / "memory" / "persona-a" / "episodes.jsonl")
    expected_base = direct_dedupe_base("C1", "1.0", "m-1")
    assert all((e.key or "").startswith(f"{expected_base}:") for e in entries)
    assert all(e.ref == MemoryRef(space="C1", thread="1.0", message="m-1") for e in entries)


def test_resolve_space_handles_id_without_colon(tmp_path: Path) -> None:
    mem = _memory_dir(tmp_path)
    _write_episodes(
        mem / "episodes.jsonl",
        [_episode("S", "T", "e1", "user", "space-bound-body", peer="alice")],
    )
    _persona_dir(tmp_path)
    prompts: list[str] = []

    def enqueue(prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        prompts.append(prompt)
        return True, "ok"

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        resolve_space=lambda _turn: ("S", "T"),
        thread_tail_entries=5,
    )
    handler.handle(
        TurnInput(conversation_id="no-colon", text="hello", author_id="alice"),
    )

    assert "space-bound-body" in prompts[0]
    entries = parse_jsonl(mem / "episodes.jsonl")
    assert entries[-2].content == "hello"
    assert entries[-1].content == "ok"
    assert all(e.same_thread("S", "T") for e in entries[-2:])


def test_memory_headings_are_passed_from_config(tmp_path: Path) -> None:
    import json

    mem = _memory_dir(tmp_path)
    entry = {
        "id": "m_2026-11-19_0001",
        "ts": "2026-11-19T00:00:00+00:00",
        "kind": "caveat",
        "content": "core-fact",
        "subject": "test",
        "source": "test",
        "status": "active",
    }
    _mark_store(mem.parent)
    (mem / "semantic.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")
    prompts: list[str] = []

    def enqueue(prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        prompts.append(prompt)
        return True, "ok"

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        core_heading="## CORE",
    )
    handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    prompt = prompts[0]
    assert "## CORE" in prompt
    assert "core-fact" in prompt
    assert "## Memory (core)" not in prompt


def test_missing_memory_dir_is_created_and_read(tmp_path: Path) -> None:
    _persona_dir(tmp_path)
    jobs = tmp_path / "jobs"
    jobs.mkdir(exist_ok=True)
    (jobs / "done").mkdir(exist_ok=True)

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "saved"

    handler = PersonaTurnHandler(
        PersonaTurnConfig(
            persona_dir=tmp_path / "agents",
            jobs_dir=jobs,
            exec_done_dir=jobs / "done",
            memory=MemoryConfig(chat_dir=tmp_path, chat_memory_dir=tmp_path / "memory"),
        ),
        resolve_persona=lambda _turn: "persona-a",
        enqueue=enqueue,
        now=lambda: datetime(2026, 11, 19, 12, 0),
    )
    mem_dir = tmp_path / "memory" / "persona-a"
    assert not mem_dir.exists()
    handler.handle(TurnInput(conversation_id="C1:1.0", text="user"))

    assert mem_dir.is_dir()
    entries = parse_jsonl(mem_dir / "episodes.jsonl")
    assert len(entries) == 2


def test_episode_append_false_logs_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Issue #10208 AC4: episode append returning False logs ERROR once."""
    from mltgnt.agent import persona_turn as persona_turn_module

    def append_returns_false(*_args, **_kwargs) -> bool:
        return False

    monkeypatch.setattr(
        persona_turn_module, "append_turn_episodes", append_returns_false
    )

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "assistant reply"

    handler = _handler(tmp_path, enqueue=enqueue)
    with caplog.at_level(logging.ERROR, logger="mltgnt.agent.persona_turn"):
        handler.handle(TurnInput(conversation_id="C1:1.0", text="user text"))

    errors = [
        r
        for r in caplog.records
        if "[persona_turn] episode append" in r.message
    ]
    assert len(errors) == 1
    assert errors[0].levelname == "ERROR"


def test_memory_context_error_runs_without_memory(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mem = _memory_dir(tmp_path)

    class BadClock:
        def __init__(self, inner: datetime) -> None:
            self._inner = inner

        def isoformat(self, *args, **kwargs) -> str:
            return self._inner.isoformat(*args, **kwargs)

        def __sub__(self, other: object) -> datetime:
            raise RuntimeError("broken clock")

    prompts: list[str] = []

    def enqueue(prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        prompts.append(prompt)
        return True, "ok"

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        memory_dir=False,
        recent_scope="persona",
        now=lambda: BadClock(datetime(2026, 11, 19, 12, 0)),
    )
    _persona_dir(tmp_path)
    mem.mkdir(parents=True, exist_ok=True)

    with caplog.at_level("WARNING"):
        handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert len(prompts) == 1
    assert "## Memory" not in prompts[0]
    assert any("[persona_turn] memory context failed" in r.message for r in caplog.records)


def test_permission_is_passed_to_enqueue(tmp_path: Path) -> None:
    perm = Permission(allowed_tools=("Read",))
    seen: list[object] = []

    def enqueue(_prompt: str, *_args, permission=None, **_kwargs) -> tuple[bool, str]:
        seen.append(permission)
        return True, "ok"

    handler = _handler(tmp_path, enqueue=enqueue, permission=perm)
    handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert seen == [perm]


@pytest.mark.parametrize(
    "clock",
    [
        lambda: datetime(2026, 12, 10, 9, 25, 19),
        lambda: datetime(2026, 12, 10, 0, 25, 19, tzinfo=UTC),
    ],
)
def test_episode_timestamp_is_aware_iso_with_seconds(tmp_path: Path, clock) -> None:
    """Issue #9370 AC-6 / #9386: recorded episodes keep the turn instant, naive clocks included."""
    mem = _memory_dir(tmp_path)

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "assistant reply"

    handler = _handler(tmp_path, enqueue=enqueue, now=clock)
    handler.handle(TurnInput(conversation_id="C1:thread-a", text="user msg", author_id="alice"))

    entries = parse_jsonl(mem / "episodes.jsonl")
    now_val = clock()
    expected = now_val if now_val.tzinfo is not None else now_val.astimezone()
    assert len(entries) == 2
    for entry in entries:
        assert entry.ts.tzinfo is not None
        assert entry.ts == expected


@pytest.mark.parametrize(
    "clock",
    [
        lambda: datetime(2026, 12, 10, 9, 25, 19),
        lambda: datetime(2026, 12, 10, 0, 25, 19, tzinfo=UTC),
    ],
)
def test_recorded_turn_is_returned_by_recent_episodes(tmp_path: Path, clock) -> None:
    """Issue #9370 AC-7: persona turn episodes appear in recent_episodes_text."""
    _persona_dir(tmp_path)
    mem = _memory_dir(tmp_path)
    now_val = clock()

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "assistant reply"

    handler = PersonaTurnHandler(
        _turn_config(
            tmp_path,
            recent_scope="persona",
            thread_tail_entries=0,
        ),
        resolve_persona=lambda _turn: "persona-a",
        enqueue=enqueue,
        now=lambda: now_val,
    )
    handler.handle(
        TurnInput(
            conversation_id="C1:other-thread",
            text="cross-thread user",
            author_id="alice",
        ),
    )

    if now_val.tzinfo is not None:
        since_anchor = now_val.astimezone().replace(tzinfo=None) - timedelta(hours=1)
    else:
        since_anchor = now_val - timedelta(hours=1)
    out = recent_episodes_text(
        mem / "episodes.jsonl",
        since=since_anchor,
        max_entries=10,
        exclude_thread_key="current",
    )
    assert "cross-thread user" in out
    assert "assistant reply" in out


def test_callable_fallback_is_not_called_when_rewrite_succeeds(tmp_path: Path) -> None:
    """Issue #9372 AC1."""
    calls = {"n": 0}
    phase = {"n": 0}

    def fallback_fn() -> str:
        calls["n"] += 1
        return "should-not-run"

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "body"

    def postprocess(_turn: TurnInput, _text: str):
        phase["n"] += 1
        if phase["n"] == 1:
            return RewriteRequest(addendum="\nFIX", fallback=fallback_fn)
        return "ok"

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        postprocess=postprocess,
        max_rewrites=1,
    )
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result == TurnResult(kind="reply", text="ok")
    assert calls["n"] == 0


def test_callable_fallback_is_called_once_over_limit(tmp_path: Path) -> None:
    """Issue #9372 AC2."""
    calls = {"n": 0}

    def fallback_fn() -> str:
        calls["n"] += 1
        return "from-fn"

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "body"

    def postprocess(_turn: TurnInput, _text: str) -> RewriteRequest:
        return RewriteRequest(addendum="\nFIX", fallback=fallback_fn)

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        postprocess=postprocess,
        max_rewrites=1,
    )
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result == TurnResult(kind="reply", text="from-fn")
    assert calls["n"] == 1


def test_callable_fallback_is_called_once_on_failed_rewrite(tmp_path: Path) -> None:
    """Issue #9372 AC3."""
    calls = {"n": 0}
    llm_calls = {"n": 0}

    def fallback_fn() -> str:
        calls["n"] += 1
        return "from-fn"

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        llm_calls["n"] += 1
        if llm_calls["n"] == 1:
            return True, "first"
        return False, "timeout"

    def postprocess(_turn: TurnInput, _text: str) -> RewriteRequest:
        return RewriteRequest(addendum="\nFIX", fallback=fallback_fn)

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        postprocess=postprocess,
        max_rewrites=1,
    )
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result == TurnResult(kind="reply", text="from-fn")
    assert calls["n"] == 1


def test_rewrite_then_replaces_postprocess(tmp_path: Path) -> None:
    """Issue #9372 AC4."""
    post_calls: list[str] = []
    then_calls: list[str] = []
    phase = {"n": 0}

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "body"

    def postprocess(_turn: TurnInput, _text: str):
        post_calls.append("post")
        phase["n"] += 1
        if phase["n"] == 1:
            return RewriteRequest(
                addendum="\nFIX",
                fallback="fb",
                then=lambda _t, _c: (then_calls.append("then") or "ok"),
            )
        return "wrong"

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        postprocess=postprocess,
        max_rewrites=1,
    )
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result == TurnResult(kind="reply", text="ok")
    assert post_calls == ["post"]
    assert then_calls == ["then"]


def test_rewrite_then_chain_counts_toward_max_rewrites(tmp_path: Path) -> None:
    """Issue #9372 AC5."""
    llm_calls: list[str] = []
    chain_depth = {"n": 0}

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        llm_calls.append("llm")
        return True, f"body-{len(llm_calls)}"

    def then(_turn: TurnInput, _text: str) -> RewriteRequest:
        chain_depth["n"] += 1
        return RewriteRequest(
            addendum=f"\nR{chain_depth['n']}",
            fallback="final",
            then=then,
        )

    def postprocess(_turn: TurnInput, _text: str) -> RewriteRequest:
        return RewriteRequest(addendum="\nR0", fallback="final", then=then)

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        postprocess=postprocess,
        max_rewrites=2,
    )
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result == TurnResult(kind="reply", text="final")
    assert len(llm_calls) == 3


def test_resolve_persona_path_loads_that_file(tmp_path: Path) -> None:
    """Issue #9372 AC6."""
    agents = tmp_path / "agents"
    agents.mkdir()
    (agents / "persona-a.md").write_text(PERSONA_CONTENT, encoding="utf-8")
    custom = tmp_path / "custom"
    custom.mkdir()
    alt_content = PERSONA_CONTENT.replace("persona-a", "persona-alt")
    alt_path = custom / "persona-alt.md"
    alt_path.write_text(alt_content, encoding="utf-8")
    _memory_dir(tmp_path)

    seen: list[tuple[str, Path]] = []
    prompts: list[str] = []

    def enqueue(
        prompt: str,
        _engine: str,
        _model,
        *_args,
        persona_name=None,
        persona_dir=None,
        **_kwargs,
    ) -> tuple[bool, str]:
        prompts.append(prompt)
        if persona_name is not None and persona_dir is not None:
            seen.append((persona_name, Path(persona_dir)))
        return True, "ok"

    handler = PersonaTurnHandler(
        _turn_config(tmp_path),
        resolve_persona=lambda _turn: alt_path,
        enqueue=enqueue,
    )
    handler.handle(TurnInput(conversation_id="C1:1.0", text="hello"))

    assert seen == [("persona-alt", custom)]
    assert "persona-alt is a test persona" in prompts[0]


def test_memory_dir_is_used_for_read_and_record(tmp_path: Path) -> None:
    """Issue #9372 AC7."""
    _persona_dir(tmp_path)
    custom = tmp_path / "alt-memory" / "stem-a"
    jobs = tmp_path / "jobs"
    jobs.mkdir(exist_ok=True)
    (jobs / "done").mkdir(exist_ok=True)

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "assistant-one"

    handler = PersonaTurnHandler(
        _turn_config(tmp_path, recent_scope="persona"),
        resolve_persona=lambda _turn: "persona-a",
        memory_dir=lambda _stem: custom,
        enqueue=enqueue,
        now=lambda: datetime(2026, 11, 19, 12, 0),
    )
    handler.handle(TurnInput(conversation_id="C1:1.0", text="first user"))

    default_episodes = tmp_path / "memory" / "persona-a" / "episodes.jsonl"
    assert not default_episodes.exists()
    custom_episodes = custom / "episodes.jsonl"
    assert custom_episodes.is_file()
    entries = parse_jsonl(custom_episodes)
    assert entries[0].content == "first user"

    def enqueue_two(prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        assert "first user" in prompt
        return True, "assistant-two"

    handler_two = PersonaTurnHandler(
        _turn_config(tmp_path, recent_scope="persona", recent_hours=48, recent_entries=12),
        resolve_persona=lambda _turn: "persona-a",
        memory_dir=lambda _stem: custom,
        enqueue=enqueue_two,
        now=lambda: datetime(2026, 11, 19, 12, 5),
    )
    handler_two.handle(TurnInput(conversation_id="C1:2.0", text="second user"))


def test_memory_dir_returning_none_skips_read_and_record(tmp_path: Path) -> None:
    _persona_dir(tmp_path)
    jobs = tmp_path / "jobs"
    jobs.mkdir(exist_ok=True)
    (jobs / "done").mkdir(exist_ok=True)
    seen: list[str] = []

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "assistant-one"

    handler = PersonaTurnHandler(
        _turn_config(tmp_path),
        resolve_persona=lambda _turn: "persona-a",
        memory_dir=lambda stem: seen.append(stem),
        enqueue=enqueue,
        now=lambda: datetime(2026, 11, 19, 12, 0),
    )
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="first user"))

    assert result == TurnResult(kind="reply", text="assistant-one")
    assert seen == ["persona-a"]
    memory_root = tmp_path / "memory"
    assert not (memory_root / "persona-a" / "episodes.jsonl").exists()
    assert not (memory_root / "persona-a.jsonl").exists()


def test_legacy_flat_memory_file_is_not_switched_to_directory(tmp_path: Path) -> None:
    _persona_dir(tmp_path)
    (tmp_path / "memory").mkdir(parents=True, exist_ok=True)
    _mark_store(tmp_path / "memory")
    legacy = tmp_path / "memory" / "persona-a.jsonl"
    legacy.write_text("", encoding="utf-8")

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        return True, "saved"

    handler = _handler(tmp_path, enqueue=enqueue, memory_dir=False)
    handler.handle(TurnInput(conversation_id="C1:1.0", text="user"))

    assert not (tmp_path / "memory" / "persona-a").exists()
    assert len(parse_jsonl(legacy)) == 2


def test_default_enqueue_reports_failure_code_without_detail(
    tmp_path: Path,
) -> None:
    """Issue #9791 AC5."""
    from unittest.mock import patch

    from mltgnt.skill.outcome import Outcome

    _persona_dir(tmp_path)
    with patch(
        "mltgnt.bridges.ghdag_bridge.run_job_with_reply",
        return_value=(Outcome.failed("ENGINE_ERROR", "secret tail"), None),
    ):
        handler = PersonaTurnHandler(
            _turn_config(tmp_path),
            resolve_persona=lambda _turn: "persona-a",
            instruction="Reply.",
        )
        result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result.text == "(error: ENGINE_ERROR)"
    assert "secret tail" not in result.text


def test_user_text_with_dollar_names_reaches_order_unchanged(tmp_path: Path) -> None:
    """Issue #9901 AC4: user message dollar names are not template-substituted."""
    from unittest.mock import patch

    from tests.ghdag_bridge_helpers import _WAIT, _task_result

    _persona_dir(tmp_path)
    jobs = tmp_path / "jobs"
    handler = PersonaTurnHandler(
        _turn_config(tmp_path),
        resolve_persona=lambda _turn: "persona-a",
        instruction="Reply.",
    )
    with patch(_WAIT, return_value=_task_result("ok")):
        handler.handle(
            TurnInput(conversation_id="C1:1.0", text="see $result_filename")
        )

    orders = sorted(jobs.glob("*-order-*.md"), key=lambda p: p.stat().st_mtime)
    assert orders, "expected a written order file"
    assert "see $result_filename" in orders[-1].read_text(encoding="utf-8")


def test_default_enqueue_returns_success_body(tmp_path: Path) -> None:
    """Issue #9791 AC6."""
    from unittest.mock import patch

    from mltgnt.skill.outcome import Outcome

    _persona_dir(tmp_path)
    with patch(
        "mltgnt.bridges.ghdag_bridge.run_job_with_reply",
        return_value=(Outcome.ok("hello"), None),
    ):
        handler = PersonaTurnHandler(
            _turn_config(tmp_path),
            resolve_persona=lambda _turn: "persona-a",
            instruction="Reply.",
        )
        result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert result.text == "hello"


@pytest.fixture
def restore_host_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    import mltgnt.config as config_module

    monkeypatch.setattr(config_module, "_host_roots", None, raising=False)
    yield
    monkeypatch.setattr(config_module, "_host_roots", None, raising=False)


def _set_host_roots(tmp_path: Path) -> Path:
    from mltgnt.config import HostRoots, set_host_roots

    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir()
    host.mkdir()
    (host / "skills").mkdir()
    set_host_roots(HostRoots(notes=notes, host=host))
    return host


def _persona_dir_with_skills(tmp_path: Path, *, engine: str, skills: list[str]) -> Path:
    d = tmp_path / "agents"
    d.mkdir(exist_ok=True)
    skills_yaml = "\n".join(f"      - {s}" for s in skills)
    content = textwrap.dedent(
        f"""\
        ---
        persona:
          name: persona-a
        ops:
          engine: {engine}
          model: claude-sonnet-4-6
          skills:
        {skills_yaml}
        ---

        ## Basic information

        persona-a is a test persona.

        ## Values

        Curious.

        ## Reaction patterns

        Answers questions.

        ## Tone

        Friendly.

        ## Output format

        Be concise.
        """
    )
    (d / "persona-a.md").write_text(content, encoding="utf-8")
    return d


def _host_skill_with_command(host: Path, name: str) -> None:
    skill_dir = host / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    script = skill_dir / "scripts" / "run.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("# stub\n", encoding="utf-8")
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        textwrap.dedent(
            f"""\
            ---
            name: {name}
            description: desc
            commands:
              - name: {name}-cmd
                run: [python3, scripts/run.py]
            side_effects:
              network: []
            ---

            Skill body.
            """
        ),
        encoding="utf-8",
    )


def test_host_roots_assemble_permission_for_persona_skill(
    tmp_path: Path, restore_host_roots: None
) -> None:
    """Issue #10104 AC16: persona turn passes assembled permission when roots are set."""
    host = _set_host_roots(tmp_path)
    _host_skill_with_command(host, "alpha")
    jobs = tmp_path / "jobs"
    jobs.mkdir(exist_ok=True)
    (jobs / "done").mkdir()
    seen: list[object] = []

    def enqueue(_prompt: str, *_args, permission=None, **_kwargs) -> tuple[bool, str]:
        seen.append(permission)
        return True, "ok"

    handler = PersonaTurnHandler(
        _turn_config(
            tmp_path,
            persona_dir=_persona_dir_with_skills(
                tmp_path, engine="claude", skills=["alpha"]
            ),
        ),
        resolve_persona=lambda _turn: "persona-a",
        enqueue=enqueue,
    )
    handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert len(seen) == 1
    perm = seen[0]
    assert isinstance(perm, Permission)
    script = (host / "skills" / "alpha" / "scripts" / "run.py").resolve()
    assert f"Bash(python3 {script}:*)" in perm.allowed_tools


def test_explicit_permission_on_unsupported_engine_is_unchanged(
    tmp_path: Path, restore_host_roots: None
) -> None:
    """Issue #10104 AC17: explicit permission is not replaced by assembly."""
    _set_host_roots(tmp_path)
    explicit = Permission(allowed_tools=("Read",))
    seen: list[object] = []

    def enqueue(_prompt: str, *_args, permission=None, **_kwargs) -> tuple[bool, str]:
        seen.append(permission)
        return True, "ok"

    handler = PersonaTurnHandler(
        _turn_config(
            tmp_path,
            persona_dir=_persona_dir_with_skills(
                tmp_path, engine="cursor", skills=["alpha"]
            ),
            permission=explicit,
        ),
        resolve_persona=lambda _turn: "persona-a",
        enqueue=enqueue,
    )
    handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert seen == [explicit]


def test_cursor_turn_without_explicit_permission_fails_before_enqueue(
    tmp_path: Path, restore_host_roots: None
) -> None:
    """Issue #10104 AC18: assembly on unsupported engine stops before enqueue."""
    _set_host_roots(tmp_path)
    called = False

    def enqueue(_prompt: str, *_args, **_kwargs) -> tuple[bool, str]:
        nonlocal called
        called = True
        return True, "ok"

    handler = PersonaTurnHandler(
        _turn_config(
            tmp_path,
            persona_dir=_persona_dir_with_skills(
                tmp_path, engine="cursor", skills=[]
            ),
        ),
        resolve_persona=lambda _turn: "persona-a",
        enqueue=enqueue,
    )
    result = handler.handle(TurnInput(conversation_id="C1:1.0", text="hi"))

    assert not called
    assert "PERMISSION_ENGINE_UNSUPPORTED" in result.text


def _configure_resume_ledger(tmp_path: Path) -> Path:
    ledger = tmp_path / "ledger"
    ledger.mkdir(parents=True, exist_ok=True)
    conversation_session_store.configure_paths(ledger_dir=ledger)
    return ledger


def _resume_enqueue_factory(
    prompts: list[str],
    keys: list[str],
    *,
    resumed: bool = False,
    resume_error: str | None = None,
    replies: list[str] | None = None,
):
    counter = {"n": 0}

    def enqueue(
        prompt: str,
        _engine: str,
        _model: str | None,
        _timeout: float,
        key: str,
        *_args,
        **_kwargs,
    ) -> tuple[bool, str]:
        prompts.append(prompt)
        keys.append(key)
        run = ghdag_bridge.current_resume_run()
        assert run is not None
        counter["n"] += 1
        run.task_uuid = f"task-{counter['n']}"
        run.resumed = resumed and counter["n"] == 1
        if counter["n"] == 1:
            run.resume_error = resume_error
        else:
            run.resume_error = None
            run.resumed = resumed and resume_error is None
        if replies is not None:
            idx = min(counter["n"] - 1, len(replies) - 1)
            return True, replies[idx]
        return True, f"reply-{counter['n']}"

    return enqueue


def test_fresh_mode_prompt_and_job_unchanged(tmp_path: Path) -> None:
    """Issue #10309 AC1."""
    prompts: list[str] = []
    keys: list[str] = []
    resume_seen: list[object] = []

    def enqueue(
        prompt: str,
        _engine: str,
        _model: str | None,
        _timeout: float,
        key: str,
        *_args,
        **_kwargs,
    ) -> tuple[bool, str]:
        prompts.append(prompt)
        keys.append(key)
        resume_seen.append(ghdag_bridge.current_resume_run())
        return True, "ok"

    handler = _handler(tmp_path, enqueue=enqueue, instruction="Reply briefly.")
    turn = TurnInput(conversation_id="C1:1.0", text="hello")
    handler.handle(turn)

    assert len(prompts) == 1
    assert re.fullmatch(r"turn:C1:1\.0:[0-9a-f]{32}", keys[0])
    assert "Reply briefly." in prompts[0]
    assert resume_seen == [None]
    ledger = tmp_path / "ledger"
    if ledger.is_dir():
        assert list(ledger.glob("*.turn-*.json")) == []


def test_resume_first_turn_runs_full_prompt_and_records_task(tmp_path: Path) -> None:
    """Issue #10309 AC2."""
    _configure_resume_ledger(tmp_path)
    prompts: list[str] = []
    keys: list[str] = []
    enqueue = _resume_enqueue_factory(prompts, keys)
    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        session_mode="resume",
        memory_dir=False,
    )
    handler.handle(TurnInput(conversation_id="C1:1.0", text="hello"))

    assert "persona-a is a test persona" in prompts[0]
    record = load_turn_session("C1:1.0", "persona-a", "claude", "claude-sonnet-4-6")
    assert record is not None
    assert record.task_uuid == "task-1"
    assert record.turns == 1
    assert ghdag_bridge.current_resume_run() is None


def test_resume_second_turn_sends_short_prompt(tmp_path: Path) -> None:
    """Issue #10309 AC3."""
    from mltgnt.persona import load_persona

    _configure_resume_ledger(tmp_path)
    _persona_dir(tmp_path)
    persona = load_persona("persona-a", persona_dir=tmp_path / "agents")
    fh = turn_session.fixed_hash(persona.body, None)
    now = datetime(2026, 11, 19, 12, 0, tzinfo=UTC)
    conversation_session_store.save_turn_session(
        "C1:1.0",
        "persona-a",
        "claude",
        "claude-sonnet-4-6",
        TurnSessionRecord(
            task_uuid="task-old",
            started_at=now - timedelta(minutes=30),
            last_used_at=now - timedelta(minutes=10),
            turns=1,
            fixed_hash=fh,
            memory_hash="same-mem",
        ),
    )
    prompts: list[str] = []
    keys: list[str] = []

    def enqueue(
        prompt: str,
        _engine: str,
        _model: str | None,
        _timeout: float,
        key: str,
        *_args,
        **_kwargs,
    ) -> tuple[bool, str]:
        prompts.append(prompt)
        keys.append(key)
        run = ghdag_bridge.current_resume_run()
        assert run is not None
        assert run.from_task == "task-old"
        run.task_uuid = "task-new"
        run.resumed = True
        return True, "short-reply"

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        session_mode="resume",
        memory_dir=False,
        now=lambda: now,
    )
    turn = TurnInput(
        conversation_id="C1:1.0",
        text="follow up",
        history=(
            HistoryMessage(role="user", text="prior user"),
            HistoryMessage(role="assistant", text="prior reply", persona_id="persona-a"),
        ),
    )
    handler.handle(turn)

    assert "persona-a is a test persona" not in prompts[0]
    assert prompts[0].startswith("Current time:")
    assert "follow up" in prompts[0]
    record = load_turn_session("C1:1.0", "persona-a", "claude", "claude-sonnet-4-6")
    assert record is not None
    assert record.task_uuid == "task-new"
    assert record.turns == 2


def test_resume_failed_reruns_full_prompt_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #10309 AC10."""
    import logging

    from mltgnt.persona import load_persona

    caplog.set_level(logging.INFO, logger="mltgnt.agent.persona_turn")
    _configure_resume_ledger(tmp_path)
    persona = load_persona("persona-a", persona_dir=_persona_dir(tmp_path))
    fh = turn_session.fixed_hash(persona.body, None)
    now = datetime(2026, 11, 19, 12, 0, tzinfo=UTC)
    conversation_session_store.save_turn_session(
        "C1:1.0",
        "persona-a",
        "claude",
        "claude-sonnet-4-6",
        TurnSessionRecord(
            task_uuid="task-old",
            started_at=now - timedelta(minutes=30),
            last_used_at=now - timedelta(minutes=5),
            turns=2,
            fixed_hash=fh,
            memory_hash="mh",
        ),
    )
    prompts: list[str] = []
    keys: list[str] = []
    enqueue = _resume_enqueue_factory(
        prompts,
        keys,
        resume_error="RESUME_FAILED",
        replies=["ignored", "fresh-reply"],
    )

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        session_mode="resume",
        memory_dir=False,
        now=lambda: now,
    )
    turn = TurnInput(
        conversation_id="C1:1.0",
        text="retry me",
        history=(
            HistoryMessage(role="assistant", text="ok", persona_id="persona-a"),
        ),
    )
    result = handler.handle(turn)

    assert len(prompts) == 2
    assert "persona-a is a test persona" in prompts[1]
    assert keys[1].endswith(":fresh")
    assert result.text == "fresh-reply"
    record = load_turn_session("C1:1.0", "persona-a", "claude", "claude-sonnet-4-6")
    assert record is not None
    assert record.task_uuid == "task-2"
    assert record.turns == 1
    logs = [
        r.getMessage()
        for r in caplog.records
        if r.name == "mltgnt.agent.persona_turn"
    ]
    assert any("reason=resume_failed" in line for line in logs)


def test_resume_unavailable_runs_new_session_without_error(tmp_path: Path) -> None:
    """Issue #10309 AC11."""
    from mltgnt.persona import load_persona

    _configure_resume_ledger(tmp_path)
    persona = load_persona("persona-a", persona_dir=_persona_dir(tmp_path))
    fh = turn_session.fixed_hash(persona.body, None)
    now = datetime(2026, 11, 19, 12, 0, tzinfo=UTC)
    conversation_session_store.save_turn_session(
        "C1:1.0",
        "persona-a",
        "claude",
        "claude-sonnet-4-6",
        TurnSessionRecord(
            task_uuid="task-old",
            started_at=now - timedelta(minutes=30),
            last_used_at=now - timedelta(minutes=5),
            turns=1,
            fixed_hash=fh,
            memory_hash="mh",
        ),
    )
    errors: list[str] = []

    def on_error(_turn: TurnInput, code: str) -> TurnResult | None:
        errors.append(code)
        return None

    prompts: list[str] = []
    keys: list[str] = []
    enqueue = _resume_enqueue_factory(
        prompts,
        keys,
        resume_error="RESUME_UNAVAILABLE",
        replies=["bad", "good"],
    )

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        session_mode="resume",
        memory_dir=False,
        on_error=on_error,
        now=lambda: now,
    )
    turn = TurnInput(
        conversation_id="C1:1.0",
        text="hello",
        history=(
            HistoryMessage(role="assistant", text="ok", persona_id="persona-a"),
        ),
    )
    result = handler.handle(turn)

    assert errors == []
    assert result.text == "good"


def test_memory_sent_only_when_changed(tmp_path: Path) -> None:
    """Issue #10309 AC12."""
    import json

    from mltgnt.persona import load_persona

    mem = _memory_dir(tmp_path)
    _mark_store(mem.parent)
    core_entry = {
        "id": "m_core_stable",
        "ts": "2026-11-19T00:00:00+00:00",
        "kind": "caveat",
        "content": "core-fact-stable",
        "subject": "test",
        "source": "test",
        "status": "active",
    }
    (mem / "semantic.jsonl").write_text(json.dumps(core_entry) + "\n", encoding="utf-8")
    now = datetime(2026, 11, 19, 12, 0, tzinfo=UTC)
    _configure_resume_ledger(tmp_path)
    persona = load_persona("persona-a", persona_dir=_persona_dir(tmp_path))
    fh = turn_session.fixed_hash(persona.body, None)

    handler_probe = _handler(
        tmp_path,
        enqueue=lambda *_a, **_k: (True, "x"),
        session_mode="resume",
        core_heading="## CORE",
        now=lambda: now,
    )
    mem_ctx = handler_probe._build_memory_context(
        "persona-a",
        "C1",
        "1.0",
        TurnInput(conversation_id="C1:1.0", text="t"),
        mem_dir=mem,
    )
    mem_hash = turn_session.text_hash(mem_ctx)

    conversation_session_store.save_turn_session(
        "C1:1.0",
        "persona-a",
        "claude",
        "claude-sonnet-4-6",
        TurnSessionRecord(
            task_uuid="task-old",
            started_at=now - timedelta(minutes=30),
            last_used_at=now - timedelta(minutes=5),
            turns=1,
            fixed_hash=fh,
            memory_hash=mem_hash,
        ),
    )
    prompts: list[str] = []
    keys: list[str] = []
    enqueue = _resume_enqueue_factory(prompts, keys, resumed=True)

    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        session_mode="resume",
        core_heading="## CORE",
        now=lambda: now,
    )
    handler.handle(
        TurnInput(
            conversation_id="C1:1.0",
            text="hello",
            history=(
                HistoryMessage(role="assistant", text="ok", persona_id="persona-a"),
            ),
        )
    )
    assert "## CORE" not in prompts[0]

    changed = dict(core_entry)
    changed["id"] = "m_core_changed"
    changed["content"] = "core-fact-changed"
    (mem / "semantic.jsonl").write_text(json.dumps(changed) + "\n", encoding="utf-8")
    prompts.clear()
    enqueue = _resume_enqueue_factory(prompts, keys, resumed=True)
    handler = _handler(
        tmp_path,
        enqueue=enqueue,
        session_mode="resume",
        core_heading="## CORE",
        now=lambda: now,
    )
    handler.handle(
        TurnInput(
            conversation_id="C1:1.0",
            text="hello again",
            history=(
                HistoryMessage(role="assistant", text="ok", persona_id="persona-a"),
            ),
        )
    )
    assert "## CORE" in prompts[0]

"""mltgnt.agent.dispatch_decision / deterministic_gate (#3318)."""
from __future__ import annotations

from datetime import datetime, timezone, UTC
import pytest

from mltgnt.agent.dispatch_decision import (
    MODE_DELEGATE,
    MODE_REPLY,
    DirectAgentResult,
    make_dispatch_decision,
)
from mltgnt.agent.dispatch_preflight import (
    MemoryWorkerResult,
    PreflightContext,
    SkillWorkerResult,
    run_preflight,
)
from mltgnt.conversation.session_store import SessionRecord
from mltgnt.skill.models import MatchKind, make_rationale

def _preflight(
    selected_skill: str | None = None,
    *,
    rationale: str | None = None,
) -> PreflightContext:
    return PreflightContext(
        triage_profile_content="profile",
        memory_excerpt="memory",
        memory_worker=MemoryWorkerResult("memory", "2026-01-01T00:00:00+00:00", 1, "ok"),
        skill_worker=SkillWorkerResult(
            ["system-journal"] if selected_skill else None,
            selected_skill,
            "2026-01-01T00:00:00+00:00",
            1,
            "ok",
            rationale,
        ),
        user_preferences=None,
        thread_context=None,
        preflight_note=None,
    )

@pytest.mark.parametrize(
    ("rationale", "expected"),
    [
        (make_rationale(MatchKind.LITERAL, "s"), True),
        (make_rationale(MatchKind.TRIGGER, "k"), True),
        (make_rationale(MatchKind.LLM, "s"), False),
        ("foo:s", False),
        (None, False),
    ],
)
def test_selected_skill_is_deterministic(
    rationale: str | None, expected: bool
) -> None:
    """Issue #9900 AC5."""
    ctx = _preflight("skill", rationale=rationale)
    assert ctx.selected_skill_is_deterministic is expected


def test_run_preflight_requires_injected_workers() -> None:
    from types import SimpleNamespace

    ctx = run_preflight(
        effective_persona="test-persona",
        instruction="Please revise the script",
        thread_key="1.0",
        profile_content="base-profile",
        routing_result=SimpleNamespace(prebound_skills=[]),
        thread_messages=[{"user": "U1", "text": "x"}],
        load_persona_fn=lambda *_a, **_k: ("light-profile", None, None),
        memory_worker_fn=lambda *_a, **_k: MemoryWorkerResult(
            "memory", "2026-01-01T00:00:00+00:00", 10, "ok"
        ),
        skill_worker_fn=lambda *_a, **_k: SkillWorkerResult(
            ["system-journal"],
            "system-journal",
            "2026-01-01T00:00:00+00:00",
            20,
            "ok",
        ),
        read_memory_preferences_fn=lambda _p: "prefs",
        format_thread_for_prompt_fn=lambda *_a, **_k: "thread-ctx",
        build_preflight_note_fn=lambda _i: "note",
    )
    assert ctx.triage_profile_content == "light-profile"
    assert ctx.memory_excerpt == "memory"
    assert ctx.selected_skill == "system-journal"
    assert ctx.preflight_note == "note"


def test_make_dispatch_decision_reply() -> None:
    decision = make_dispatch_decision(
        preflight=_preflight(),
        instruction="how about the weather",
        space_id="C1",
        thread_key="1.0",
        engine="claude",
        model="m",
        run_agent_fn=lambda **_kw: DirectAgentResult(
            tool=MODE_REPLY, message="sounds good", raw_response=""
        ),
        should_preempt_delegate_fn=lambda _i: False,
        match_deferred_promise_fn=lambda _t: None,
        is_reply_tool_fn=lambda tool: tool == MODE_REPLY,
        latest_session_fn=lambda *_a: None,
        invalidate_session_fn=lambda *_a: False,
    )
    assert decision.mode == MODE_REPLY
    assert decision.reply_text == "sounds good"


def test_make_dispatch_decision_preempt() -> None:
    decision = make_dispatch_decision(
        preflight=_preflight(),
        instruction="please revise script.md",
        space_id="C1",
        thread_key="1.0",
        engine="claude",
        model="m",
        run_agent_fn=lambda **_kw: DirectAgentResult(
            tool=MODE_REPLY, message="x", raw_response=""
        ),
        should_preempt_delegate_fn=lambda _i: True,
        match_deferred_promise_fn=lambda _t: None,
        is_reply_tool_fn=lambda tool: tool == MODE_REPLY,
        latest_session_fn=lambda *_a: None,
        invalidate_session_fn=lambda *_a: False,
    )
    assert decision.mode == MODE_DELEGATE
    assert decision.preempted is True


def test_resume_payload_uses_storage_key() -> None:
    """Issue #9898 AC6."""
    ledger = SessionRecord(
        engine="claude",
        session_id="sess-resume-01",
        created_at=datetime(2026, 1, 15, 12, 0, tzinfo=UTC),
    )
    decision = make_dispatch_decision(
        preflight=_preflight(),
        instruction="continue",
        space_id="hub.ops",
        thread_key="a-b",
        engine="claude",
        model="m",
        run_agent_fn=lambda **_kw: DirectAgentResult(
            tool=MODE_REPLY, message="ok", raw_response="", session_id="sess-2"
        ),
        should_preempt_delegate_fn=lambda _i: False,
        match_deferred_promise_fn=lambda _t: None,
        is_reply_tool_fn=lambda tool: tool == MODE_REPLY,
        latest_session_fn=lambda *_a: ledger,
        invalidate_session_fn=lambda *_a: False,
        resume_supported_fn=lambda _e: True,
    )
    assert decision.resumed_from_session is not None
    assert decision.resumed_from_session["key"] == "hub.ops-a%2Db"


def test_make_dispatch_decision_resume_three_engines() -> None:
    for engine in ("claude", "cursor", "codex"):
        calls: list[str | None] = []
        session_id = f"thread-{engine}-001"
        ledger = SessionRecord(
            engine=engine,
            session_id=session_id,
            created_at=datetime(2026, 1, 15, 12, 0, tzinfo=UTC),
        )

        def _make_agent(eng: str):
            def _agent(**kwargs: object) -> DirectAgentResult:
                calls.append(kwargs.get("resume_session_id"))  # type: ignore[arg-type]
                return DirectAgentResult(
                    tool=MODE_REPLY,
                    message=f"{eng} resumed",
                    raw_response="",
                    session_id=f"thread-{eng}-002",
                )

            return _agent

        decision = make_dispatch_decision(
            preflight=_preflight(),
            instruction="continue",
            space_id="C1",
            thread_key="1.0",
            engine=engine,
            model="m",
            run_agent_fn=_make_agent(engine),
            should_preempt_delegate_fn=lambda _i: False,
            match_deferred_promise_fn=lambda _t: None,
            is_reply_tool_fn=lambda tool: tool == MODE_REPLY,
            latest_session_fn=lambda *_a, _ledger=ledger: _ledger,
            invalidate_session_fn=lambda *_a: False,
            resume_supported_fn=lambda eng: eng in {"claude", "cursor", "codex"},
        )
        assert calls == [session_id]
        assert decision.resumed_from_session == {
            "key": "C1-1.0",
            "engine": engine,
            "session_id_prefix": session_id[:8],
        }


@pytest.mark.parametrize("engine", ["claude", "cursor", "codex"])
def test_normalize_primary_engine_uses_env_default(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    from mltgnt.agent.dispatch_decision import _normalize_primary_engine_model

    monkeypatch.setenv("MLTGNT_DEFAULT_ENGINE", engine)
    assert _normalize_primary_engine_model("", "") == (engine, "")


def test_normalize_primary_engine_unset_env_is_claude(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mltgnt.agent.dispatch_decision import _normalize_primary_engine_model

    monkeypatch.delenv("MLTGNT_DEFAULT_ENGINE", raising=False)
    assert _normalize_primary_engine_model("", "") == ("claude", "")


@pytest.mark.parametrize("value", ["claude", "foo"])
def test_normalize_primary_engine_explicit_wins(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    from mltgnt.agent.dispatch_decision import _normalize_primary_engine_model

    monkeypatch.setenv("MLTGNT_DEFAULT_ENGINE", value)
    assert _normalize_primary_engine_model(" codex ", "m") == ("codex", "m")

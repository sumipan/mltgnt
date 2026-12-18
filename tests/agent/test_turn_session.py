"""Turn session resume decisions (#10309)."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

from mltgnt.agent import turn_session
from mltgnt.conversation.session_store import TurnSessionRecord
from mltgnt.interfaces.turn import HistoryMessage


def _record(
    *,
    last_used_at: datetime | None = None,
    turns: int = 1,
    fixed_hash: str = "fh",
) -> TurnSessionRecord:
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    last = last_used_at or base
    return TurnSessionRecord(
        task_uuid="task-prev",
        started_at=base - timedelta(hours=1),
        last_used_at=last,
        turns=turns,
        fixed_hash=fixed_hash,
        memory_hash="mh",
    )


def test_idle_record_switches_to_new_session() -> None:
    """Issue #10309 AC4."""
    now = datetime(2026, 6, 1, 12, 55, 1, tzinfo=UTC)
    rec = _record(last_used_at=now - timedelta(seconds=3301))
    decision = turn_session.decide(
        rec,
        now=now,
        fixed_hash="fh",
        history=(),
        persona_key="p1",
        idle_max_sec=3300,
        turns_max=8,
    )
    assert decision.resume_from is None
    assert decision.reason == "idle"

    within = turn_session.decide(
        rec,
        now=now - timedelta(seconds=1),
        fixed_hash="fh",
        history=(
            HistoryMessage(role="assistant", text="hi", persona_id="p1"),
        ),
        persona_key="p1",
        idle_max_sec=3300,
        turns_max=8,
    )
    assert within.resume_from == "task-prev"
    assert within.reason == "none"


def test_turns_max_switches_to_new_session() -> None:
    """Issue #10309 AC5."""
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    rec = _record(turns=8)
    at_max = turn_session.decide(
        rec,
        now=now,
        fixed_hash="fh",
        history=(
            HistoryMessage(role="assistant", text="hi", persona_id="p1"),
        ),
        persona_key="p1",
        idle_max_sec=3300,
        turns_max=8,
    )
    assert at_max.resume_from is None
    assert at_max.reason == "turns"

    rec7 = _record(turns=7)
    under = turn_session.decide(
        rec7,
        now=now,
        fixed_hash="fh",
        history=(
            HistoryMessage(role="assistant", text="hi", persona_id="p1"),
        ),
        persona_key="p1",
        idle_max_sec=3300,
        turns_max=8,
    )
    assert under.resume_from == "task-prev"


def test_fixed_hash_change_switches_to_new_session() -> None:
    """Issue #10309 AC6."""
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    rec = _record(fixed_hash="old")
    decision = turn_session.decide(
        rec,
        now=now,
        fixed_hash=turn_session.fixed_hash("body-x", None),
        history=(
            HistoryMessage(role="assistant", text="hi", persona_id="p1"),
        ),
        persona_key="p1",
        idle_max_sec=3300,
        turns_max=8,
    )
    assert decision.resume_from is None
    assert decision.reason == "fixed_changed"


def test_history_after_own_last_reply_is_sent() -> None:
    """Issue #10309 AC7."""
    history = (
        HistoryMessage(role="user", text="A"),
        HistoryMessage(role="assistant", text="B", persona_id="me"),
        HistoryMessage(role="user", text="C"),
        HistoryMessage(role="assistant", text="D", persona_id="other"),
    )
    decision = turn_session.decide(
        _record(),
        now=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
        fixed_hash="fh",
        history=history,
        persona_key="me",
        idle_max_sec=3300,
        turns_max=8,
    )
    assert decision.resume_from == "task-prev"
    assert decision.new_history == history[2:]


def test_history_without_own_reply_switches_to_new_session() -> None:
    """Issue #10309 AC8."""
    history = (
        HistoryMessage(role="user", text="A"),
        HistoryMessage(role="assistant", text="B", persona_id="other"),
    )
    decision = turn_session.decide(
        _record(),
        now=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
        fixed_hash="fh",
        history=history,
        persona_key="me",
        idle_max_sec=3300,
        turns_max=8,
    )
    assert decision.resume_from is None
    assert decision.reason == "history_gap"


def test_naive_now_is_compared_as_utc() -> None:
    """Issue #10309 AC9."""
    naive_now = datetime(2026, 6, 1, 12, 10)
    naive_last = datetime(2026, 6, 1, 12, 0)
    rec = TurnSessionRecord(
        task_uuid="task-prev",
        started_at=naive_last,
        last_used_at=naive_last,
        turns=1,
        fixed_hash="fh",
        memory_hash="mh",
    )
    decision = turn_session.decide(
        rec,
        now=naive_now,
        fixed_hash="fh",
        history=(
            HistoryMessage(role="assistant", text="ok", persona_id="p1"),
        ),
        persona_key="p1",
        idle_max_sec=3300,
        turns_max=8,
    )
    assert decision.resume_from == "task-prev"

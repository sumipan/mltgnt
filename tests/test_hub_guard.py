"""check(): both sides of each guard limit."""

from __future__ import annotations

from datetime import datetime, timedelta

from mltgnt.interfaces.hub import HubAddress, HubMessage
from mltgnt.media.hub.guard import GuardConfig, check

NOW = datetime(2026, 1, 1, 12, 0, 0)
CFG = GuardConfig()
HUMAN = HubAddress("h1", None)
PERSONA = HubAddress("h1", "alice")
OTHER = HubAddress("h1", "bob")


def _msg(sender=PERSONA, to=HUMAN, thread="t1", ts=None):
    return HubMessage(
        id="m", ts=ts, room="r", thread=thread, sender=sender, to=to, text="x",
        attachments=(), hop=0, origin_id=None, kind="message", status=None,
    )


def _row(sender, to=None, ago=3600.0):
    ts = (NOW - timedelta(seconds=ago)).isoformat()
    return _msg(sender=sender, to=to, ts=ts).to_row()


def _check(msg, rows=(), count=0):
    return check(msg, rows, count, NOW, config=CFG)


def _persona_rows(n):
    return [_row(OTHER, to=OTHER) for _ in range(n)]


def test_agent_run_below_limit_accepted():
    v = _check(_msg(), _persona_rows(CFG.max_agent_run - 1))
    assert v.ok and v.reason is None


def test_agent_run_at_limit_refused():
    v = _check(_msg(), _persona_rows(CFG.max_agent_run))
    assert not v.ok and v.reason == "agent_run_exceeded"


def test_agent_run_resets_after_human_row():
    rows = _persona_rows(CFG.max_agent_run) + [_row(HUMAN, to=OTHER)]
    v = _check(_msg(), rows)
    assert v.ok


def test_agent_run_not_applied_to_root_post():
    v = _check(_msg(thread=None), _persona_rows(CFG.max_agent_run))
    assert v.ok


def test_too_fast_boundary():
    interval = CFG.min_interval_sec
    ok = _check(_msg(), [_row(PERSONA, to=HUMAN, ago=interval)])
    assert ok.ok
    slow = _check(_msg(), [_row(PERSONA, to=HUMAN, ago=interval - 0.001)])
    assert not slow.ok and slow.reason == "too_fast"


def test_too_fast_not_applied_to_other_sender_addressee_or_root():
    recent = CFG.min_interval_sec - 1
    assert _check(_msg(), [_row(OTHER, to=HUMAN, ago=recent)]).ok
    assert _check(_msg(), [_row(PERSONA, to=OTHER, ago=recent)]).ok
    assert _check(_msg(thread=None), [_row(PERSONA, to=HUMAN, ago=recent)]).ok


def test_room_daily_limit_boundary():
    assert _check(_msg(), count=CFG.room_daily_limit - 1).ok
    v = _check(_msg(), count=CFG.room_daily_limit)
    assert not v.ok and v.reason == "room_daily_limit"

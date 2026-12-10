"""Patrol pure rule tests (Issue #9006)."""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from mltgnt.patrol.rules import (
    Candidate,
    Observation,
    PatrolAck,
    PatrolAcks,
    PatrolApproval,
    PatrolPost,
    PatrolPosts,
    PostTargetSnapshot,
    QuietConfig,
    decide,
)

TZ = ZoneInfo("Asia/Tokyo")


def _cfg() -> QuietConfig:
    return QuietConfig.defaults()


def _obs(
    *,
    busy: bool = False,
    last_user_at: datetime | None = None,
    candidates: tuple[Candidate, ...] | None = None,
) -> Observation:
    return Observation(
        busy=busy,
        last_user_at=last_user_at,
        candidates=(
            (Candidate("t:1", "x", False, "sig1", {}),)
            if candidates is None
            else candidates
        ),
        context={},
    )


def _post(
    *,
    at: datetime,
    urgent_only: bool = False,
    target: str = "t:1",
    signature: str = "sig1",
) -> PatrolPost:
    return PatrolPost(
        space="C1",
        post_id=f"p-{at.isoformat()}",
        thread_id=f"p-{at.isoformat()}",
        posted_at=at,
        ack_until=at.replace(hour=23),
        urgent_only=urgent_only,
        targets=(PostTargetSnapshot(target, signature),),
    )


@pytest.mark.parametrize(
    ("now_hour", "busy", "reason"),
    [
        (6, False, "outside_active_hours"),
        (10, True, "busy"),
    ],
)
def test_decide_returns_each_silence_reason(
    now_hour: int, busy: bool, reason: str
) -> None:
    """Issue #9006 AC-1."""
    now = datetime(2026, 12, 8, now_hour, 0, tzinfo=TZ)
    posts = PatrolPosts(())
    decision = decide(_obs(busy=busy), _cfg(), posts, PatrolAcks(()), now)
    assert decision.eligible_ids == ()
    assert decision.reason == reason


def test_decide_user_active_recently() -> None:
    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    last = now - timedelta(minutes=5)
    decision = decide(_obs(last_user_at=last), _cfg(), PatrolPosts(()), PatrolAcks(()), now)
    assert decision.reason == "user_active_recently"
    assert decision.eligible_ids == ()


def test_decide_recent_post() -> None:
    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    posts = PatrolPosts((_post(at=now - timedelta(minutes=30)),))
    decision = decide(_obs(), _cfg(), posts, PatrolAcks(()), now)
    assert decision.reason == "recent_post"


def test_decide_daily_cap_reached() -> None:
    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    posts = PatrolPosts(
        (
            _post(at=now - timedelta(hours=5), target="t:a"),
            _post(at=now - timedelta(hours=4), target="t:b"),
            _post(at=now - timedelta(hours=3), target="t:c"),
        )
    )
    decision = decide(_obs(), _cfg(), posts, PatrolAcks(()), now)
    assert decision.reason == "daily_cap_reached"


def test_decide_not_in_speak_window() -> None:
    now = datetime(2026, 12, 8, 10, 0, tzinfo=TZ)
    posts = PatrolPosts((_post(at=now - timedelta(hours=3), signature="sig1"),))
    decision = decide(_obs(), _cfg(), posts, PatrolAcks(()), now)
    assert decision.reason == "not_in_speak_window"


def test_decide_no_candidates() -> None:
    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    decision = decide(
        _obs(candidates=()), _cfg(), PatrolPosts(()), PatrolAcks(()), now
    )
    assert decision.reason == "no_candidates"


def test_urgent_bypasses_soft_limits_only() -> None:
    """Issue #9006 AC-2."""
    now = datetime(2026, 12, 8, 6, 0, tzinfo=TZ)
    urgent = Candidate("t:u", "u", True, "s1", {})
    decision = decide(
        _obs(busy=True, candidates=(urgent,)),
        _cfg(),
        PatrolPosts(()),
        PatrolAcks(()),
        now,
    )
    assert decision.reason == "outside_active_hours"
    assert decision.eligible_ids == ()

    now_ok = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    last = now_ok - timedelta(minutes=5)
    heavy_posts = PatrolPosts((_post(at=now_ok - timedelta(minutes=10)),) * 3)
    decision_ok = decide(
        _obs(busy=True, last_user_at=last, candidates=(urgent,)),
        _cfg(),
        heavy_posts,
        PatrolAcks(()),
        now_ok,
    )
    assert decision_ok.eligible_ids == ("t:u",)

    acks = PatrolAcks((PatrolAck("t:u", now_ok + timedelta(hours=1)),))
    decision_ack = decide(
        _obs(candidates=(urgent,)), _cfg(), PatrolPosts(()), acks, now_ok
    )
    assert decision_ack.reason == "acked"

    capped_posts = PatrolPosts(
        (
            _post(at=now_ok - timedelta(hours=2), target="t:u"),
            _post(at=now_ok - timedelta(hours=1), target="t:u"),
        )
    )
    decision_cap = decide(
        _obs(candidates=(urgent,)), _cfg(), capped_posts, PatrolAcks(()), now_ok
    )
    assert decision_cap.reason == "per_target_daily_cap_reached"


def test_signature_change_reenables_nonurgent_candidate() -> None:
    """Issue #9006 AC-3."""
    now = datetime(2026, 12, 8, 10, 0, tzinfo=TZ)
    posts = PatrolPosts((_post(at=now - timedelta(hours=3), signature="old"),))
    blocked = decide(
        _obs(candidates=(Candidate("t:1", "x", False, "old", {}),)),
        _cfg(),
        posts,
        PatrolAcks(()),
        now,
    )
    assert blocked.eligible_ids == ()
    assert blocked.reason == "not_in_speak_window"

    enabled = decide(
        _obs(candidates=(Candidate("t:1", "x", False, "new", {}),)),
        _cfg(),
        posts,
        PatrolAcks(()),
        now,
    )
    assert enabled.eligible_ids == ("t:1",)
    assert enabled.reason == "ok"


@pytest.mark.parametrize(
    "raw",
    [
        {"foo": 1},
        {"after_user_min": -1},
        {"active_hours": [25, 26]},
        {"speak_windows": []},
        {"daily_cap": 0},
    ],
)
def test_quiet_config_rejects_unknown_or_invalid_values(raw: dict) -> None:
    """Issue #9006 AC-4."""
    with pytest.raises(ValueError):
        QuietConfig.from_mapping(raw)


def test_decide_holds_pending_and_rejected_same_signature() -> None:
    """Issue #9313."""
    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    pending = PatrolApproval(
        approval_id="AAA1",
        post_id="p1",
        thread_id="p1",
        space="C1",
        skill="speak",
        declaration="RUN",
        payload=None,
        targets=(PostTargetSnapshot("t:1", "sig1"),),
        created_at=now,
        expires_at=now.replace(hour=23),
        status="pending",
    )
    held = decide(
        _obs(candidates=(Candidate("t:1", "x", False, "sig1", {}),)),
        _cfg(),
        PatrolPosts(()),
        PatrolAcks(()),
        now,
        (pending,),
    )
    assert held.reason == "approval_held"
    assert held.eligible_ids == ()

    rejected_same = PatrolApproval(
        approval_id="AAA2",
        post_id="p2",
        thread_id="p2",
        space="C1",
        skill="speak",
        declaration="RUN",
        payload=None,
        targets=(PostTargetSnapshot("t:1", "sig1"),),
        created_at=now,
        expires_at=now.replace(hour=23),
        status="rejected",
    )
    held_rej = decide(
        _obs(candidates=(Candidate("t:1", "x", False, "sig1", {}),)),
        _cfg(),
        PatrolPosts(()),
        PatrolAcks(()),
        now,
        (rejected_same,),
    )
    assert held_rej.reason == "approval_held"

    rejected_new_sig = PatrolApproval(
        approval_id="AAA3",
        post_id="p3",
        thread_id="p3",
        space="C1",
        skill="speak",
        declaration="RUN",
        payload=None,
        targets=(PostTargetSnapshot("t:1", "old"),),
        created_at=now,
        expires_at=now.replace(hour=23),
        status="rejected",
    )
    freed = decide(
        _obs(candidates=(Candidate("t:1", "x", False, "sig1", {}),)),
        _cfg(),
        PatrolPosts(()),
        PatrolAcks(()),
        now,
        (rejected_new_sig,),
    )
    assert freed.eligible_ids == ("t:1",)
    assert freed.reason == "ok"


def test_observation_error_only_payload_and_empty_error_validation() -> None:
    """Issue #9242 AC-10."""
    obs = Observation.from_json(
        '{"error": "source unavailable"}', tz=TZ
    )
    assert obs.error == "source unavailable"
    assert obs.busy is False
    assert obs.candidates == ()
    assert obs.last_user_at is None
    assert obs.context == {}

    for bad in ('{"error": ""}', '{"error": "   "}', '{"error": 1}'):
        with pytest.raises(ValueError):
            Observation.from_json(bad, tz=TZ)

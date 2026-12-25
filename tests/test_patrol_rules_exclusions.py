from __future__ import annotations

import dataclasses
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from mltgnt.exceptions import PatrolConfigError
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
    compute_ack_until,
    decide,
    is_active_time,
)

TZ = ZoneInfo("Asia/Tokyo")
CONFIG = QuietConfig.from_mapping(
    {
        "active_hours": [8, 22],
        "active_weekdays": [1, 2, 3, 4, 5],
        "after_user_min": 30,
        "between_posts_min": 120,
        "daily_cap": 5,
        "per_target_daily_cap": 3,
        "speak_windows": ["13:00"],
        "speak_window_minutes": 30,
    }
)
# Wednesday, inside active hours and inside the speak window.
NOW = datetime(2026, 3, 4, 13, 10, tzinfo=TZ)
# Wednesday, inside active hours and outside the speak window.
LATE = datetime(2026, 3, 4, 15, 0, tzinfo=TZ)
EARLY = datetime(2026, 3, 4, 8, 0, tzinfo=TZ)


def cand(cid="t1", signature="s1", urgent=False):
    return Candidate(id=cid, title="", urgent=urgent, signature=signature, detail={})


def obs(*cands, busy=False, last_user_at=None):
    return Observation(
        busy=busy, last_user_at=last_user_at, candidates=tuple(cands), context={}
    )


def post(posted_at=EARLY, urgent_only=False, targets=(("x", "sx"),)):
    return PatrolPost(
        space="sp",
        post_id="p",
        thread_id="th",
        posted_at=posted_at,
        ack_until=posted_at,
        urgent_only=urgent_only,
        targets=tuple(PostTargetSnapshot(i, s) for i, s in targets),
    )


def approval(status, signature="s1", target="t1"):
    return PatrolApproval(
        approval_id="a",
        post_id="p",
        thread_id="th",
        space="sp",
        skill="k",
        declaration="d",
        payload=None,
        targets=(PostTargetSnapshot(target, signature),),
        created_at=EARLY,
        expires_at=NOW + timedelta(days=1),
        status=status,
    )


def run(*cands, now=NOW, posts=(), acks=(), approvals=(), **obs_kwargs):
    return decide(
        obs(*(cands or (cand(),)), **obs_kwargs),
        CONFIG,
        PatrolPosts(tuple(posts)),
        PatrolAcks(tuple(acks)),
        now,
        tuple(approvals),
    )


def minutes_ago(n):
    return NOW - timedelta(minutes=n)


def fillers(n, urgent_only=False):
    return [
        post(EARLY + timedelta(minutes=i), urgent_only=urgent_only) for i in range(n)
    ]


def target_posts(n):
    return [post(EARLY + timedelta(minutes=i), targets=(("t1", "s1"),)) for i in range(n)]


# 1. Observation parsing


def test_observation_parses_fields_and_converts_time_zone():
    raw = (
        '{"busy": true, "last_user_at": "2026-03-04T04:00:00+00:00",'
        ' "candidates": ['
        '{"id": "a", "urgent": true, "signature": "sa", "title": "T", "detail": {"k": 1}},'
        '{"id": "b", "urgent": false, "signature": "sb"}]}'
    )
    o = Observation.from_json(raw, tz=TZ)
    assert o.busy is True
    assert o.last_user_at == datetime(2026, 3, 4, 4, 0, tzinfo=ZoneInfo("UTC"))
    assert o.last_user_at.tzinfo == TZ
    a, b = o.candidates
    assert (a.id, a.urgent, a.signature, a.title, dict(a.detail)) == (
        "a", True, "sa", "T", {"k": 1},
    )
    assert (b.id, b.urgent, b.signature) == ("b", False, "sb")


def test_observation_error_is_stripped_and_has_no_candidates():
    o = Observation.from_json({"error": "  text  "}, tz=TZ)
    assert o.error == "text"
    assert o.candidates == ()


def good_candidate(**over):
    return {"id": "a", "urgent": False, "signature": "s", **over}


def with_cand(c):
    return {"busy": False, "candidates": [c]}


OBS_REFUSALS = [
    ("[]", "observation"),
    ({"error": 5}, "observation.error"),
    ({"error": "   "}, "observation.error"),
    ({"busy": False}, "observation.candidates"),
    ({"busy": False, "candidates": [], "context": []}, "observation.context"),
    ({"busy": False, "candidates": [], "last_user_at": 5}, "observation.last_user_at"),
    (
        {"busy": False, "candidates": [], "last_user_at": "yesterday"},
        "observation.last_user_at",
    ),
    (with_cand("x"), "observation.candidates[]"),
    (with_cand(good_candidate(id="  ")), "observation.candidates[].id"),
    (
        {"busy": False, "candidates": [good_candidate(), good_candidate()]},
        "observation.candidates[].id",
    ),
    (with_cand({"id": "a", "urgent": False}), "observation.candidates[].signature"),
    (with_cand(good_candidate(urgent="no")), "observation.candidates[].urgent"),
    (with_cand(good_candidate(title=3)), "observation.candidates[].title"),
    (with_cand(good_candidate(detail=[])), "observation.candidates[].detail"),
]


@pytest.mark.parametrize("raw,field", OBS_REFUSALS)
def test_observation_refusals_name_the_field(raw, field):
    with pytest.raises(PatrolConfigError) as info:
        Observation.from_json(raw, tz=TZ)
    assert f"field: {field}" in info.value.hint


# 2. Quiet config


def test_quiet_config_none_equals_defaults():
    assert QuietConfig.from_mapping(None) == QuietConfig.defaults()


def test_quiet_config_given_keys_override_and_rest_use_defaults():
    config = QuietConfig.from_mapping(
        {"daily_cap": 7, "speak_windows": ["09:00"], "active_hours": [6, 20]}
    )
    expected = dataclasses.replace(
        QuietConfig.defaults(),
        daily_cap=7,
        speak_windows=("09:00",),
        active_hours=(6, 20),
    )
    assert config == expected


QUIET_REFUSALS = [
    ({"active_hours": [8]}, "active_hours"),
    ({"active_hours": "8-22"}, "active_hours"),
    ({"active_hours": [8.5, 9]}, "active_hours"),
    ({"active_weekdays": []}, "active_weekdays"),
    ({"active_weekdays": [8]}, "active_weekdays"),
    ({"daily_cap": 0}, "daily_cap"),
    ({"after_user_min": True}, "after_user_min"),
    ({"speak_windows": []}, "speak_windows"),
    ({"speak_windows": [900]}, "speak_windows"),
    ({"speak_windows": ["1300"]}, "speak_windows"),
    ({"speak_windows": ["ab:cd"]}, "speak_windows"),
]


@pytest.mark.parametrize("raw,key", QUIET_REFUSALS)
def test_quiet_config_refusals_name_the_field(raw, key):
    with pytest.raises(PatrolConfigError) as info:
        QuietConfig.from_mapping(raw)
    assert f"quiet.{key}" in info.value.hint


# 3. Active time


def at(hour, day=4):
    return datetime(2026, 3, day, hour, 0, tzinfo=TZ)


ACTIVE_CASES = [
    (at(CONFIG.active_hours[0]), True),
    (at(CONFIG.active_hours[0] - 1), False),
    (at(CONFIG.active_hours[1]), False),
    (at(CONFIG.active_hours[1] - 1), True),
    (at(13, day=7), False),  # Saturday
]


@pytest.mark.parametrize("now,active", ACTIVE_CASES)
def test_active_time_boundaries_and_weekdays(now, active):
    assert is_active_time(now, CONFIG) is active
    plain = run(now=now)
    assert (plain.reason != "outside_active_hours") is active
    if not active:
        assert plain.allowed is False
        assert plain.eligible_ids == ()
        urgent = run(cand(urgent=True), now=now)
        assert (urgent.allowed, urgent.reason, urgent.eligible_ids) == (
            False, "outside_active_hours", (),
        )


# 4. Reasons: (reason, blocked inputs, allowed inputs)

AFTER = CONFIG.after_user_min
BETWEEN = CONFIG.between_posts_min
REASON_CASES = {
    "acked": (
        {"acks": [PatrolAck("t1", NOW + timedelta(hours=1))]},
        {"acks": [PatrolAck("t1", NOW - timedelta(hours=1))]},
    ),
    "approval_held:pending": (
        {"approvals": [approval("pending")]},
        {"approvals": []},
    ),
    "approval_held:rejected": (
        {"approvals": [approval("rejected", "s1")]},
        {"approvals": [approval("rejected", "other")]},
    ),
    "per_target_daily_cap_reached": (
        {"posts": target_posts(CONFIG.per_target_daily_cap)},
        {"posts": target_posts(CONFIG.per_target_daily_cap - 1)},
    ),
    "busy": ({"busy": True}, {"busy": False}),
    "user_active_recently": (
        {"last_user_at": minutes_ago(AFTER - 1)},
        {"last_user_at": minutes_ago(AFTER)},
    ),
    "recent_post": (
        {"posts": [post(minutes_ago(BETWEEN - 1))]},
        {"posts": [post(minutes_ago(BETWEEN))]},
    ),
    "recent_post:urgent_only_ignored": (
        {"posts": [post(minutes_ago(BETWEEN - 1))]},
        {"posts": [post(minutes_ago(1), urgent_only=True)]},
    ),
    "daily_cap_reached": (
        {"posts": fillers(CONFIG.daily_cap)},
        {"posts": fillers(CONFIG.daily_cap - 1)},
    ),
    "daily_cap_reached:urgent_only_ignored": (
        {"posts": fillers(CONFIG.daily_cap)},
        {"posts": fillers(CONFIG.daily_cap - 1) + fillers(1, urgent_only=True)},
    ),
    "not_in_speak_window": (
        {"now": LATE, "posts": [post(EARLY, targets=(("t1", "s1"),))]},
        {"now": NOW, "posts": [post(EARLY, targets=(("t1", "s1"),))]},
    ),
}


@pytest.mark.parametrize("name", sorted(REASON_CASES))
def test_single_input_change_toggles_exclusion(name):
    blocked, allowed = REASON_CASES[name]
    expected = name.split(":")[0]
    got = run(**blocked)
    assert (got.allowed, got.reason, got.eligible_ids) == (False, expected, ())
    ok = run(**allowed)
    assert (ok.allowed, ok.reason, ok.eligible_ids) == (True, "ok", ("t1",))


# 5. Urgent

URGENT_ALLOWED = [
    {"busy": True},
    {"last_user_at": minutes_ago(1)},
    {"posts": [post(minutes_ago(1))]},
    {"posts": fillers(CONFIG.daily_cap)},
    {"now": LATE, "posts": [post(EARLY, targets=(("t1", "s1"),))]},
]
URGENT_BLOCKED = [
    {"acks": [PatrolAck("t1", NOW + timedelta(hours=1))]},
    {"approvals": [approval("pending")]},
    {"posts": target_posts(CONFIG.per_target_daily_cap)},
]


@pytest.mark.parametrize("inputs", URGENT_ALLOWED)
def test_urgent_candidate_ignores_soft_silence(inputs):
    got = run(cand(urgent=True), **inputs)
    assert (got.allowed, got.eligible_ids) == (True, ("t1",))
    assert run(**inputs).allowed is False


@pytest.mark.parametrize("inputs", URGENT_BLOCKED)
def test_urgent_candidate_still_blocked_by_hard_silence(inputs):
    got = run(cand(urgent=True), **inputs)
    assert (got.allowed, got.eligible_ids) == (False, ())


# 6. Signature outside the speak window


def test_signature_outside_window_depends_on_latest_post_only():
    same = [post(EARLY, targets=(("t1", "s1"),))]
    got = run(now=LATE, posts=same)
    assert (got.allowed, got.reason) == (False, "not_in_speak_window")

    changed = [
        post(EARLY, targets=(("t1", "s1"),)),
        post(EARLY + timedelta(hours=1), targets=(("t1", "s2"),)),
    ]
    assert run(now=LATE, posts=changed).eligible_ids == ("t1",)


def test_never_posted_target_is_allowed_outside_window():
    got = run(now=LATE, posts=[post()])
    assert (got.allowed, got.eligible_ids) == (True, ("t1",))


# 7. Mixed candidates


def test_eligible_ids_keep_input_order_of_remaining_candidates():
    acks = [PatrolAck("b", NOW + timedelta(hours=1))]
    got = run(cand("c"), cand("b"), cand("a"), acks=acks)
    assert (got.allowed, got.reason, got.eligible_ids) == (True, "ok", ("c", "a"))


def test_all_candidates_excluded_by_same_reason_reports_it():
    got = run(cand("a"), cand("b"), busy=True)
    assert (got.allowed, got.reason, got.eligible_ids) == (False, "busy", ())


def test_candidates_excluded_by_different_reasons_are_all_refused():
    acks = [PatrolAck("a", NOW + timedelta(hours=1))]
    got = run(cand("a"), cand("b"), acks=acks, approvals=[approval("pending", target="b")])
    assert (got.allowed, got.reason, got.eligible_ids) == (False, "not_in_speak_window", ())


def test_no_candidates_reports_no_candidates():
    got = decide(obs(), CONFIG, PatrolPosts(()), PatrolAcks(()), NOW)
    assert (got.allowed, got.reason, got.eligible_ids) == (False, "no_candidates", ())


# 8. Acknowledgement


def test_ack_until_is_end_hour_on_same_local_date():
    assert compute_ack_until(NOW, CONFIG) == datetime(
        2026, 3, 4, CONFIG.active_hours[1], 0, tzinfo=TZ
    )


def test_ack_until_for_end_of_day_stays_on_same_local_date():
    config = QuietConfig.from_mapping({"active_hours": [8, 24]})
    got = compute_ack_until(NOW, config)
    assert got.date() == NOW.date()
    assert got.timetz().replace(tzinfo=None) > time(23, 59)
    assert got.utcoffset() == NOW.utcoffset()


def test_ack_until_rejects_naive_now():
    with pytest.raises(ValueError):
        compute_ack_until(datetime(2026, 3, 4, 13, 10), CONFIG)

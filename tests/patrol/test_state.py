"""Patrol state and ack tests (Issue #9006)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt.exceptions import MltgntError
from mltgnt.patrol.rules import PatrolApproval, PostTargetSnapshot, QuietConfig
from mltgnt.patrol import ack_reply_result
from mltgnt.patrol.replies import append_reply
from mltgnt.patrol.state import (
    PatrolStateError,
    ack_inbox_replies,
    ack_reply,
    expire_approvals,
    load_approvals,
    load_state,
    record_approval,
    record_post,
)

TZ = ZoneInfo("Asia/Tokyo")


def test_patrol_state_error_is_mltgnt_error_with_code() -> None:
    """Issue #9172 AC-1."""
    assert issubclass(PatrolStateError, MltgntError)
    assert issubclass(PatrolStateError, ValueError)
    assert PatrolStateError.code == "PATROL_STATE_INVALID"


@pytest.mark.parametrize(
    "filename,content",
    [
        ("posts.json", "{not json"),
        ("acks.json", '{"acks": "x"}\n'),
    ],
)
def test_corrupt_state_file_error_names_path_and_hint(
    tmp_path: Path,
    filename: str,
    content: str,
) -> None:
    """Issue #9172 AC-2."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    job_dir = state_dir / "patrol" / job_id
    job_dir.mkdir(parents=True)
    target = job_dir / filename
    target.write_text(content, encoding="utf-8")
    now = datetime(2026, 12, 8, 12, 0, tzinfo=TZ)

    with pytest.raises(PatrolStateError) as exc_info:
        load_state(state_dir, job_id, now)

    exc = exc_info.value
    assert str(target) in str(exc)
    assert exc.hint
    assert exc.code == "PATROL_STATE_INVALID"


def test_ack_reply_selects_thread_or_latest_space_post_and_expires_next_day(
    tmp_path: Path,
) -> None:
    """Issue #9006 AC-5."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    cfg = QuietConfig.defaults()
    t1 = datetime(2026, 12, 8, 13, 0, tzinfo=TZ)
    t2 = datetime(2026, 12, 8, 17, 0, tzinfo=TZ)

    record_post(
        state_dir,
        job_id,
        space="room-a",
        post_id="msg-1",
        thread_id="msg-1",
        posted_at=t1,
        targets=(PostTargetSnapshot("t:1", "s1"),),
        urgent_only=False,
        config=cfg,
        now=t1,
    )
    record_post(
        state_dir,
        job_id,
        space="room-a",
        post_id="msg-2",
        thread_id="msg-2",
        posted_at=t2,
        targets=(PostTargetSnapshot("t:2", "s2"),),
        urgent_only=False,
        config=cfg,
        now=t2,
    )

    by_thread = ack_reply(state_dir, job_id, "room-a", "msg-1", t2)
    assert by_thread == {"t:1"}

    by_latest = ack_reply(state_dir, job_id, "room-a", None, t2)
    assert by_latest == {"t:2"}

    posts_path = state_dir / "patrol" / job_id / "posts.json"
    acks_path = state_dir / "patrol" / job_id / "acks.json"
    posts_after = json.loads(posts_path.read_text(encoding="utf-8"))
    acks_after = json.loads(acks_path.read_text(encoding="utf-8"))
    assert posts_after["posts"]
    assert acks_after["acks"]

    next_day = datetime(2026, 12, 9, 10, 0, tzinfo=TZ)
    reloaded = load_state(state_dir, job_id, next_day)
    assert reloaded.posts.posts == ()
    assert reloaded.acks.acks == ()

    record_post(
        state_dir,
        job_id,
        space="room-a",
        post_id="msg-3",
        thread_id="msg-3",
        posted_at=next_day,
        targets=(PostTargetSnapshot("t:3", "s3"),),
        urgent_only=False,
        config=cfg,
        now=next_day,
    )
    parsed = json.loads(posts_path.read_text(encoding="utf-8"))
    assert len(parsed["posts"]) == 1
    assert "posted_at" in parsed["posts"][0]


def test_record_post_supports_active_hours_ending_at_midnight(tmp_path: Path) -> None:
    """active_hours end 24 must not crash ack_until and must reset next day."""
    state_dir = tmp_path / "state"
    cfg = QuietConfig.from_mapping({"active_hours": [0, 24]})
    t1 = datetime(2026, 12, 8, 23, 30, tzinfo=TZ)
    record_post(
        state_dir,
        "patrol_job",
        space="room-a",
        post_id="msg-1",
        thread_id="msg-1",
        posted_at=t1,
        targets=(PostTargetSnapshot(id="t:1", signature="s"),),
        urgent_only=False,
        config=cfg,
        now=t1,
    )
    assert ack_reply(state_dir, "patrol_job", "room-a", None, t1) == {"t:1"}
    st = load_state(state_dir, "patrol_job", t1)
    assert st.acks.acks[0].until.date() == t1.date()
    nxt = load_state(state_dir, "patrol_job", t1 + timedelta(hours=1))
    assert nxt.posts.posts == ()
    assert nxt.acks.acks == ()


def _pending_approval(
    *,
    post_id: str = "msg-1",
    expires_at: datetime,
    created_at: datetime,
) -> PatrolApproval:
    return PatrolApproval(
        approval_id=f"ID-{post_id}",
        post_id=post_id,
        thread_id=post_id,
        space="room-a",
        skill="speak",
        declaration="RUN",
        payload="x",
        targets=(PostTargetSnapshot("t:1", "sig1"),),
        created_at=created_at,
        expires_at=expires_at,
        status="pending",
    )


def _room_a_pending_proposal_on_msg_1(
    tmp_path: Path,
) -> tuple[Path, datetime]:
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    cfg = QuietConfig.defaults()
    t1 = datetime(2026, 12, 8, 13, 0, tzinfo=TZ)
    record_post(
        state_dir,
        job_id,
        space="room-a",
        post_id="msg-1",
        thread_id="msg-1",
        posted_at=t1,
        targets=(PostTargetSnapshot("t:1", "s1"),),
        urgent_only=False,
        config=cfg,
        now=t1,
    )
    expires = t1.replace(hour=23)
    record_approval(
        state_dir,
        job_id,
        _pending_approval(expires_at=expires, created_at=t1),
        t1,
    )
    return state_dir, t1


def test_ack_reply_result_approves_when_text_names_open_proposal(
    tmp_path: Path,
) -> None:
    """Issue #9864."""
    state_dir, t1 = _room_a_pending_proposal_on_msg_1(tmp_path)

    result = ack_reply_result(
        state_dir, "patrol_job", "room-a", "msg-1", t1, text="ok ID-msg-1"
    )

    assert result.approval_id == "ID-msg-1"
    assert load_approvals(state_dir, "patrol_job", t1)[0].status == "approved"


def test_ack_reply_result_rejects_when_cancel_names_open_proposal(
    tmp_path: Path,
) -> None:
    """Issue #9864."""
    state_dir, t1 = _room_a_pending_proposal_on_msg_1(tmp_path)

    result = ack_reply_result(
        state_dir, "patrol_job", "room-a", "msg-1", t1, text="cancel ID-msg-1"
    )

    assert result.approval_id == "ID-msg-1"
    assert load_approvals(state_dir, "patrol_job", t1)[0].status == "rejected"


@pytest.mark.parametrize(
    "text",
    [
        "please cancel ID-msg-1",
        "ID-msg-1 cancel",
        "ok but cancel ID-msg-1",
    ],
)
def test_ack_reply_result_leaves_proposal_open_when_cancel_word_is_not_leading(
    tmp_path: Path,
    text: str,
) -> None:
    """Issue #9960."""
    state_dir, t1 = _room_a_pending_proposal_on_msg_1(tmp_path)

    result = ack_reply_result(
        state_dir, "patrol_job", "room-a", "msg-1", t1, text=text
    )

    assert result.approval_id is None
    assert result.target_ids == frozenset({"t:1"})
    assert load_approvals(state_dir, "patrol_job", t1)[0].status == "pending"


def test_ack_reply_result_thanks_acks_without_changing_approval(
    tmp_path: Path,
) -> None:
    """Issue #9864."""
    state_dir, t1 = _room_a_pending_proposal_on_msg_1(tmp_path)

    result = ack_reply_result(
        state_dir, "patrol_job", "room-a", "msg-1", t1, text="thanks"
    )

    assert result.approval_id is None
    assert result.target_ids == frozenset({"t:1"})
    assert load_approvals(state_dir, "patrol_job", t1)[0].status == "pending"


def test_ack_reply_target_ids_match_ack_reply_result(tmp_path: Path) -> None:
    """Issue #9864."""
    state_dir, t1 = _room_a_pending_proposal_on_msg_1(tmp_path)
    kwargs = dict(
        state_dir=state_dir,
        job_id="patrol_job",
        space="room-a",
        thread="msg-1",
        now=t1,
        text="thanks",
    )

    result = ack_reply_result(**kwargs)
    legacy = ack_reply(**kwargs)

    assert legacy == set(result.target_ids) == {"t:1"}


def test_expired_proposal_ignores_later_approval(tmp_path: Path) -> None:
    """Issue #9313."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    cfg = QuietConfig.defaults()
    t1 = datetime(2026, 12, 8, 13, 0, tzinfo=TZ)
    expires = t1.replace(hour=14)
    record_post(
        state_dir,
        job_id,
        space="room-a",
        post_id="msg-1",
        thread_id="msg-1",
        posted_at=t1,
        targets=(PostTargetSnapshot("t:1", "s1"),),
        urgent_only=False,
        config=cfg,
        now=t1,
    )
    record_approval(
        state_dir,
        job_id,
        _pending_approval(expires_at=expires, created_at=t1),
        t1,
    )
    late = datetime(2026, 12, 8, 15, 0, tzinfo=TZ)
    expired = expire_approvals(state_dir, job_id, late)
    assert len(expired) == 1
    assert expired[0].status == "expired"
    result = ack_reply_result(state_dir, job_id, "room-a", "msg-1", late, text="ok")
    assert result.approval_id is None
    st = load_approvals(state_dir, job_id, late)
    assert st[0].status == "expired"


def test_load_approvals_drops_finished_after_seven_days(tmp_path: Path) -> None:
    """Issue #9313."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    base = datetime(2026, 12, 1, 12, 0, tzinfo=TZ)
    now = datetime(2026, 12, 8, 12, 0, tzinfo=TZ)

    def appr(status: str, *, day_offset: int, post_id: str) -> PatrolApproval:
        created = base + timedelta(days=day_offset)
        return PatrolApproval(
            approval_id=f"ID-{post_id}",
            post_id=post_id,
            thread_id=post_id,
            space="room-a",
            skill="speak",
            declaration="RUN",
            payload=None,
            targets=(),
            created_at=created,
            expires_at=created.replace(hour=23),
            status=status,
        )

    for status, offset, pid in [
        ("rejected", 0, "old-rej"),
        ("expired", 0, "old-exp"),
        ("done", 0, "old-done"),
        ("failed", 0, "old-fail"),
        ("pending", 0, "keep-pend"),
        ("approved", 1, "keep-appr"),
        ("rejected", 1, "young-rej"),
    ]:
        record_approval(state_dir, job_id, appr(status, day_offset=offset, post_id=pid), base)

    loaded = load_approvals(state_dir, job_id, now)
    kept = {a.post_id for a in loaded}
    assert kept == {"keep-pend", "keep-appr", "young-rej"}


def _record_threaded_post(
    state_dir: Path,
    job_id: str,
    *,
    post_id: str,
    thread_id: str,
    target: str,
    at: datetime,
) -> None:
    record_post(
        state_dir,
        job_id,
        space="room-a",
        post_id=post_id,
        thread_id=thread_id,
        posted_at=at,
        targets=(PostTargetSnapshot(target, f"sig-{target}"),),
        urgent_only=False,
        config=QuietConfig.defaults(),
        now=at,
    )


def _threaded_approval(
    *,
    post_id: str,
    thread_id: str,
    created_at: datetime,
    approval_id: str = "AB2C",
    status: str = "pending",
) -> PatrolApproval:
    return PatrolApproval(
        approval_id=approval_id,
        post_id=post_id,
        thread_id=thread_id,
        space="room-a",
        skill="speak",
        declaration="RUN",
        payload="x",
        targets=(PostTargetSnapshot("t:1", "sig1"),),
        created_at=created_at,
        expires_at=created_at.replace(hour=23),
        status=status,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [("ok", "approved"), ("cancel", "rejected")],
    ids=["approve", "reject"],
)
def test_ack_reply_decides_proposal_on_threaded_reply(
    tmp_path: Path, text: str, expected: str
) -> None:
    """Issue #9402 AC-3, AC-4: a reply in the thread reaches a threaded proposal."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    t1 = datetime(2026, 12, 8, 13, 0, tzinfo=TZ)
    t2 = datetime(2026, 12, 8, 17, 0, tzinfo=TZ)
    _record_threaded_post(
        state_dir, job_id, post_id="root", thread_id="root", target="t:1", at=t1
    )
    _record_threaded_post(
        state_dir, job_id, post_id="reply-1", thread_id="root", target="t:1", at=t2
    )
    record_approval(
        state_dir,
        job_id,
        _threaded_approval(post_id="reply-1", thread_id="root", created_at=t2),
        t2,
    )

    ack_reply(state_dir, job_id, "room-a", "root", t2, text=text)

    (appr,) = load_approvals(state_dir, job_id, t2)
    assert appr.post_id == "reply-1"
    assert appr.status == expected


def test_ack_reply_acks_all_posts_in_thread(tmp_path: Path) -> None:
    """Issue #9402 AC-5."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    t1 = datetime(2026, 12, 8, 13, 0, tzinfo=TZ)
    t2 = datetime(2026, 12, 8, 17, 0, tzinfo=TZ)
    _record_threaded_post(
        state_dir, job_id, post_id="root", thread_id="root", target="a", at=t1
    )
    _record_threaded_post(
        state_dir, job_id, post_id="reply-1", thread_id="root", target="b", at=t2
    )
    _record_threaded_post(
        state_dir, job_id, post_id="other", thread_id="other", target="c", at=t2
    )

    acked = ack_reply(state_dir, job_id, "room-a", "root", t2)

    assert acked == {"a", "b"}
    st = load_state(state_dir, job_id, t2)
    assert {a.target_id for a in st.acks.acks} == {"a", "b"}


def _two_pending_in_root_thread(state_dir: Path, job_id: str, at: datetime) -> None:
    _record_threaded_post(
        state_dir, job_id, post_id="root", thread_id="root", target="t:1", at=at
    )
    _record_threaded_post(
        state_dir, job_id, post_id="reply-1", thread_id="root", target="t:1", at=at
    )
    record_approval(
        state_dir,
        job_id,
        _threaded_approval(
            post_id="root",
            thread_id="root",
            created_at=at - timedelta(hours=1),
            approval_id="K7QX",
        ),
        at,
    )
    record_approval(
        state_dir,
        job_id,
        _threaded_approval(
            post_id="reply-1", thread_id="root", created_at=at, approval_id="M3RT"
        ),
        at,
    )


def _statuses(state_dir: Path, job_id: str, now: datetime) -> dict[str, str]:
    return {a.post_id: a.status for a in load_approvals(state_dir, job_id, now)}


def test_ack_reply_id_picks_older_pending_in_same_thread(tmp_path: Path) -> None:
    """Issue #9470 AC-2."""
    state_dir = tmp_path / "state"
    t2 = datetime(2026, 12, 8, 17, 0, tzinfo=TZ)
    _two_pending_in_root_thread(state_dir, "patrol_job", t2)

    ack_reply(state_dir, "patrol_job", "room-a", "root", t2, text="ok k7qx")

    assert _statuses(state_dir, "patrol_job", t2) == {
        "root": "approved",
        "reply-1": "pending",
    }


def test_ack_reply_id_ignores_thread_when_thread_is_none(tmp_path: Path) -> None:
    """Issue #9470 AC-3."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    t1 = datetime(2026, 12, 8, 13, 0, tzinfo=TZ)
    t2 = datetime(2026, 12, 8, 17, 0, tzinfo=TZ)
    _record_threaded_post(
        state_dir, job_id, post_id="prop", thread_id="day", target="t:1", at=t1
    )
    record_approval(
        state_dir,
        job_id,
        _threaded_approval(
            post_id="prop", thread_id="day", created_at=t1, approval_id="K7QX"
        ),
        t1,
    )
    _record_threaded_post(
        state_dir, job_id, post_id="later", thread_id="other", target="t:2", at=t2
    )

    ack_reply(state_dir, job_id, "room-a", None, t2, text="OK K7QX")

    assert _statuses(state_dir, job_id, t2) == {"prop": "approved"}


@pytest.mark.parametrize(
    ("pending_count", "expected"),
    [(1, {"root": "approved"}), (2, {"root": "pending", "reply-1": "pending"})],
    ids=["single", "two"],
)
def test_ack_reply_without_id_needs_single_pending(
    tmp_path: Path, pending_count: int, expected: dict[str, str]
) -> None:
    """Issue #9470 AC-4."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    t2 = datetime(2026, 12, 8, 17, 0, tzinfo=TZ)
    if pending_count == 2:
        _two_pending_in_root_thread(state_dir, job_id, t2)
    else:
        _record_threaded_post(
            state_dir, job_id, post_id="root", thread_id="root", target="t:1", at=t2
        )
        record_approval(
            state_dir,
            job_id,
            _threaded_approval(post_id="root", thread_id="root", created_at=t2),
            t2,
        )

    ack_reply(state_dir, job_id, "room-a", "root", t2, text="ok")

    assert _statuses(state_dir, job_id, t2) == expected


def test_ack_reply_id_cancel_rejects_only_that_proposal(tmp_path: Path) -> None:
    """Issue #9470 AC-5."""
    state_dir = tmp_path / "state"
    t2 = datetime(2026, 12, 8, 17, 0, tzinfo=TZ)
    _two_pending_in_root_thread(state_dir, "patrol_job", t2)

    ack_reply(state_dir, "patrol_job", "room-a", "root", t2, text="cancel M3RT")

    assert _statuses(state_dir, "patrol_job", t2) == {
        "root": "pending",
        "reply-1": "rejected",
    }


def test_approval_row_without_id_is_invalid(tmp_path: Path) -> None:
    """Issue #9470 AC-8."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    t1 = datetime(2026, 12, 8, 13, 0, tzinfo=TZ)
    record_approval(
        state_dir,
        job_id,
        _threaded_approval(post_id="p", thread_id="p", created_at=t1),
        t1,
    )
    path = state_dir / "patrol" / job_id / "approvals.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["approvals"][0]["approval_id"]
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(PatrolStateError, match="approval_id"):
        load_approvals(state_dir, job_id, t1)


def test_ack_reply_id_of_finished_proposal_affects_nothing(tmp_path: Path) -> None:
    """Issue #9470 AC-9."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    t2 = datetime(2026, 12, 8, 17, 0, tzinfo=TZ)
    _record_threaded_post(
        state_dir, job_id, post_id="root", thread_id="root", target="t:1", at=t2
    )
    record_approval(
        state_dir,
        job_id,
        _threaded_approval(
            post_id="root",
            thread_id="root",
            created_at=t2,
            approval_id="K7QX",
            status="done",
        ),
        t2,
    )
    record_approval(
        state_dir,
        job_id,
        _threaded_approval(
            post_id="reply-1", thread_id="root", created_at=t2, approval_id="M3RT"
        ),
        t2,
    )

    ack_reply(state_dir, job_id, "room-a", "root", t2, text="ok K7QX")

    assert _statuses(state_dir, job_id, t2) == {"root": "done", "reply-1": "pending"}


def test_rows_without_thread_id_read_post_id_as_root(tmp_path: Path) -> None:
    """Issue #9402 AC-7."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    job_dir = state_dir / "patrol" / job_id
    job_dir.mkdir(parents=True)
    t1 = datetime(2026, 12, 8, 13, 0, tzinfo=TZ)
    (job_dir / "posts.json").write_text(
        json.dumps(
            {
                "posts": [
                    {
                        "space": "room-a",
                        "post_id": "old-post",
                        "posted_at": t1.isoformat(),
                        "ack_until": t1.replace(hour=23).isoformat(),
                        "urgent_only": False,
                        "targets": [{"id": "t:1", "signature": "s1"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (job_dir / "approvals.json").write_text(
        json.dumps(
            {
                "approvals": [
                    {
                        "approval_id": "OLD2",
                        "post_id": "old-post",
                        "space": "room-a",
                        "skill": "speak",
                        "declaration": "RUN",
                        "payload": None,
                        "targets": [{"id": "t:1", "signature": "s1"}],
                        "created_at": t1.isoformat(),
                        "expires_at": t1.replace(hour=23).isoformat(),
                        "status": "pending",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    assert load_state(state_dir, job_id, t1).posts.posts[0].thread_id == "old-post"
    assert load_approvals(state_dir, job_id, t1)[0].thread_id == "old-post"

    _record_threaded_post(
        state_dir, job_id, post_id="new", thread_id="old-post", target="t:2", at=t1
    )
    record_approval(
        state_dir,
        job_id,
        _threaded_approval(post_id="new", thread_id="old-post", created_at=t1),
        t1,
    )

    for name, key in (("posts.json", "posts"), ("approvals.json", "approvals")):
        rows = json.loads((job_dir / name).read_text(encoding="utf-8"))[key]
        assert len(rows) == 2
        assert all(row["thread_id"] == "old-post" for row in rows)


def test_non_string_thread_id_is_invalid_state(tmp_path: Path) -> None:
    """Issue #9402."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    t1 = datetime(2026, 12, 8, 13, 0, tzinfo=TZ)
    _record_threaded_post(
        state_dir, job_id, post_id="p", thread_id="p", target="t:1", at=t1
    )
    posts_path = state_dir / "patrol" / job_id / "posts.json"
    data = json.loads(posts_path.read_text(encoding="utf-8"))
    data["posts"][0]["thread_id"] = 1
    posts_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(PatrolStateError):
        load_state(state_dir, job_id, t1)


def test_thread_id_round_trip(tmp_path: Path) -> None:
    """Issue #9402 AC-8."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    t1 = datetime(2026, 12, 8, 13, 0, tzinfo=TZ)
    _record_threaded_post(
        state_dir, job_id, post_id="reply-1", thread_id="root", target="t:1", at=t1
    )
    written = _threaded_approval(post_id="reply-1", thread_id="root", created_at=t1)
    record_approval(state_dir, job_id, written, t1)

    (post,) = load_state(state_dir, job_id, t1).posts.posts
    assert (post.post_id, post.thread_id) == ("reply-1", "root")
    assert load_approvals(state_dir, job_id, t1) == (written,)


def test_ack_inbox_replies_second_call_returns_empty(tmp_path: Path) -> None:
    """Issue #10199."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    inbox = tmp_path / "inbox"
    cfg = QuietConfig.defaults()
    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    record_post(
        state_dir,
        job_id,
        space="room-a",
        post_id="msg-1",
        thread_id="msg-1",
        posted_at=now,
        targets=(PostTargetSnapshot("t:1", "s1"),),
        urgent_only=False,
        config=cfg,
        now=now,
    )
    from mltgnt.patrol.replies import PatrolReply

    append_reply(
        inbox,
        PatrolReply(space="room-a", thread="msg-1", text="thanks", at=now),
    )

    first = ack_inbox_replies(state_dir, job_id, inbox, now)
    second = ack_inbox_replies(state_dir, job_id, inbox, now)

    assert len(first) == 1
    assert first[0].target_ids == frozenset({"t:1"})
    assert second == ()


def test_ack_inbox_replies_skips_replies_before_now_day(tmp_path: Path) -> None:
    """Issue #10199."""
    state_dir = tmp_path / "state"
    job_id = "patrol_job"
    inbox = tmp_path / "inbox"
    cfg = QuietConfig.defaults()
    today = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    yesterday = today - timedelta(days=1)
    record_post(
        state_dir,
        job_id,
        space="room-a",
        post_id="msg-1",
        thread_id="msg-1",
        posted_at=today,
        targets=(PostTargetSnapshot("t:1", "s1"),),
        urgent_only=False,
        config=cfg,
        now=today,
    )
    from mltgnt.patrol.replies import PatrolReply

    append_reply(
        inbox,
        PatrolReply(space="room-a", thread="msg-1", text="thanks", at=yesterday),
    )

    results = ack_inbox_replies(state_dir, job_id, inbox, today)

    assert results == ()
    assert load_state(state_dir, job_id, today).acks.acks == ()

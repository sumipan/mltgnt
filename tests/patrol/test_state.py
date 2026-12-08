"""Patrol state and ack tests (Issue #9006)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from mltgnt.patrol.rules import QuietConfig, PostTargetSnapshot
from mltgnt.patrol.state import ack_reply, load_state, record_post

TZ = ZoneInfo("Asia/Tokyo")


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

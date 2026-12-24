from datetime import datetime, timezone

from mltgnt.ask import store as ask_store
from mltgnt.patrol import state as patrol_state
from mltgnt.patrol.replies import PatrolReply, append_reply, read_replies


def test_ask_lock_file_created(tmp_path):
    d = tmp_path / "asks"
    with ask_store._exclusive_lock(d):
        pass
    assert (d / ".asks.lock").exists()


def test_patrol_lock_file_created(tmp_path):
    d = tmp_path / "job"
    with patrol_state._exclusive_lock(d):
        pass
    assert (d / ".lock").exists()


def test_append_reply_roundtrip_in_order(tmp_path):
    at = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc)
    r1 = PatrolReply(space="s", thread="t", text="one", at=at)
    r2 = PatrolReply(space="s", thread="t", text="two", at=at)
    append_reply(tmp_path / "inbox", r1)
    append_reply(tmp_path / "inbox", r2)
    got, _ = read_replies(tmp_path / "inbox", {}, at.date())
    assert [r.text for r in got] == ["one", "two"]

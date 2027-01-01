from __future__ import annotations

import logging
from datetime import date

import pytest

from mltgnt.exceptions import ScheduleConfigError
from mltgnt.scheduler import PersonaScheduler, ScheduleJob
from mltgnt.scheduler.state import SchedulePaths

DAY1 = date(2026, 1, 1)
DAY2 = date(2026, 1, 2)


class _Client:
    def __init__(self, ids=None) -> None:
        self.calls: list[tuple] = []
        self._n = 0
        self._ids = ids

    def post(self, text, space, thread=None, *, extra=None):
        self.calls.append((text, space, thread, extra))
        self._n += 1
        if self._ids == "none":
            return None
        if self._ids == "bare":
            return f"{self._n}.0"
        return f"{space}:{self._n}.0"


def _job(jid="j1", **kw) -> ScheduleJob:
    d = {"id": jid, "action": "noop", "space": "C1", "notify": "post",
         "mode": "scheduled", "every_day_at": "09:00", "daily_thread": "news"}
    d.update(kw)
    if d.get("space") is None:
        d.pop("space", None)
    return ScheduleJob.from_dict(d, default_timezone="UTC")


def _sched(tmp_path, client, jobs, monkeypatch, day=DAY1):
    s = PersonaScheduler(client, state_dir=tmp_path / "state", jobs=jobs, timezone="UTC")
    s._today = day
    monkeypatch.setattr(s, "_daily_thread_date", lambda job: s._today)
    return s


def test_second_post_replies_to_first(tmp_path, monkeypatch):
    c = _Client()
    a, b = _job("a"), _job("b")
    s = _sched(tmp_path, c, [a, b], monkeypatch)
    s._post_with_id(a, "x")
    s._post_with_id(b, "y")
    assert c.calls[0][2] is None
    assert c.calls[1][2] == "1.0"


def test_new_date_starts_new_thread(tmp_path, monkeypatch):
    c = _Client()
    a = _job()
    s = _sched(tmp_path, c, [a], monkeypatch)
    s._post_with_id(a, "1")
    s._today = DAY2
    s._post_with_id(a, "2")
    s._post_with_id(a, "3")
    assert [x[2] for x in c.calls] == [None, None, "2.0"]


def test_second_scheduler_reuses_parent(tmp_path, monkeypatch):
    c = _Client()
    a = _job()
    _sched(tmp_path, c, [a], monkeypatch)._post_with_id(a, "1")
    _sched(tmp_path, c, [a], monkeypatch)._post_with_id(a, "2")
    assert c.calls[1][2] == "1.0"


def test_spaces_do_not_cross(tmp_path, monkeypatch):
    c = _Client()
    a, b = _job("a", space="C1"), _job("b", space="C2")
    s = _sched(tmp_path, c, [a, b], monkeypatch)
    s._post_with_id(a, "x")
    s._post_with_id(b, "y")
    assert c.calls[0][2] is None and c.calls[1][2] is None
    s._post_with_id(b, "z")
    assert c.calls[2][2] == "2.0"


def test_broken_state_file(tmp_path, monkeypatch, caplog):
    c = _Client()
    a = _job()
    s = _sched(tmp_path, c, [a], monkeypatch)
    p = s.paths.daily_thread_path("news", DAY1)
    p.parent.mkdir(parents=True)
    p.write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        s._post_with_id(a, "x")
    assert c.calls[0][2] is None
    assert len([r for r in caplog.records if str(p) in r.getMessage()]) == 1
    assert s.paths.load_daily_thread("news", DAY1) == {"C1": "1.0"}


@pytest.mark.parametrize("ids", ["none", "bare"])
def test_unusable_result_records_nothing(tmp_path, monkeypatch, ids):
    c = _Client(ids)
    a = _job()
    s = _sched(tmp_path, c, [a], monkeypatch)
    s._post_with_id(a, "1")
    s._post_with_id(a, "2")
    assert [x[2] for x in c.calls] == [None, None]
    assert not s.paths.daily_thread_dir.exists()


def test_prune(tmp_path):
    paths = SchedulePaths(tmp_path)
    old = paths.daily_thread_path("a_b/c", date(2026, 1, 1))
    new = paths.daily_thread_path("a_b/c", date(2026, 3, 1))
    paths.save_daily_thread("a_b/c", date(2026, 1, 1), {"C": "1"})
    paths.save_daily_thread("a_b/c", date(2026, 3, 1), {"C": "1"})
    assert paths.prune(date(2026, 3, 5), 30) == 1
    assert not old.exists() and new.exists()
    assert "/" not in old.name


def test_explicit_thread_skips_state(tmp_path, monkeypatch):
    c = _Client()
    a = _job()
    s = _sched(tmp_path, c, [a], monkeypatch)
    s._post_with_id(a, "x", thread="9.9")
    assert c.calls[0][2] == "9.9"
    assert not s.paths.daily_thread_dir.exists()


def test_job_without_key_writes_nothing(tmp_path, monkeypatch):
    c = _Client()
    d = {"id": "p", "action": "noop", "space": "C1", "notify": "post",
         "mode": "scheduled", "every_day_at": "09:00"}
    a = ScheduleJob.from_dict(d, default_timezone="UTC")
    s = _sched(tmp_path, c, [a], monkeypatch)
    s._post_with_id(a, "1")
    s._post_with_id(a, "2")
    assert [x[2] for x in c.calls] == [None, None]
    assert not s.paths.daily_thread_dir.exists()


@pytest.mark.parametrize("value", ["", "  ", 3, None])
def test_invalid_value(value):
    with pytest.raises(ScheduleConfigError) as ei:
        _job(daily_thread=value)
    assert ei.value.hint


def test_requires_notify_post():
    with pytest.raises(ScheduleConfigError) as ei:
        _job(notify="silent", space=None)
    assert ei.value.hint

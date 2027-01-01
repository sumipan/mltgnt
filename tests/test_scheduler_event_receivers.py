from __future__ import annotations

import logging
from datetime import date

from mltgnt.scheduler import PersonaScheduler, ScheduleJob
from mltgnt.interfaces.events import RunEvent


class _Client:
    def __init__(self, mode="full") -> None:
        self.mode = mode
        self.calls: list[tuple] = []
        self._n = 0

    def post(self, text, space, thread=None, *, extra=None):
        self.calls.append((text, space, thread, extra))
        self._n += 1
        if self.mode == "none":
            return None
        if self.mode == "bare":
            return f"{self._n}.0"
        return f"{space}:{self._n}.0"


def _job(jid="j1", **kw) -> ScheduleJob:
    d = {"id": jid, "action": "noop", "space": "C1", "notify": "post",
         "mode": "scheduled", "every_day_at": "09:00"}
    d.update(kw)
    if d.get("space") is None:
        d.pop("space", None)
    return ScheduleJob.from_dict(d, default_timezone="UTC")


def _sched(tmp_path, client, jobs, receivers, slack=True, **kw):
    return PersonaScheduler(
        client if slack else None,
        state_dir=tmp_path / "state",
        jobs=jobs,
        timezone="UTC",
        event_receivers=receivers,
        **kw,
    )


def test_event_fields(tmp_path):
    got: list[RunEvent] = []
    job = _job(persona="p")
    s = _sched(tmp_path, _Client(), [job], [got.append])
    assert s._post_with_id(job, "hello") == "C1:1.0"
    (ev,) = got
    assert ev.kind == "scheduled_post" and ev.phase == "finished"
    assert ev.persona == "p" and ev.text == "hello" and ev.job_id == "j1"
    assert int(ev.run_id, 16) >= 0 and ev.run_id
    assert ev.at.tzinfo is not None
    assert ev.conversation_id == "C1:1.0"


def test_no_persona_is_empty(tmp_path):
    got = []
    job = _job()
    _sched(tmp_path, _Client(), [job], [got.append])._post_with_id(job, "x")
    assert got[0].persona == ""


def test_bare_id_starts_thread(tmp_path):
    got = []
    job = _job()
    _sched(tmp_path, _Client("bare"), [job], [got.append])._post_with_id(job, "x")
    assert got[0].conversation_id == "C1:1.0"


def test_explicit_thread(tmp_path):
    got = []
    job = _job()
    s = _sched(tmp_path, _Client(), [job], [got.append])
    s._post_with_id(job, "x", "9.9")
    assert got[0].conversation_id == "C1:9.9"


def test_default_post_kwargs_thread(tmp_path):
    got = []
    job = _job()
    s = _sched(tmp_path, _Client(), [job], [got.append], default_post_kwargs={"thread_ts": "5.5"})
    s._post_with_id(job, "x")
    assert got[0].conversation_id == "C1:5.5"


def test_daily_thread(tmp_path, monkeypatch):
    got = []
    a, b = _job("a", daily_thread="g"), _job("b", daily_thread="g")
    s = _sched(tmp_path, _Client(), [a, b], [got.append])
    monkeypatch.setattr(s, "_daily_thread_date", lambda job: date(2026, 1, 1))
    s._post_with_id(a, "1")
    s._post_with_id(b, "2")
    assert [e.conversation_id for e in got] == ["C1:1.0", "C1:1.0"]


def test_daily_thread_lock_released(tmp_path, monkeypatch):
    states = []
    job = _job(daily_thread="g")
    s = _sched(tmp_path, _Client(), [job], [lambda e: states.append(s._daily_thread_lock.locked())])
    monkeypatch.setattr(s, "_daily_thread_date", lambda j: date(2026, 1, 1))
    s._post_with_id(job, "1")
    assert states == [False]


def test_silent_emits_nothing(tmp_path):
    got = []
    job = _job(notify="silent", space=None)
    _sched(tmp_path, _Client(), [job], [got.append])._post_with_id(job, "x")
    assert got == []


def test_no_client_emits_nothing(tmp_path):
    got = []
    job = _job()
    assert _sched(tmp_path, _Client(), [job], [got.append], slack=False)._post_with_id(job, "x") is None
    assert got == []


def test_none_result_emits_nothing(tmp_path):
    got = []
    job = _job()
    assert _sched(tmp_path, _Client("none"), [job], [got.append])._post_with_id(job, "x") is None
    assert got == []


def test_raising_receiver(tmp_path, caplog):
    got = []

    def bad(e):
        raise RuntimeError("boom")

    job = _job()
    c = _Client()
    s = _sched(tmp_path, c, [job], [bad, got.append])
    with caplog.at_level(logging.WARNING):
        assert s._post_with_id(job, "x") == "C1:1.0"
    assert len(c.calls) == 1 and len(got) == 1
    assert len([r for r in caplog.records if "event receiver raised" in r.getMessage()]) == 1


def test_unbuildable_conversation_id(tmp_path):
    got = []
    job = _job()
    s = _sched(tmp_path, _Client(), [job], [got.append])
    s.notify_channel = lambda j: ""
    assert s._post_with_id(job, "x") == ":1.0"
    assert got[0].conversation_id == ""


def test_job_id_default_none():
    from datetime import datetime, timezone

    ev = RunEvent(kind="turn", phase="started", run_id="r", conversation_id="c", persona="p",
                  at=datetime.now(timezone.utc))
    assert ev.job_id is None

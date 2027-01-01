from __future__ import annotations

from mltgnt.scheduler import PersonaScheduler, ScheduleJob
from mltgnt.skill.outcome import Outcome

DISPLAY = {"username": "bot", "icon_emoji": ":robot:"}


class _BothClient:
    def __init__(self) -> None:
        self.post_calls: list[tuple] = []
        self.legacy_calls: list[tuple] = []

    def post(self, text, space, thread=None, *, extra=None):
        self.post_calls.append((text, space, thread, extra))
        return "C1:111.222"

    def post_message(self, *args, **kwargs):
        self.legacy_calls.append((args, kwargs))
        return {"ts": "999"}


_PROBE_NAMES = ('echo',)


def _as_skill(fields: dict) -> dict:
    """Route a probe name through ``action: skill``; the probe is plugged in by ``_plug``."""
    name = fields.get("action")
    if name in _PROBE_NAMES:
        fields["action"] = "skill"
        fields["action_args"] = {**fields.get("action_args", {}), "probe": name}
    return fields


def _plug(sched, actions) -> None:
    if not actions:
        return
    original = sched._actions["skill"]
    sched._actions["skill"] = lambda j: (
        actions[j.action_args["probe"]](j) if "probe" in j.action_args else original(j)
    )


def _job(**kw) -> ScheduleJob:
    d = {"id": "j1", "action": "echo", "space": "C1", "notify": "post", "mode": "scheduled", "every_day_at": "09:00"}
    d.update(kw)
    _as_skill(d)
    if d.get("space") is None:
        d.pop("space", None)
    return ScheduleJob.from_dict(d, default_timezone="UTC")


def _sched(tmp_path, client, job, display=DISPLAY, actions=None):
    kw = {"default_post_kwargs": display} if display is not None else {}
    sched = PersonaScheduler(
        client,
        state_dir=tmp_path / "state",
        jobs=[job],
        timezone="UTC",
        **kw,
    )
    _plug(sched, actions)
    return sched


def test_post_with_display_options_uses_media_post_only(tmp_path):
    c = _BothClient()
    job = _job()
    s = _sched(tmp_path, c, job)
    assert s._post_with_id(job, "hello") == "C1:111.222"
    assert len(c.post_calls) == 1
    text, space, thread, extra = c.post_calls[0]
    assert extra == DISPLAY
    assert thread is None
    assert c.legacy_calls == []


def test_thread_ts_goes_to_thread_argument(tmp_path):
    c = _BothClient()
    job = _job()
    s = _sched(tmp_path, c, job, display={**DISPLAY, "thread_ts": "1.0"})
    s._post_with_id(job, "hi")
    assert c.post_calls[0][2] == "1.0"
    assert "thread_ts" not in c.post_calls[0][3]
    s._post_with_id(job, "hi", thread="2.0")
    assert c.post_calls[1][2] == "2.0"


def test_notify_silent_merges_with_display_options(tmp_path):
    c = _BothClient()
    job = _job(notify_silent=True)
    _sched(tmp_path, c, job)._post_with_id(job, "x")
    assert c.post_calls[0][3] == {**DISPLAY, "silent": True}
    c2 = _BothClient()
    _sched(tmp_path, c2, job, display=None)._post_with_id(job, "x")
    assert c2.post_calls[0][3] == {"silent": True}


def test_no_display_options_passes_no_extra(tmp_path):
    c = _BothClient()
    job = _job()
    _sched(tmp_path, c, job, display=None)._post_with_id(job, "x")
    assert c.post_calls[0][3] is None


def test_notify_silent_value_posts_nothing(tmp_path):
    c = _BothClient()
    job = _job(notify="silent", space=None)
    assert _sched(tmp_path, c, job)._post_with_id(job, "x") is None
    assert c.post_calls == []
    assert c.legacy_calls == []


def test_run_once_posts_via_media_post(tmp_path):
    c = _BothClient()
    job = _job()
    s = _sched(tmp_path, c, job, actions={"echo": lambda job: Outcome.ok("body")})
    s.run_once("j1", notify=True)
    assert len(c.post_calls) == 1
    assert "body" in c.post_calls[0][0]
    assert c.legacy_calls == []

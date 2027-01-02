"""PersonaScheduler posting, startup checks, background thread and chains."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from mltgnt.config import MemoryConfig, SkillConfig, get_skill_config, set_skill_config
from mltgnt.exceptions import ConfigError
from mltgnt.memory import memory_file_path, parse_jsonl
from mltgnt.scheduler import PersonaScheduler, ScheduleJob
from mltgnt.scheduler.state import SchedulePaths
from mltgnt.skill.declarations import DeclarationError
from mltgnt.skill.outcome import Outcome

DAY = date(2030, 1, 15)
NOW = datetime(2030, 1, 15, 9, 0, 0, tzinfo=UTC)
DEADLINE = 5.0


class FakeClient:
    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[tuple] = []
        self.fail_on = fail_on
        self.threads: list[str] = []
        self._lock = threading.Lock()

    def post(self, text, space, thread=None, *, extra=None):
        if self.fail_on is not None and self.fail_on in text:
            raise RuntimeError("post boom")
        with self._lock:
            self.calls.append((text, space, thread, extra))
            self.threads.append(threading.current_thread().name)
            return f"{space}:{len(self.calls)}"

    @property
    def texts(self) -> list[str]:
        return [c[0] for c in self.calls]


@pytest.fixture(autouse=True)
def skill_config():
    saved = get_skill_config()
    set_skill_config(SkillConfig())
    yield
    set_skill_config(saved)


def wait_for(cond, what="condition"):
    end = time.monotonic() + DEADLINE
    while time.monotonic() < end:
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


_PROBE_NAMES = ('act',)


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


def job(job_id="j1", **kw) -> ScheduleJob:
    d = {
        "id": job_id,
        "action": "act",
        "notify": "post",
        "mode": "interval",
        "interval_minutes": 60,
    }
    d.update(kw)
    _as_skill(d)
    if d["notify"] == "post" and "space" not in d:
        d["space"] = "C1"
    d = {k: v for k, v in d.items() if v is not None}
    return ScheduleJob.from_dict(d, default_timezone="UTC")


def make(tmp_path: Path, jobs, client=None, actions=None, **kw):
    client = client if client is not None else FakeClient()
    sched = PersonaScheduler(
        client,
        state_dir=tmp_path / "state",
        repo_root=tmp_path,
        timezone="UTC",
        jobs=jobs,
        **kw,
    )
    _plug(sched, actions)
    sched.reload_jobs()
    return sched, client


def paths(tmp_path: Path) -> SchedulePaths:
    return SchedulePaths(tmp_path / "state")


def idle(sched: PersonaScheduler) -> bool:
    with sched._run_lock:
        return not sched._running


def run_tick(sched, when=NOW):
    sched.tick(when)
    wait_for(lambda: idle(sched), "jobs to finish")


def write_skill(tmp_path: Path, name: str, front: str) -> None:
    d = tmp_path / "skills" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: test skill\n{front}---\nbody\n",
        encoding="utf-8",
    )


def skill_job(skill: str, **kw) -> ScheduleJob:
    return job("sk", action="skill", action_args={"skill": skill}, **kw)


# 1. Posting


def test_ok_body_is_posted_to_job_channel(tmp_path):
    sched, client = make(tmp_path, [job()], actions={"act": lambda j: Outcome.ok("hello")})
    run_tick(sched)
    assert [(c[0], c[1]) for c in client.calls] == [("hello", "C1")]


def test_default_thread_ts_goes_to_thread_argument(tmp_path):
    sched, client = make(
        tmp_path,
        [job()],
        actions={"act": lambda j: Outcome.ok("hello")},
        default_post_kwargs={"thread_ts": "1.5", "username": "bot"},
    )
    run_tick(sched)
    _text, _space, thread, extra = client.calls[0]
    assert thread == "1.5"
    assert extra == {"username": "bot"}


# 2. Post failure


def test_post_failure_marks_failed_and_scheduler_continues(tmp_path):
    jobs = [
        job("bad", mode="scheduled", every_day_at="09:00", interval_minutes=None),
        job("good", mode="scheduled", every_day_at="09:01", interval_minutes=None),
    ]
    client = FakeClient(fail_on="explode")
    sched, _ = make(
        tmp_path,
        jobs,
        client=client,
        actions={"act": lambda j: Outcome.ok("explode" if j.id == "bad" else "fine")},
    )
    run_tick(sched)
    p = paths(tmp_path)
    assert p.failed_path("bad", DAY).is_file()
    assert not p.done_path("bad", DAY).exists()
    assert not p.running_path("bad").exists()
    run_tick(sched, datetime(2030, 1, 15, 9, 1, tzinfo=UTC))
    assert "fine" in client.texts
    assert p.done_path("good", DAY).is_file()


# 3. Memory on failure


def test_failed_outcome_is_recorded_with_failed_prefix(tmp_path):
    cfg = MemoryConfig(chat_dir=tmp_path / "chat")
    sched, _ = make(
        tmp_path,
        [job(memory=True, persona="alice")],
        actions={"act": lambda j: Outcome.failed("BOOM", "bad thing")},
        record_memory=True,
        memory_config=cfg,
    )
    run_tick(sched)
    entries = parse_jsonl(memory_file_path(cfg, "alice"))
    assistant = [e for e in entries if e.role == "assistant"]
    assert len(assistant) == 1
    assert assistant[0].content.startswith("[FAILED] ")
    assert "BOOM" in assistant[0].content


def test_success_is_recorded_without_failed_prefix(tmp_path):
    cfg = MemoryConfig(chat_dir=tmp_path / "chat")
    sched, _ = make(
        tmp_path,
        [job(memory=True, persona="alice")],
        actions={"act": lambda j: Outcome.ok("fine")},
        record_memory=True,
        memory_config=cfg,
    )
    run_tick(sched)
    entries = parse_jsonl(memory_file_path(cfg, "alice"))
    assert any(e.role == "assistant" and e.content == "fine" for e in entries)


# 4. Startup checks


def no_thread(sched: PersonaScheduler) -> None:
    assert sched._thread is None
    assert not [t for t in threading.enumerate() if t.name == "mltgnt-scheduler"]


def test_declaration_without_receiver_blocks_start(tmp_path):
    write_skill(tmp_path, "decl-skill", "declarations:\n  - name: SAVE_IT\n    payload: text\n")
    sched, _ = make(tmp_path, [skill_job("decl-skill")])
    with pytest.raises(DeclarationError) as ei:
        sched.start_background()
    msg = str(ei.value)
    assert "sk" in msg and "decl-skill" in msg
    no_thread(sched)


def test_memory_declaration_needs_no_receiver(tmp_path):
    write_skill(
        tmp_path,
        "mem-skill",
        "declarations:\n  - name: MEMORY_NOTE\n    payload: text\n    memory: true\n",
    )
    sched, _ = make(tmp_path, [skill_job("mem-skill")])
    assert sched._missing_declaration_receivers(
        sched._load_jobs(), sched._discover_skills()
    ) == []


def test_memory_declaration_skill_starts_and_run_once_is_ok(tmp_path, monkeypatch):
    write_skill(
        tmp_path,
        "mem-skill",
        'run: ["true"]\ndeclarations:\n  - name: MEMORY_NOTE\n    payload: text\n    memory: true\n',
    )
    monkeypatch.setattr(
        "mltgnt.bridges.ghdag_bridge.run_job_with_reply",
        lambda *a, **k: (Outcome.ok("report\nMEMORY_NOTE: note"), None),
    )
    sched, client = make(
        tmp_path,
        [
            job(
                "sk",
                action="skill",
                notify="silent",
                action_args={"skill": "mem-skill", "enforce_status_markers": False},
            )
        ],
    )
    sched.start_background()
    try:
        out = sched.run_once("sk")
    finally:
        sched.stop()
    assert out.outcome == "ok"


def test_requires_without_provided_capabilities_blocks_start(tmp_path):
    write_skill(tmp_path, "req-skill", "requires:\n  - gpu\n")
    assert get_skill_config().provided_capabilities is None
    sched, _ = make(tmp_path, [skill_job("req-skill")])
    with pytest.raises(ConfigError) as ei:
        sched.start_background()
    assert ei.value.code == "SKILL_REQUIRES_UNCHECKED"
    assert "sk" in str(ei.value) and "req-skill" in str(ei.value)
    no_thread(sched)


# 5. Channel order


def test_channel_order_space_then_persona_then_default(tmp_path):
    sched, client = make(
        tmp_path,
        [
            job("a", space="CS", persona="alice"),
            job("b", space=None, persona="alice"),
            job("c", space=None, persona="carol"),
        ],
        actions={"act": lambda j: Outcome.ok(f"from {j.id}")},
        persona_channels={"alice": "CA"},
        default_channel="CD",
    )
    run_tick(sched)
    by_text = {c[0]: c[1] for c in client.calls}
    assert by_text == {"from a": "CS", "from b": "CA", "from c": "CD"}


# 6. Background thread


def test_background_thread_ticks_and_stops(tmp_path):
    sched, client = make(tmp_path, [job()], actions={"act": lambda j: Outcome.ok("tick")})
    sched.start_background()
    try:
        wait_for(lambda: client.calls, "first tick post")
        threads = [t for t in threading.enumerate() if t.name == "mltgnt-scheduler"]
        assert len(threads) == 1
        before = threading.active_count()
        sched.start_background()
        assert threading.active_count() == before
        assert [t for t in threading.enumerate() if t.name == "mltgnt-scheduler"] == threads
        assert threading.current_thread() is not threads[0]
    finally:
        sched.stop()
    assert not threads[0].is_alive()
    assert sched._thread is None


# 7. Chains


def chain_sched(tmp_path, up_result, **down_kw):
    ran: list[str] = []
    seen: dict[str, str | None] = {}

    def act(j):
        ran.append(j.id)
        seen[j.id] = j.upstream_output
        return up_result if j.id == "up" else Outcome.ok("down-out")

    jobs = [
        job("up", mode="scheduled", every_day_at="09:00", interval_minutes=None, notify="silent"),
        job("down", mode="chained", depends_on=["up"], interval_minutes=None, **down_kw),
    ]
    sched, client = make(tmp_path, jobs, actions={"act": act})
    return sched, client, ran, seen


def test_chained_job_waits_then_runs_after_dependency_done(tmp_path):
    sched, _client, ran, _seen = chain_sched(tmp_path, Outcome.ok("up-out"))
    run_tick(sched, datetime(2030, 1, 15, 8, 59, tzinfo=UTC))
    assert ran == []
    assert not paths(tmp_path).failed_path("down", DAY).exists()
    run_tick(sched, NOW)
    assert ran == ["up"]
    assert paths(tmp_path).done_path("up", DAY).is_file()
    run_tick(sched, datetime(2030, 1, 15, 9, 1, tzinfo=UTC))
    assert ran == ["up", "down"]
    assert paths(tmp_path).done_path("down", DAY).is_file()


def test_chained_job_pending_dependency_does_not_run(tmp_path):
    sched, _client, ran, _seen = chain_sched(tmp_path, Outcome.ok("x"))
    due = datetime(2030, 1, 15, 9, 1, tzinfo=UTC)
    assert sched._resolve_depends(sched._jobs[1], DAY, due).status == "pending"
    run_tick(sched, datetime(2030, 1, 15, 9, 1, tzinfo=UTC))
    assert ran == []


def test_chained_job_failed_when_dependency_failed(tmp_path):
    sched, client, ran, _seen = chain_sched(tmp_path, Outcome.failed("BOOM", "kaput"))
    run_tick(sched, NOW)
    assert paths(tmp_path).failed_path("up", DAY).is_file()
    run_tick(sched, datetime(2030, 1, 15, 9, 1, tzinfo=UTC))
    assert ran == ["up"]
    assert paths(tmp_path).failed_path("down", DAY).is_file()
    assert any("kaput" in t for t in client.texts)


def test_chain_every_run_gets_upstream_output_each_run(tmp_path):
    outputs = iter(["first", "second"])
    seen: list[str | None] = []

    def act(j):
        if j.id == "up":
            return Outcome.ok(next(outputs))
        seen.append(j.upstream_output)
        return Outcome.ok("done")

    jobs = [
        job("up", notify="silent", interval_minutes=1),
        job(
            "down",
            mode="chained",
            depends_on=["up"],
            chain_every_run=True,
            interval_minutes=None,
            notify="silent",
        ),
    ]
    sched, _ = make(tmp_path, jobs, actions={"act": act})
    run_tick(sched, NOW)
    wait_for(lambda: len(seen) == 1 and idle(sched), "first chain run")
    run_tick(sched, datetime(2030, 1, 15, 9, 2, tzinfo=UTC))
    wait_for(lambda: len(seen) == 2 and idle(sched), "second chain run")
    assert seen == ["first", "second"]
    assert not paths(tmp_path).done_path("down", DAY).exists()


def test_chain_every_run_not_started_by_failed_upstream(tmp_path):
    ran: list[str] = []

    def act(j):
        ran.append(j.id)
        return Outcome.failed("BOOM", "no")

    jobs = [
        job("up", notify="silent", interval_minutes=1),
        job("down", mode="chained", depends_on=["up"], chain_every_run=True,
            interval_minutes=None, notify="silent"),
    ]
    sched, _ = make(tmp_path, jobs, actions={"act": act})
    run_tick(sched, NOW)
    assert ran == ["up"]


# Posting details, resolvers and startup edge cases


def test_persona_post_display_failure_falls_back(tmp_path):
    sched, client = make(
        tmp_path,
        [job(persona="ghost")],
        actions={"act": lambda j: Outcome.ok("body")},
        persona_post_display=True,
        persona_dir=tmp_path / "personas",
        default_post_kwargs={"username": "dflt"},
    )
    run_tick(sched)
    assert client.calls[0][3] == {"username": "dflt"}


def test_job_without_space_posts_to_persona_channel_or_default(tmp_path):
    kw = dict(
        actions={"act": lambda j: Outcome.ok("body")},
        persona_channels={"known": "PC"},
        default_channel="DC",
    )
    sched, client = make(
        tmp_path, [job(space=None, notify="post", persona="known")], **kw
    )
    run_tick(sched)
    assert client.calls[0][1] == "PC"
    sched, client = make(
        tmp_path / "b", [job(space=None, notify="post", persona="other")], **kw
    )
    run_tick(sched)
    assert client.calls[0][1] == "DC"


def test_silent_job_posts_nothing_but_runs(tmp_path):
    ran: list[str] = []
    sched, client = make(
        tmp_path,
        [job(notify="silent")],
        actions={"act": lambda j: ran.append(j.id) or Outcome.ok("body")},
    )
    run_tick(sched)
    assert ran == ["j1"] and client.calls == []


def test_missing_client_skips_post(tmp_path):
    sched = PersonaScheduler(
        None, state_dir=tmp_path / "state", repo_root=tmp_path, timezone="UTC",
        jobs=[job()],
    )
    _plug(sched, {"act": lambda j: Outcome.ok("body")})
    assert sched._post_with_id(job(), "x") is None


def test_unexpected_action_result_is_contract_violation(tmp_path):
    sched, client = make(
        tmp_path,
        [job(mode="scheduled", every_day_at="09:00", interval_minutes=None)],
        actions={"act": lambda j: "not an outcome"},
    )
    run_tick(sched)
    assert paths(tmp_path).failed_path("j1", DAY).is_file()
    assert "CONTRACT_VIOLATION" in client.texts[0]


def test_never_firing_chain_blocks_start(tmp_path):
    jobs = [job("up"), job("down", mode="chained", depends_on=["up"], interval_minutes=None)]
    sched, _ = make(tmp_path, jobs)
    with pytest.raises(ConfigError, match="never fires"):
        sched.start_background()
    no_thread(sched)


def test_unmet_requires_skips_job_when_capability_missing(tmp_path):
    write_skill(tmp_path, "req-skill", "requires:\n  - gpu\n")
    set_skill_config(SkillConfig(provided_capabilities=lambda: []))
    sched, client = make(
        tmp_path,
        [skill_job("req-skill", mode="scheduled", every_day_at="09:00", interval_minutes=None)],
    )
    run_tick(sched)
    assert paths(tmp_path).skipped_path("sk", DAY).is_file()


def test_run_once_returns_outcome_and_unknown_job_errors(tmp_path):
    from mltgnt.exceptions import MltgntError

    sched, client = make(tmp_path, [job()], actions={"act": lambda j: Outcome.ok("once")})
    assert sched.run_once("j1", notify=True).outcome == "ok"
    assert client.texts == ["once"]
    with pytest.raises(MltgntError):
        sched.run_once("nope")


def test_declaration_receiver_failure_marks_job_failed(tmp_path):
    from mltgnt.skill.declarations import Declaration, DeclaredLine

    decl = Declaration(name="SAVE_IT", run=(), payload="text", needs=(), approval=False)
    line = DeclaredLine(
        skill="decl-skill", skill_dir=tmp_path, declaration=decl, payload="x", raw="x"
    )
    write_skill(tmp_path, "decl-skill", "declarations:\n  - name: SAVE_IT\n    payload: text\n")

    def receiver(j, ln):
        raise RuntimeError("receiver down")

    sched, client = make(
        tmp_path,
        [skill_job("decl-skill", mode="scheduled", every_day_at="09:00", interval_minutes=None)],
        declaration_receivers={"SAVE_IT": receiver},
    )
    sched._actions["skill"] = lambda j: Outcome.ok("body", declarations=[line])
    run_tick(sched)
    assert paths(tmp_path).failed_path("sk", DAY).is_file()
    assert "DECLARATION_FAILED" in client.texts[0]


def test_start_clears_stale_running_files(tmp_path):
    stale = paths(tmp_path).running_path("old")
    stale.parent.mkdir(parents=True)
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    stale.write_text(
        json.dumps(
            {"job_id": "old", "pid": child.pid, "started_at": "2030-01-15T12:00:00+00:00"}
        ),
        encoding="utf-8",
    )
    sched, client = make(tmp_path, [job()], actions={"act": lambda j: Outcome.ok("t")})
    sched.start_background()
    try:
        wait_for(lambda: client.calls, "first tick post")
        assert not stale.exists()
    finally:
        sched.stop()


def test_dependency_cycle_disables_jobs_on_reload(tmp_path):
    jobs = [
        job("a", mode="chained", depends_on=["b"], interval_minutes=None, every_day_at="09:00"),
        job("b", mode="chained", depends_on=["a"], interval_minutes=None, every_day_at="09:00"),
        job("ok"),
    ]
    sched, _ = make(tmp_path, jobs)
    assert [j.id for j in sched._jobs] == ["ok"]

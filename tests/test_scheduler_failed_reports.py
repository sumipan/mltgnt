"""Failed turns and failed report posts are not settled as successful jobs."""

from __future__ import annotations

import logging
import threading
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

import mltgnt.config
import mltgnt.conversation
from mltgnt.agent.persona_turn import PersonaTurnConfig, PersonaTurnHandler
from mltgnt.config import ConversationConfig
from mltgnt.conversation import (
    session_compact,
    session_store,
    thread_index,
    thread_persona_store,
    thread_queue,
)
from mltgnt.exceptions import MltgntError
from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.scheduler import PersonaScheduler, ScheduleJob
from mltgnt.scheduler.state import SchedulePaths
from mltgnt.skill.outcome import Outcome

DAY = date(2030, 1, 15)
NOW = datetime(2030, 1, 15, 9, 0, 0, tzinfo=UTC)
LATER = datetime(2030, 1, 15, 9, 1, 0, tzinfo=UTC)


class Client:
    """Returns ``None`` (failed post) for texts matching ``fail_if``."""

    def __init__(self, fail_if=lambda text: False) -> None:
        self.calls: list[str] = []
        self.fail_if = fail_if
        self._lock = threading.Lock()

    def post(self, text, space, thread=None, *, extra=None):
        with self._lock:
            self.calls.append(text)
            if self.fail_if(text):
                return None
            return f"{space}:{len(self.calls)}"


class Handler:
    def __init__(self, result: TurnResult) -> None:
        self.result = result

    def handle(self, turn: TurnInput) -> TurnResult:
        return self.result


def job(job_id="j", **kw) -> ScheduleJob:
    d = {
        "id": job_id,
        "action": "act",
        "notify": "post",
        "mode": "scheduled",
        "every_day_at": "09:00",
    }
    d.update(kw)
    d = {k: v for k, v in d.items() if v is not None}
    if d["notify"] == "post":
        d["space"] = "C1"
    if d["action"] == "act":
        d["action"] = "skill"
        d["action_args"] = {"probe": "act"}
    return ScheduleJob.from_dict(d, default_timezone="UTC")


def build(tmp_path: Path, jobs, client, act=None, **kw) -> PersonaScheduler:
    sched = PersonaScheduler(
        client,
        state_dir=tmp_path / "state",
        repo_root=tmp_path,
        timezone="UTC",
        jobs=jobs,
        **kw,
    ) if client is not None else PersonaScheduler(
        None,
        state_dir=tmp_path / "state",
        repo_root=tmp_path,
        timezone="UTC",
        jobs=jobs,
        **kw,
    )
    if act is not None:
        original = sched._actions["skill"]
        sched._actions["skill"] = lambda j: (
            act(j) if "probe" in j.action_args else original(j)
        )
    sched.reload_jobs()
    return sched


def paths(tmp_path: Path) -> SchedulePaths:
    return SchedulePaths(tmp_path / "state")


def run_tick(sched: PersonaScheduler, when=NOW) -> None:
    sched.tick(when)
    end = time.monotonic() + 5
    while time.monotonic() < end:
        with sched._run_lock:
            if not sched._running:
                return
        time.sleep(0.02)
    raise AssertionError("jobs did not finish")


def turn_job(job_id="t", **kw) -> ScheduleJob:
    return job(
        job_id,
        action="turn",
        persona="alpha",
        action_args={"instruction": "say hi"},
        **kw,
    )


# --- 1. failed turns -------------------------------------------------------------


def test_failed_turn_is_a_failed_job(tmp_path):
    client = Client()
    handler = Handler(TurnResult(kind="reply", text="(error: TIMEOUT)", error="TIMEOUT"))
    sched = build(tmp_path, [turn_job()], client, turn_handler=handler)
    run_tick(sched)
    p = paths(tmp_path)
    assert p.failed_path("t", DAY).is_file()
    assert "TIMEOUT" in p.failed_path("t", DAY).read_text(encoding="utf-8")
    assert not p.done_path("t", DAY).exists()
    assert "(error: TIMEOUT)" not in client.calls
    assert len(client.calls) == 1
    assert "Job failed `t`" in client.calls[0]
    assert "TIMEOUT" in client.calls[0]


def test_failed_turn_with_odd_code_becomes_failed_code(tmp_path):
    handler = Handler(TurnResult(kind="reply", text="x", error="bad code!"))
    sched = build(tmp_path, [turn_job()], Client(), turn_handler=handler)
    outcome = sched.run_once("t")
    assert outcome.outcome == "failed"
    assert outcome.code == "FAILED"
    assert "bad code!" in (outcome.detail or "")


def test_failed_turn_stops_depends_on_job(tmp_path):
    ran: list[str] = []
    handler = Handler(TurnResult(kind="reply", text="(error: TIMEOUT)", error="TIMEOUT"))
    jobs = [
        turn_job("up", notify="silent"),
        job("down", mode="chained", depends_on=["up"], every_day_at=None, notify="silent"),
    ]
    sched = build(tmp_path, jobs, Client(), act=lambda j: ran.append(j.id) or Outcome.ok("x"),
                  turn_handler=handler)
    run_tick(sched)
    run_tick(sched, LATER)
    assert ran == []
    assert paths(tmp_path).failed_path("down", DAY).is_file()


def test_failed_turn_does_not_fire_chain_every_run(tmp_path):
    ran: list[str] = []
    handler = Handler(TurnResult(kind="reply", text="(error: TIMEOUT)", error="TIMEOUT"))
    jobs = [
        turn_job("up", notify="silent"),
        job("down", mode="chained", depends_on=["up"], chain_every_run=True,
            every_day_at=None, notify="silent"),
    ]
    sched = build(tmp_path, jobs, Client(), act=lambda j: ran.append(j.id) or Outcome.ok("x"),
                  turn_handler=handler)
    run_tick(sched)
    run_tick(sched, LATER)
    assert ran == []


def test_successful_turn_with_error_looking_text_is_done(tmp_path):
    client = Client()
    handler = Handler(TurnResult(kind="reply", text="(error: TIMEOUT)"))
    sched = build(tmp_path, [turn_job()], client, turn_handler=handler)
    run_tick(sched)
    assert paths(tmp_path).done_path("t", DAY).is_file()
    assert not paths(tmp_path).failed_path("t", DAY).exists()
    assert client.calls == ["(error: TIMEOUT)"]


@pytest.fixture
def conv_env(monkeypatch, tmp_path):
    monkeypatch.setattr(mltgnt.config, "_host_roots", None)
    monkeypatch.setattr(mltgnt.config, "_notes_commit_config", None)
    for module in (
        mltgnt.conversation,
        session_store,
        session_compact,
        thread_index,
        thread_persona_store,
        thread_queue,
    ):
        monkeypatch.setattr(module, "_active_config", None)
    base = tmp_path / "conv"
    mltgnt.conversation.configure(
        ConversationConfig(
            queue_dir=base / "queue",
            sessions_dir=base / "sessions",
            ledger_dir=base / "ledger",
            thread_index_dir=base / "index",
            thread_persona_path=base / "persona.jsonl",
        )
    )
    personas = tmp_path / "personas"
    personas.mkdir()
    (personas / "alpha.md").write_text(
        "---\npersona:\n  name: alpha\nops:\n  engine: claude\n  model: m\n---\n"
        "## Background\nBody.\n\n## Tone\nPlain.\n",
        encoding="utf-8",
    )
    return personas


@pytest.mark.parametrize("mode", ["fresh", "resume"])
@pytest.mark.parametrize("with_hook", [False, True])
def test_real_handler_failure_is_a_failed_job(
    tmp_path, monkeypatch, conv_env, mode, with_hook
):
    def enqueue(*args, **kwargs):
        raise MltgntError("job failed", code="TIMEOUT")

    monkeypatch.setattr("mltgnt.agent.persona_turn._run_turn_job", enqueue)
    hooks = (
        {"on_error": lambda turn, code: TurnResult(kind="reply", text="sorry")}
        if with_hook
        else {}
    )
    handler = PersonaTurnHandler(
        PersonaTurnConfig(
            persona="alpha",
            persona_dir=conv_env,
            jobs_dir=tmp_path / "jobs",
            exec_done_dir=tmp_path / "done",
            session_mode=mode,
        ),
        **hooks,
    )
    client = Client()
    sched = build(tmp_path, [turn_job()], client, turn_handler=handler)
    run_tick(sched)
    p = paths(tmp_path)
    assert p.failed_path("t", DAY).is_file()
    assert not p.done_path("t", DAY).exists()
    assert "sorry" not in client.calls and "(error: TIMEOUT)" not in client.calls
    assert any("TIMEOUT" in c for c in client.calls)


# --- 2. failed posts -------------------------------------------------------------

REPORT = "the full report\nsecond line"


def is_report(text: str) -> bool:
    return text == REPORT


def kept_files(tmp_path: Path) -> list[Path]:
    d = paths(tmp_path).unsent_dir
    return sorted(d.glob("*.txt")) if d.is_dir() else []


def test_failed_report_post_is_a_failed_job(tmp_path, caplog):
    client = Client(fail_if=is_report)
    sched = build(tmp_path, [job("r")], client, act=lambda j: Outcome.ok(REPORT))
    with caplog.at_level(logging.ERROR):
        run_tick(sched)
    p = paths(tmp_path)
    assert p.failed_path("r", DAY).is_file()
    assert "POST_FAILED" in p.failed_path("r", DAY).read_text(encoding="utf-8") or "not posted" in p.failed_path("r", DAY).read_text(encoding="utf-8")
    assert not p.done_path("r", DAY).exists()
    files = kept_files(tmp_path)
    assert len(files) == 1
    assert files[0].read_text(encoding="utf-8") == REPORT
    assert files[0].stem.endswith("_" + DAY.isoformat())
    assert any("r" in rec.getMessage() and rec.levelno == logging.ERROR for rec in caplog.records)
    # one report post + exactly one failure notice
    assert len(client.calls) == 2
    assert "POST_FAILED" in client.calls[1]


def test_failed_notice_after_failed_post_does_not_loop(tmp_path, caplog):
    client = Client(fail_if=lambda t: True)
    sched = build(tmp_path, [job("r")], client, act=lambda j: Outcome.ok(REPORT))
    with caplog.at_level(logging.ERROR):
        run_tick(sched)
    assert len(client.calls) == 2
    assert any("notice" in rec.getMessage() for rec in caplog.records)
    assert len(kept_files(tmp_path)) == 1


def test_failed_post_stops_dependents(tmp_path):
    ran: list[str] = []

    def act(j):
        ran.append(j.id)
        return Outcome.ok(REPORT)

    jobs = [job("up"), job("down", mode="chained", depends_on=["up"], every_day_at=None, notify="silent")]
    sched = build(tmp_path, jobs, Client(fail_if=is_report), act=act)
    run_tick(sched)
    run_tick(sched, LATER)
    assert ran == ["up"]
    assert paths(tmp_path).failed_path("down", DAY).is_file()


def test_failed_post_of_interval_job_keeps_text(tmp_path):
    client = Client(fail_if=is_report)
    sched = build(
        tmp_path,
        [job("iv", mode="interval", interval_minutes=60, every_day_at=None)],
        client,
        act=lambda j: Outcome.ok(REPORT),
    )
    run_tick(sched)
    files = kept_files(tmp_path)
    assert len(files) == 1 and files[0].read_text(encoding="utf-8") == REPORT
    assert not list(paths(tmp_path).done_dir.glob("*")) if paths(tmp_path).done_dir.is_dir() else True


def test_failed_post_does_not_fire_chain_every_run(tmp_path):
    ran: list[str] = []

    def act(j):
        ran.append(j.id)
        return Outcome.ok(REPORT)

    jobs = [
        job("up", mode="interval", interval_minutes=60, every_day_at=None),
        job("down", mode="chained", depends_on=["up"], chain_every_run=True,
            every_day_at=None, notify="silent"),
    ]
    sched = build(tmp_path, jobs, Client(fail_if=is_report), act=act)
    run_tick(sched)
    run_tick(sched, LATER)
    assert ran == ["up"]
    assert len(kept_files(tmp_path)) == 1


def test_run_once_returns_post_failed(tmp_path):
    sched = build(tmp_path, [job("r")], Client(fail_if=is_report), act=lambda j: Outcome.ok(REPORT))
    outcome = sched.run_once("r", notify=True)
    assert outcome.outcome == "failed"
    assert outcome.code == "POST_FAILED"


def test_empty_report_is_done(tmp_path):
    client = Client(fail_if=lambda t: True)
    sched = build(tmp_path, [job("r")], client, act=lambda j: Outcome.ok(""))
    run_tick(sched)
    assert paths(tmp_path).done_path("r", DAY).is_file()
    assert kept_files(tmp_path) == []


def test_silent_job_is_done(tmp_path):
    client = Client(fail_if=lambda t: True)
    sched = build(tmp_path, [job("r", notify="silent")], client, act=lambda j: Outcome.ok(REPORT))
    run_tick(sched)
    assert paths(tmp_path).done_path("r", DAY).is_file()
    assert client.calls == []


def test_scheduler_without_client_is_done(tmp_path):
    sched = build(tmp_path, [job("r")], None, act=lambda j: Outcome.ok(REPORT))
    run_tick(sched)
    assert paths(tmp_path).done_path("r", DAY).is_file()
    assert kept_files(tmp_path) == []


def test_prune_removes_old_unsent_files(tmp_path):
    p = paths(tmp_path)
    old = p.save_unsent("j", DAY - timedelta(days=40), "old")
    new = p.save_unsent("j", DAY - timedelta(days=1), "new")
    assert old.read_text(encoding="utf-8") == "old"
    assert p.prune(DAY, keep_days=30) == 1
    assert not old.exists()
    assert new.read_text(encoding="utf-8") == "new"


def test_save_unsent_names_are_distinct(tmp_path):
    p = paths(tmp_path)
    assert p.save_unsent("j", DAY, "a") != p.save_unsent("j", DAY, "b")

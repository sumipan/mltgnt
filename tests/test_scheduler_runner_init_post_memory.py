"""PersonaScheduler: constructor conflicts, interval jobs, persona display,
thread continuation, record_memory and the turn action."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mltgnt.config import MemoryConfig, SchedulerConfig
from mltgnt.exceptions import ConfigError
from mltgnt.interfaces import id_map
from mltgnt.interfaces.id_map import to_conversation_id
from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.memory import memory_file_path, parse_jsonl
from mltgnt.scheduler import PersonaScheduler
from mltgnt.scheduler.state import SchedulePaths
from mltgnt.skill.outcome import Outcome


def at(hour: int, minute: int) -> datetime:
    return datetime(2030, 1, 15, hour, minute, 0, tzinfo=UTC)


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def post(self, text, space, thread=None, *, extra=None):
        self.calls.append((text, space, thread, extra))
        return f"{space}:{len(self.calls)}"


_PROBE_NAMES = ('probe', 'slow')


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


def job_yaml(job_id: str, **kw) -> str:
    fields = {"id": job_id, "action": "probe", "notify": "silent"}
    fields.update(kw)
    _as_skill(fields)
    if fields["notify"] == "post":
        fields.setdefault("space", "C1")
    lines = [
        f"  - {k}: {json.dumps(v)}" if i == 0 else f"    {k}: {json.dumps(v)}"
        for i, (k, v) in enumerate(fields.items())
    ]
    return "\n".join(lines) + "\n"


def build(tmp_path: Path, *jobs: str, client=None, actions=None, **kw):
    (tmp_path / "schedule.yaml").write_text("jobs:\n" + "".join(jobs), encoding="utf-8")
    client = client if client is not None else FakeClient()
    sched = PersonaScheduler(
        client,
        state_dir=tmp_path / "state",
        yaml_path=tmp_path / "schedule.yaml",
        timezone="UTC",
        repo_root=tmp_path,
        persona_dir=tmp_path / "personas",
        **kw,
    )
    _plug(sched, actions)
    sched.reload_jobs()
    return sched, client


def tick(sched: PersonaScheduler, when: datetime) -> None:
    sched.tick(when)
    for t in threading.enumerate():
        if t.name.startswith("sec-sched-"):
            t.join(timeout=10)


class Probe:
    def __init__(self, body: str = "") -> None:
        self.body = body
        self.ran = 0

    def __call__(self, job):
        self.ran += 1
        return Outcome.ok(self.body)


def write_persona(tmp_path: Path, name: str, slack: str = "") -> None:
    pdir = tmp_path / "personas"
    pdir.mkdir(exist_ok=True)
    ops = f"ops:\n  slack:\n{slack}" if slack else ""
    (pdir / f"{name}.md").write_text(
        f"---\npersona:\n  name: {name}\n{ops}---\nBody.\n", encoding="utf-8"
    )


# 2. Interval jobs

INTERVAL = dict(mode="interval", interval_minutes=10)


def test_interval_job_runs_again_only_after_its_interval(tmp_path):
    probe = Probe()
    sched, _ = build(tmp_path, job_yaml("a", **INTERVAL), actions={"probe": probe})
    tick(sched, at(12, 0))
    assert probe.ran == 1
    tick(sched, at(12, 9))
    assert probe.ran == 1
    tick(sched, at(12, 10))
    assert probe.ran == 2


def test_interval_last_run_survives_a_new_scheduler(tmp_path):
    first = Probe()
    sched, _ = build(tmp_path, job_yaml("a", **INTERVAL), actions={"probe": first})
    tick(sched, at(12, 0))
    second = Probe()
    again, _ = build(tmp_path, job_yaml("a", **INTERVAL), actions={"probe": second})
    tick(again, at(12, 5))
    assert second.ran == 0
    tick(again, at(12, 10))
    assert second.ran == 1


# 3. Persona display


def test_persona_display_posts_with_persona_username_and_icon(tmp_path):
    write_persona(
        tmp_path, "alice", '    username: Alice\n    icon_emoji: ":star:"\n'
    )
    sched, client = build(
        tmp_path,
        job_yaml("a", mode="scheduled", every_day_at="09:00", notify="post", persona="alice"),
        actions={"probe": Probe("hello")},
        persona_post_display=True,
    )
    tick(sched, at(9, 0))
    assert client.calls[0][3] == {"username": "Alice", "icon_emoji": ":star:"}


# 4. Thread continuation (patrol)


def _patrol_setup(tmp_path, monkeypatch):
    """Fake patrol skills; return the list of kwargs each fake run_skill received."""
    import mltgnt.scheduler.actions.patrol as patrol_mod

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2030, 1, 15, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(patrol_mod, "datetime", FixedDatetime)
    for name, extra in (("observe", "run: [\"true\"]\n"), ("speak", "")):
        d = tmp_path / "skills" / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name}\n{extra}---\nBody.\n",
            encoding="utf-8",
        )
    observation = json.dumps({
        "busy": False,
        "last_user_at": None,
        "candidates": [{"id": "t1", "signature": "s", "urgent": True, "title": "T"}],
        "context": {},
    })
    received: list[dict] = []

    def fake_run_skill(job, **kw):
        received.append(kw)
        if job.action_args["skill"] == "observe":
            return Outcome.ok(observation)
        return Outcome.ok('PATROL_TARGETS: ["t1"]\n\nlook here')

    monkeypatch.setattr("mltgnt.scheduler.runner.run_skill", fake_run_skill)
    return received


def _patrol_job() -> str:
    return job_yaml(
        "p", mode="interval", interval_minutes=5, action="patrol",
        notify="post", action_args={
            "observe_skill": "observe",
            "speak_skill": "speak",
            "quiet": {"active_hours": [0, 24]},
        },
    )


def _decisions(path: Path) -> list[dict]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    return [r for r in rows if r.get("event_type") == "patrol_decision"]


def test_patrol_continues_earlier_post_as_thread(tmp_path, monkeypatch):
    received = _patrol_setup(tmp_path, monkeypatch)
    sched, client = build(tmp_path, _patrol_job())
    sched.run_once("p")
    sched.run_once("p")
    assert len(client.calls) == 2
    first_id = "C1:1"
    assert client.calls[0][2] is None
    assert client.calls[1][2] == id_map.resolve_message_id(first_id)[1]
    default_file = tmp_path / "jobs" / "mltgnt-records.jsonl"
    assert _decisions(default_file)
    assert not (tmp_path / "jobs" / "audit.jsonl").exists()
    assert received
    assert all(kw["records_path"] == default_file for kw in received)


def test_scheduler_config_records_path_receives_patrol_lines(tmp_path, monkeypatch):
    received = _patrol_setup(tmp_path, monkeypatch)
    (tmp_path / "schedule.yaml").write_text(
        "jobs:\n" + _patrol_job(), encoding="utf-8"
    )
    target = tmp_path / "elsewhere" / "records.jsonl"
    sched = PersonaScheduler(
        FakeClient(),
        config=SchedulerConfig(
            schedule_yaml=tmp_path / "schedule.yaml",
            state_dir=tmp_path / "state",
            timezone="UTC",
            records_path=target,
        ),
        repo_root=tmp_path,
        persona_dir=tmp_path / "personas",
    )
    sched.reload_jobs()
    sched.run_once("p")
    assert _decisions(target)
    assert not (tmp_path / "jobs" / "mltgnt-records.jsonl").exists()
    assert not (tmp_path / "jobs" / "audit.jsonl").exists()
    assert received
    assert all(kw["records_path"] == target for kw in received)


# 5. record_memory


def memory_job(job_id: str, minute: int) -> str:
    return job_yaml(
        job_id, mode="scheduled", every_day_at=f"09:{minute:02d}",
        notify="post", persona="alice", memory=True,
    )


def test_record_memory_stores_user_and_assistant_entries(tmp_path):
    cfg = MemoryConfig(chat_dir=tmp_path / "chat")
    sched, _ = build(
        tmp_path, memory_job("a", 0), actions={"probe": Probe("result text")},
        record_memory=True, memory_config=cfg,
    )
    tick(sched, at(9, 0))
    entries = parse_jsonl(memory_file_path(cfg, "alice"))
    assert sorted(e.role for e in entries) == ["assistant", "user"]
    assistant = next(e for e in entries if e.role == "assistant")
    assert "result text" in assistant.content


def test_record_memory_write_failure_does_not_stop_scheduling(tmp_path):
    (tmp_path / "chat").write_text("not a directory", encoding="utf-8")
    cfg = MemoryConfig(chat_dir=tmp_path / "chat")
    sched, client = build(
        tmp_path, memory_job("a", 0), memory_job("b", 1),
        actions={"probe": Probe("result text")},
        record_memory=True, memory_config=cfg,
    )
    tick(sched, at(9, 0))
    tick(sched, at(9, 1))
    paths = SchedulePaths(tmp_path / "state")
    assert paths.done_path("a", at(9, 0).date()).is_file()
    assert paths.done_path("b", at(9, 0).date()).is_file()
    assert [c[0] for c in client.calls] == ["result text", "result text"]


def test_record_memory_marks_failed_jobs(tmp_path):
    cfg = MemoryConfig(chat_dir=tmp_path / "chat")
    sched, _ = build(
        tmp_path, memory_job("a", 0),
        actions={"probe": lambda j: Outcome.failed("BOOM", "it broke")},
        record_memory=True, memory_config=cfg,
    )
    tick(sched, at(9, 0))
    entries = parse_jsonl(memory_file_path(cfg, "alice"))
    assistant = next(e for e in entries if e.role == "assistant")
    assert assistant.content.startswith("[FAILED]")


@pytest.mark.parametrize(
    "fields",
    [
        dict(notify="silent"),
        dict(persona=None),
        dict(memory=False),
    ],
    ids=["silent", "no-persona", "memory-off"],
)
def test_record_memory_skips_jobs_that_opt_out(tmp_path, fields):
    cfg = MemoryConfig(chat_dir=tmp_path / "chat")
    job = dict(
        mode="scheduled", every_day_at="09:00", notify="post",
        persona="alice", memory=True,
    )
    job.update(fields)
    job = {k: v for k, v in job.items() if v is not None}
    sched, _ = build(
        tmp_path, job_yaml("a", **job), actions={"probe": Probe("text")},
        record_memory=True, memory_config=cfg,
    )
    tick(sched, at(9, 0))
    assert not (tmp_path / "chat").exists()


def test_record_memory_skips_job_that_posted_nothing(tmp_path):
    cfg = MemoryConfig(chat_dir=tmp_path / "chat")
    sched, client = build(
        tmp_path, memory_job("a", 0), actions={"probe": Probe("")},
        record_memory=True, memory_config=cfg,
    )
    tick(sched, at(9, 0))
    assert client.calls == []
    assert not (tmp_path / "chat").exists()


# 6. Turn action


class FakeTurnHandler:
    def __init__(self) -> None:
        self.turns: list[TurnInput] = []

    def handle(self, turn: TurnInput) -> TurnResult:
        self.turns.append(turn)
        return TurnResult(kind="reply", text="turn reply")


def test_turn_action_calls_handler_and_posts_reply(tmp_path):
    handler = FakeTurnHandler()
    sched, client = build(
        tmp_path,
        job_yaml(
            "t", mode="scheduled", every_day_at="09:00", action="turn",
            notify="post", space="C9", persona="alice",
            action_args={"instruction": "say hi"},
        ),
        turn_handler=handler,
    )
    tick(sched, at(9, 0))
    assert [t.conversation_id for t in handler.turns] == [to_conversation_id("C9", "t")]
    assert handler.turns[0].persona_id == "alice"
    assert [(c[0], c[1]) for c in client.calls] == [("turn reply", "C9")]


# 7. Declaration values and memory actions

DECL = "declarations:\n  - name: SAVE_IT\n    payload: text\n    needs: [day]\n    run: [echo]\n"


def declaration_detail(tmp_path, **kw):
    (tmp_path / "skills" / "decl-skill").mkdir(parents=True)
    skill = f"---\nname: decl-skill\ndescription: t\n{DECL}---\nbody\n"
    (tmp_path / "skills" / "decl-skill" / "SKILL.md").write_text(skill, encoding="utf-8")
    args = {"skill": "decl-skill"}
    job = job_yaml("d", mode="scheduled", every_day_at="09:00", action="skill", action_args=args)
    sched, _ = build(tmp_path, job, declaration_receivers={"SAVE_IT": lambda j, ln: None}, **kw)
    return sched.run_once("d").detail or ""


def test_declaration_values_supply_context_keys(tmp_path):
    assert "unknown context key 'day'" in declaration_detail(tmp_path / "w")
    detail = declaration_detail(tmp_path / "v", declaration_values={"day": "%Y"})
    assert "unknown context key" not in detail


def memory_outcome(tmp_path, action, **fields):
    chat = tmp_path / "chat"
    cfg = MemoryConfig(chat_dir=chat, chat_memory_dir=chat, use_dream_summary=True)
    job = job_yaml("m", mode="scheduled", every_day_at="09:00", action=action, **fields)
    sched, _ = build(tmp_path, job, memory_config=cfg)
    return sched.run_once("m")


def test_memory_dream_requires_persona(tmp_path):
    out = memory_outcome(tmp_path, "memory_dream")
    assert (out.code, "persona is not set" in (out.detail or "")) == ("USAGE_ERROR", True)


def test_memory_dream_runs_for_persona_without_entries(tmp_path):
    (tmp_path / "personas" / "alice").mkdir(parents=True)
    out = memory_outcome(tmp_path, "memory_dream", persona="alice")
    assert (out.outcome, "excluded from synthesis" in out.body) == ("ok", True)


def test_memory_reflect_rejects_bad_args(tmp_path):
    out = memory_outcome(tmp_path, "memory_reflect", action_args={"max_chars": -1})
    assert out.code == "USAGE_ERROR"


def join(prefix: str) -> None:
    for t in threading.enumerate():
        if t.name.startswith(prefix):
            t.join(timeout=10)


def test_chain_run_is_dropped_while_downstream_is_running(tmp_path):
    up, down = Probe("x"), []
    gate, started = threading.Event(), threading.Event()

    def slow_down(job):
        started.set()
        gate.wait(10)
        down.append(job.id)
        return Outcome.ok("")

    chained = dict(mode="chained", depends_on=["up"], chain_every_run=True, action="slow")
    jobs = (job_yaml("up", **INTERVAL), job_yaml("down", **chained))
    sched, _ = build(tmp_path, *jobs, actions={"probe": up, "slow": slow_down})
    sched.tick(at(12, 0))
    assert started.wait(10)
    join("sec-sched-up")
    sched.tick(at(12, 10))
    join("sec-sched-up")
    gate.set()
    join("sec-sched-")
    assert (up.ran, down) == (2, ["down"])


def scheduler_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "mltgnt-scheduler"]


def test_background_loop_survives_tick_exception_and_stops_once(tmp_path, monkeypatch):
    sched, _ = build(tmp_path, job_yaml("a", mode="scheduled", every_day_at="09:00"))
    calls, twice = [], threading.Event()

    def boom(*a, **k):
        calls.append(1)
        twice.set() if len(calls) >= 2 else None
        raise RuntimeError("boom")

    monkeypatch.setattr(sched, "tick", boom)
    sched.start_background()
    sched.start_background()
    assert twice.wait(10) and len(scheduler_threads()) == 1
    sched.stop()
    assert not scheduler_threads()


def test_day_rollover_prunes_old_state_and_tolerates_failure(tmp_path, monkeypatch):
    probe = Probe()
    job = job_yaml("a", mode="scheduled", every_day_at="09:00")
    sched, _ = build(tmp_path, job, actions={"probe": probe})
    sched.paths.done_dir.mkdir(parents=True, exist_ok=True)
    old, recent = (sched.paths.done_dir / f"a_{d}.done" for d in ("2029-01-01", "2030-01-10"))
    old.touch()
    recent.touch()
    tick(sched, at(9, 0))
    assert (old.exists(), recent.exists(), probe.ran) == (False, True, 1)

    monkeypatch.setattr(sched.paths, "prune", lambda *a, **k: 1 / 0)
    tick(sched, datetime(2030, 1, 16, 9, 0, tzinfo=UTC))
    assert probe.ran == 2


# 6. Skill declaration with memory: true replaces the recorded text


def _note_line(payload, mark="ok"):
    from mltgnt.skill.declarations import DeclaredLine
    from mltgnt.skill.models import Declaration

    return DeclaredLine(
        skill="s",
        skill_dir=Path("."),
        declaration=Declaration(name="MEMORY_NOTE", run=(), payload="text", memory=True),
        payload=payload,
        raw=f"MEMORY_NOTE: {payload}",
        mark=mark,
    )


def _run_note_job(tmp_path, body, lines, fail=False):
    cfg = MemoryConfig(chat_dir=tmp_path / "chat")
    write_persona(tmp_path, "alice")

    def action(job):
        if fail:
            return Outcome.failed("BOOM", "it broke")
        return Outcome.ok(body, declarations=tuple(lines))

    sched, client = build(
        tmp_path,
        job_yaml(
            "a", mode="interval", interval_minutes=10, notify="post",
            persona="alice", memory=True,
        ),
        actions={"probe": action},
        record_memory=True,
        memory_config=cfg,
    )
    tick(sched, at(9, 0))
    entries = parse_jsonl(memory_file_path(cfg, "alice"))
    return client, [e.content for e in entries if e.role == "assistant"]


def test_memory_declaration_replaces_recorded_text(tmp_path):
    client, stored = _run_note_job(tmp_path, "long report", [_note_line("short note")])
    assert stored == ["short note"]
    assert client.calls[0][0].strip() == "long report"
    assert "MEMORY_NOTE" not in client.calls[0][0]


def test_memory_declarations_are_joined_in_order(tmp_path):
    _, stored = _run_note_job(
        tmp_path, "report", [_note_line("one"), _note_line("  "), _note_line("two")]
    )
    assert stored == ["one\ntwo"]


@pytest.mark.parametrize("lines", [[], [_note_line("   ")], [_note_line("x", mark="unreadable")]])
def test_memory_declaration_absent_or_blank_stores_posted_text(tmp_path, lines):
    _, stored = _run_note_job(tmp_path, "posted", lines)
    assert stored == ["posted"]


def test_memory_declaration_with_empty_body_stores_note(tmp_path):
    client, stored = _run_note_job(tmp_path, "", [_note_line("only note")])
    assert stored == ["only note"]
    assert client.calls == []


def test_memory_declaration_failed_run_stores_failure(tmp_path):
    _, stored = _run_note_job(tmp_path, "x", [_note_line("note")], fail=True)
    assert len(stored) == 1 and stored[0].startswith("[FAILED] ")


def test_skill_job_memory_declaration_stores_payload_and_strips_line(tmp_path, monkeypatch):
    d = tmp_path / "skills" / "mem-skill"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        "---\nname: mem-skill\ndescription: t\nrun: [\"true\"]\n"
        "declarations:\n  - name: MEMORY_NOTE\n    payload: text\n    memory: true\n"
        "---\nbody\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "mltgnt.bridges.ghdag_bridge.run_job_with_reply",
        lambda *a, **k: (Outcome.ok("long report\nMEMORY_NOTE: short note"), None),
    )
    cfg = MemoryConfig(chat_dir=tmp_path / "chat")
    write_persona(tmp_path, "alice")
    sched, client = build(
        tmp_path,
        job_yaml(
            "a", mode="interval", interval_minutes=10, action="skill",
            notify="post", persona="alice", memory=True,
            action_args={"skill": "mem-skill", "enforce_status_markers": False},
        ),
        record_memory=True,
        memory_config=cfg,
    )
    tick(sched, at(9, 0))
    stored = [e.content for e in parse_jsonl(memory_file_path(cfg, "alice")) if e.role == "assistant"]
    assert stored == ["short note"]
    assert client.calls[0][0].strip() == "long report"
    assert "MEMORY_NOTE" not in client.calls[0][0]

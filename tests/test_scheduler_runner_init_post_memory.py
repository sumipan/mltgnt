"""PersonaScheduler: constructor conflicts, interval jobs, persona display,
thread continuation, record_memory and the turn action."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mltgnt.config import MemoryConfig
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


def job_yaml(job_id: str, **kw) -> str:
    fields = {"id": job_id, "action": "probe", "notify": "silent"}
    fields.update(kw)
    if fields["notify"] == "post":
        fields.setdefault("space", "C1")
    lines = [
        f"  - {k}: {json.dumps(v)}" if i == 0 else f"    {k}: {json.dumps(v)}"
        for i, (k, v) in enumerate(fields.items())
    ]
    return "\n".join(lines) + "\n"


def build(tmp_path: Path, *jobs: str, client=None, **kw):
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


# 1. Constructor conflicts


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(notify_channel_resolver=lambda j: "C", persona_channels={"a": "C"}),
        dict(notify_channel_resolver=lambda j: "C", default_channel="C"),
        dict(record_memory=True, append_memory_fn=lambda *a, **k: True),
        dict(
            persona_post_display=True,
            persona_post_kwargs_resolver=lambda p, r: ({}, ""),
        ),
        dict(default_post_kwargs={"a": "b"}, default_slack_post_kwargs=lambda: {}),
    ],
    ids=[
        "resolver-persona-channels",
        "resolver-default-channel",
        "record-memory-append-fn",
        "display-resolver",
        "default-kwargs-both-forms",
    ],
)
def test_conflicting_constructor_arguments_are_rejected(tmp_path, kwargs):
    if kwargs.get("record_memory"):
        kwargs["memory_config"] = MemoryConfig(chat_dir=tmp_path / "chat")
    with pytest.raises(ConfigError) as ei:
        PersonaScheduler(
            FakeClient(),
            state_dir=tmp_path / "state",
            jobs=[],
            timezone="UTC",
            repo_root=tmp_path,
            **kwargs,
        )
    assert ei.value.code == "CONFIG_INVALID"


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


def test_patrol_continues_earlier_post_as_thread(tmp_path, monkeypatch):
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

    def fake_run_skill(job, **_kw):
        if job.action_args["skill"] == "observe":
            return Outcome.ok(observation)
        return Outcome.ok('PATROL_TARGETS: ["t1"]\n\nlook here')

    monkeypatch.setattr("mltgnt.scheduler.runner.run_skill", fake_run_skill)
    sched, client = build(
        tmp_path,
        job_yaml(
            "p", mode="interval", interval_minutes=5, action="patrol",
            notify="post", action_args={
                "observe_skill": "observe",
                "speak_skill": "speak",
                "quiet": {"active_hours": [0, 24]},
            },
        ),
    )
    sched.run_once("p")
    sched.run_once("p")
    assert len(client.calls) == 2
    first_id = "C1:1"
    assert client.calls[0][2] is None
    assert client.calls[1][2] == id_map.resolve_message_id(first_id)[1]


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


def test_declaration_values_format_fire_time(tmp_path):
    sched, _ = build(
        tmp_path,
        job_yaml("a", mode="scheduled", every_day_at="09:00"),
        declaration_values={"day": "%Y-%m-%d"},
    )
    job = sched._jobs[0] if hasattr(sched, "_jobs") else sched.jobs[0]
    assert sched._declaration_context(job, at(9, 0)) == {"day": "2030-01-15"}


def memory_action_outcome(tmp_path, action, **fields):
    cfg = MemoryConfig(
        chat_dir=tmp_path / "chat",
        chat_memory_dir=tmp_path / "chat",
        use_dream_summary=True,
    )
    sched, _ = build(
        tmp_path,
        job_yaml("m", mode="scheduled", every_day_at="09:00", action=action, **fields),
        memory_config=cfg,
    )
    job = sched._jobs[0] if hasattr(sched, "_jobs") else sched.jobs[0]
    return sched._actions[action](job)


def test_memory_dream_requires_persona(tmp_path):
    out = memory_action_outcome(tmp_path, "memory_dream")
    assert out.code == "USAGE_ERROR"


def test_memory_dream_runs_for_persona_without_entries(tmp_path):
    (tmp_path / "personas" / "alice").mkdir(parents=True)
    out = memory_action_outcome(tmp_path, "memory_dream", persona="alice")
    assert out.code != "USAGE_ERROR"


def test_memory_reflect_rejects_bad_args(tmp_path):
    out = memory_action_outcome(
        tmp_path, "memory_reflect", action_args={"max_chars": -1}
    )
    assert out.code == "USAGE_ERROR"


def test_spawn_drops_upstream_output_while_job_is_running(tmp_path):
    probe = Probe("x")
    sched, _ = build(
        tmp_path,
        job_yaml("a", mode="scheduled", every_day_at="09:00"),
        actions={"probe": probe},
    )
    job = sched._jobs[0] if hasattr(sched, "_jobs") else sched.jobs[0]
    sched._running.add(job.id)
    sched._spawn_job(job, at(9, 0).date(), upstream_output="upstream")
    assert probe.ran == 0


def test_background_thread_starts_and_stops(tmp_path):
    sched, _ = build(tmp_path, job_yaml("a", mode="scheduled", every_day_at="09:00"))
    sched.start_background()
    assert sched._thread is not None and sched._thread.is_alive()
    sched.start_background()
    sched.stop()
    assert sched._thread is None


def test_loop_survives_tick_exception(tmp_path, monkeypatch):
    sched, _ = build(tmp_path, job_yaml("a", mode="scheduled", every_day_at="09:00"))

    def boom(*a, **k):
        sched._stop.set()
        raise RuntimeError("boom")

    monkeypatch.setattr(sched, "tick", boom)
    sched.loop()


def test_day_rollover_prunes_state_and_tolerates_failure(tmp_path, monkeypatch):
    sched, _ = build(tmp_path, job_yaml("a", mode="scheduled", every_day_at="09:00"))
    tick(sched, at(8, 0))

    def fail(*a, **k):
        raise OSError("denied")

    monkeypatch.setattr(sched.paths, "prune", fail)
    tick(sched, datetime(2030, 1, 16, 8, 0, tzinfo=UTC))
    monkeypatch.setattr(sched.paths, "prune", lambda *a, **k: 2)
    tick(sched, datetime(2030, 1, 17, 8, 0, tzinfo=UTC))

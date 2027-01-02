"""Behaviour tests for the scheduled memory_reflect action."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory.api import append_memory_entry
from mltgnt.memory.semantic import SemanticStore
from mltgnt.persona.schema import SYSTEM_DEFAULT_ENGINE
from mltgnt.scheduler.actions.reflect import run_reflect_action
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.outcome import Outcome

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
EP_AT = NOW - timedelta(days=1)


def _job(**action_args) -> ScheduleJob:
    return ScheduleJob(
        id="reflect-job",
        mode="scheduled",
        action="memory_reflect",
        notify="none",
        timezone="UTC",
        action_args=action_args,
    )


def _reply(content: str = "likes tea", **extra) -> str:
    body = {
        "reflection": "summary",
        "add": [{"kind": "fact", "content": content, "subject": "user"}],
        "supersede": [],
        "procedure_notes": [],
    }
    body.update(extra)
    return json.dumps(body)


BAD_JSON = "not json at all"
BAD_RULE = _reply(supersede=["no-such-id"])


class Recorder:
    def __init__(self, *replies: Outcome) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    def __call__(self, body, engine, model, timeout, key, jobs_dir, exec_done_dir, **kwargs):
        self.calls.append({"body": body, "engine": engine, "model": model, "key": key})
        return self.replies.pop(0)


def _ok(text: str) -> Outcome:
    return Outcome.ok(text)


class Env:
    def __init__(self, tmp_path: Path) -> None:
        self.memory_dir = tmp_path / "memory"
        self.persona_dir = tmp_path / "agents"
        self.repo_root = tmp_path / "repo"
        self.config = MemoryConfig(
            chat_dir=tmp_path,
            chat_memory_dir=self.memory_dir,
            commit_debounce_sec=None,
        )
        self.state_file = self.memory_dir / ".reflect-state.json"
        self.audit_file = self.repo_root / "jobs" / "mltgnt-records.jsonl"

    def persona(self, stem: str, n: int = 1) -> None:
        (self.memory_dir / stem).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            assert append_memory_entry(
                self.config, stem, "user", f"episode {stem} {i}",
                at=EP_AT + timedelta(minutes=i), source_tag="test",
            )

    def run(self, job, enqueue, now=NOW) -> Outcome:
        return run_reflect_action(
            job,
            memory_dir=self.memory_dir,
            persona_dir=self.persona_dir,
            repo_root=self.repo_root,
            commit_debounce_sec=None,
            now=now,
            enqueue=enqueue,
        )

    def semantic(self, stem: str):
        return SemanticStore(
            self.memory_dir / stem / "semantic.jsonl", persona_stem=stem
        ).active()

    def facts(self, stem: str) -> list[str]:
        return [e.content for e in self.semantic(stem) if e.kind == "fact"]

    def state(self) -> dict:
        return json.loads(self.state_file.read_text(encoding="utf-8"))

    def audit(self) -> list[dict]:
        if not self.audit_file.exists():
            return []
        return [json.loads(x) for x in self.audit_file.read_text().splitlines() if x]


@pytest.fixture
def env(tmp_path, monkeypatch) -> Env:
    return Env(tmp_path)


# 1. usage errors


@pytest.mark.parametrize(
    "args",
    [
        {"bogus": 1},
        {"engine": 3},
        {"engine": ""},
        {"personas": "alice"},
        {"exclude": [1]},
        {"failure_threshold": 0},
        {"failure_threshold": -2},
        {"failure_threshold": True},
        {"max_chars": "10"},
    ],
)
def test_bad_action_args_are_usage_errors(env, args):
    env.persona("alice")
    rec = Recorder()
    out = env.run(_job(**args), rec)
    assert out.outcome == "failed"
    assert out.code == "USAGE_ERROR"
    assert out.detail
    assert rec.calls == []


def test_naive_now_is_usage_error(env):
    env.persona("alice")
    rec = Recorder()
    out = env.run(_job(), rec, now=datetime(2026, 1, 2, 3, 4, 5))
    assert out.code == "USAGE_ERROR"
    assert out.detail
    assert rec.calls == []


# 2. targets


def test_targets_come_from_persona_dirs_with_filters(env):
    for stem in ("alice", "bob", "carol"):
        env.persona(stem)
    (env.memory_dir / "archive").mkdir(exist_ok=True)
    (env.memory_dir / ".hidden").mkdir()

    rec = Recorder(*[_ok(_reply()) for _ in range(3)])
    assert env.run(_job(), rec).outcome == "ok"
    assert sorted(a["persona"] for a in env.audit()) == ["alice", "bob", "carol"]


def test_personas_and_exclude_narrow_targets(env):
    for stem in ("alice", "bob", "carol"):
        env.persona(stem)
    rec = Recorder(_ok(_reply()))
    env.run(_job(personas=["alice", "bob"], exclude=["bob"]), rec)
    assert [a["persona"] for a in env.audit()] == ["alice"]
    assert len(rec.calls) == 1


# 3. no episodes


def test_persona_without_episodes_is_skipped(env):
    (env.memory_dir / "alice").mkdir(parents=True)
    rec = Recorder()
    out = env.run(_job(), rec)
    assert out.outcome == "ok"
    assert rec.calls == []
    [rec_audit] = env.audit()
    assert rec_audit["kind"] == "memory_reflect"
    assert rec_audit["persona"] == "alice"
    assert rec_audit["outcome"] == "no_episodes"
    assert rec_audit["episodes"] == 0


# 4. apply and advance state


def test_valid_reply_is_applied_and_state_advances(env):
    env.persona("alice", n=2)
    rec = Recorder(_ok(_reply("likes tea")))
    out = env.run(_job(), rec)
    assert out.outcome == "ok"
    assert len(rec.calls) == 1
    assert not rec.calls[0]["key"].endswith(":retry")
    assert env.facts("alice") == ["likes tea"]

    st = env.state()["alice"]
    assert st["failures"] == 0
    assert st["last_ts"] is not None
    assert st["last_keys"]

    again = Recorder()
    assert env.run(_job(), again).outcome == "ok"
    assert again.calls == []
    assert [a["outcome"] for a in env.audit()] == ["applied", "no_episodes"]
    assert not (env.repo_root / "jobs" / "audit.jsonl").exists()


def test_configured_records_path_receives_the_audit_line(env, tmp_path):
    env.persona("alice")
    target = tmp_path / "elsewhere" / "records.jsonl"
    out = run_reflect_action(
        _job(),
        memory_dir=env.memory_dir,
        persona_dir=env.persona_dir,
        repo_root=env.repo_root,
        commit_debounce_sec=None,
        now=NOW,
        enqueue=Recorder(_ok(_reply("likes tea"))),
        records_path=target,
    )
    assert out.outcome == "ok"
    rows = [json.loads(x) for x in target.read_text().splitlines() if x]
    assert [r["kind"] for r in rows] == ["memory_reflect"]
    assert not env.audit_file.exists()


def test_new_episodes_after_apply_are_reflected_again(env):
    env.persona("alice")
    env.run(_job(), Recorder(_ok(_reply("one"))))
    assert append_memory_entry(
        env.config, "alice", "user", "later episode",
        at=EP_AT + timedelta(hours=1), source_tag="test",
    )
    rec = Recorder(_ok(_reply("two")))
    env.run(_job(), rec)
    assert len(rec.calls) == 1
    assert "later episode" in rec.calls[0]["body"]
    assert "episode alice 0" not in rec.calls[0]["body"]
    assert sorted(env.facts("alice")) == ["one", "two"]


# 5. retry


@pytest.mark.parametrize("bad", [BAD_JSON, BAD_RULE])
def test_invalid_reply_is_retried_once_and_second_applies(env, bad):
    env.persona("alice")
    rec = Recorder(_ok(bad), _ok(_reply("fixed")))
    out = env.run(_job(), rec)
    assert out.outcome == "ok"
    assert len(rec.calls) == 2
    first, second = rec.calls
    assert second["key"] == first["key"] + ":retry"
    assert "Previous reply violated the contract:" in second["body"]
    assert "Previous reply violated the contract:" not in first["body"]
    violations = second["body"].split("Previous reply violated the contract:")[1]
    assert violations.strip().splitlines()[0].startswith("- ")
    assert env.facts("alice") == ["fixed"]
    assert env.state()["alice"]["failures"] == 0


def test_rule_violation_is_named_in_retry_prompt(env):
    env.persona("alice")
    rec = Recorder(_ok(BAD_RULE), _ok(_reply()))
    env.run(_job(), rec)
    assert "no-such-id" in rec.calls[1]["body"]


# 6. failures


@pytest.mark.parametrize("second", [BAD_JSON, BAD_RULE])
def test_two_invalid_replies_fail_without_changing_memory(env, second):
    env.persona("alice")
    env.run(_job(), Recorder(_ok(_reply("kept"))))
    before = env.state()["alice"]
    mem_before = [e.id for e in env.semantic("alice")]
    assert append_memory_entry(
        env.config, "alice", "user", "newer", at=EP_AT + timedelta(hours=1),
        source_tag="test",
    )

    rec = Recorder(_ok(BAD_JSON), _ok(second))
    out = env.run(_job(failure_threshold=5), rec)
    assert len(rec.calls) == 2
    assert out.outcome == "ok"
    assert "failed:" in out.body and "alice" in out.body
    assert [e.id for e in env.semantic("alice")] == mem_before
    after = env.state()["alice"]
    assert after["last_ts"] == before["last_ts"]
    assert after["last_keys"] == before["last_keys"]
    assert after["failures"] == before["failures"] + 1
    assert env.audit()[-1]["outcome"] == "failed"
    assert env.audit()[-1]["reason"]


def test_failures_reaching_threshold_fail_the_job(env):
    env.persona("alice")
    for expected in (1, 2):
        out = env.run(_job(failure_threshold=3), Recorder(_ok(BAD_JSON), _ok(BAD_JSON)))
        assert out.outcome == "ok"
        assert env.state()["alice"]["failures"] == expected
    out = env.run(_job(failure_threshold=3), Recorder(_ok(BAD_JSON), _ok(BAD_JSON)))
    assert out.outcome == "failed"
    assert out.code == "REFLECT_FAILED"
    assert "alice" in out.detail
    assert env.state()["alice"]["failures"] == 3


def test_success_resets_failures(env):
    env.persona("alice")
    env.run(_job(), Recorder(_ok(BAD_JSON), _ok(BAD_JSON)))
    assert env.state()["alice"]["failures"] == 1
    env.run(_job(), Recorder(_ok(_reply())))
    assert env.state()["alice"]["failures"] == 0


def test_enqueue_failure_counts_as_failure(env):
    env.persona("alice")
    rec = Recorder(Outcome.failed("ENGINE_DOWN", "boom"))
    out = env.run(_job(), rec)
    assert len(rec.calls) == 1
    assert out.outcome == "ok"
    assert "failed:" in out.body and "alice" in out.body
    assert env.state()["alice"]["failures"] == 1
    assert env.state()["alice"]["last_ts"] is None
    assert env.semantic("alice") == []
    assert env.audit()[0]["outcome"] == "failed"

    out = env.run(_job(failure_threshold=2), Recorder(Outcome.failed("X", "boom")))
    assert out.code == "REFLECT_FAILED"


def test_retry_enqueue_failure_counts_as_failure(env):
    env.persona("alice")
    rec = Recorder(_ok(BAD_JSON), Outcome.failed("ENGINE_DOWN", "boom"))
    out = env.run(_job(failure_threshold=1), rec)
    assert out.code == "REFLECT_FAILED"
    assert env.state()["alice"]["failures"] == 1
    assert env.semantic("alice") == []


# 7. audit


def test_audit_record_per_persona(env):
    env.persona("alice", n=3)
    (env.memory_dir / "bob").mkdir()
    env.run(_job(), Recorder(_ok(_reply())))
    by_persona = {a["persona"]: a for a in env.audit()}
    assert set(by_persona) == {"alice", "bob"}
    a = by_persona["alice"]
    assert a["kind"] == "memory_reflect"
    assert a["outcome"] == "applied"
    assert a["episodes"] == 3
    assert a["reason"] == ""
    assert by_persona["bob"]["outcome"] == "no_episodes"
    assert by_persona["bob"]["episodes"] == 0


def test_audit_failed_record_has_reason(env):
    env.persona("alice", n=2)
    env.run(_job(), Recorder(_ok(BAD_JSON), _ok(BAD_RULE)))
    [a] = env.audit()
    assert a["outcome"] == "failed"
    assert a["episodes"] == 2
    assert "no-such-id" in a["reason"]


# 8. engine and model


def _write_persona(env: Env, stem: str, engine: str, model: str) -> None:
    env.persona_dir.mkdir(parents=True, exist_ok=True)
    (env.persona_dir / f"{stem}.md").write_text(
        f"---\npersona:\n  name: {stem}\nops:\n  engine: {engine}\n  model: {model}\n---\nbody\n",
        encoding="utf-8",
    )


def test_engine_and_model_from_action_args(env):
    env.persona("alice")
    _write_persona(env, "alice", "codex", "persona-model")
    rec = Recorder(_ok(_reply()))
    env.run(_job(engine="cursor", model="arg-model"), rec)
    assert rec.calls[0]["engine"] == "cursor"
    assert rec.calls[0]["model"] == "arg-model"


def test_engine_and_model_from_persona_frontmatter(env):
    env.persona("alice")
    _write_persona(env, "alice", "codex", "persona-model")
    rec = Recorder(_ok(_reply()))
    env.run(_job(), rec)
    assert rec.calls[0]["engine"] == "codex"
    assert rec.calls[0]["model"] == "persona-model"


def test_engine_falls_back_to_system_default(env, monkeypatch):
    monkeypatch.delenv("MLTGNT_DEFAULT_ENGINE", raising=False)
    env.persona("alice")
    rec = Recorder(_ok(_reply()))
    env.run(_job(), rec)
    assert rec.calls[0]["engine"] == SYSTEM_DEFAULT_ENGINE
    assert rec.calls[0]["model"] is None


# 9. failures that are not reply problems


def test_store_write_error_is_not_retried(env, monkeypatch):
    env.persona("alice")
    rec = Recorder(_ok(_reply()), _ok(_reply()))

    def boom(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(SemanticStore, "append", boom)
    out = env.run(_job(), rec)
    assert len(rec.calls) == 1
    assert out.outcome == "failed" and out.code == "REFLECT_FAILED"
    assert "alice" in out.detail and "semantic.jsonl" in out.detail
    assert env.state()["alice"]["failures"] == 1
    assert [a["outcome"] for a in env.audit()] == ["failed"]


def test_later_append_failure_leaves_first_fact_once(env, monkeypatch):
    env.persona("alice")
    reply = json.dumps({
        "reflection": "s",
        "add": [
            {"kind": "fact", "content": "one", "subject": "user"},
            {"kind": "fact", "content": "two", "subject": "user"},
        ],
        "supersede": [],
        "procedure_notes": [],
    })
    rec = Recorder(_ok(reply), _ok(reply))
    real = SemanticStore.append
    n = {"c": 0}

    def flaky(self, *a, **k):
        n["c"] += 1
        if n["c"] == 2:
            raise OSError("disk full")
        return real(self, *a, **k)

    monkeypatch.setattr(SemanticStore, "append", flaky)
    out = env.run(_job(), rec)
    assert out.code == "REFLECT_FAILED"
    assert len(rec.calls) == 1
    assert env.facts("alice") == ["one"]


@pytest.mark.parametrize("key", ["personas", "exclude"])
def test_unknown_persona_names_are_usage_error(env, key):
    env.persona("alice")
    env.persona("bob")
    rec = Recorder()
    out = env.run(_job(**{key: ["no-such-name"]}), rec)
    assert out.code == "USAGE_ERROR"
    assert "no-such-name" in out.detail and "alice, bob" in out.detail
    assert rec.calls == []
    assert not env.state_file.exists()


def test_unloadable_persona_file_fails_only_that_persona(env):
    env.persona("alice")
    env.persona("bob")
    env.persona_dir.mkdir(parents=True)
    (env.persona_dir / "alice.md").write_text("---\n: [broken\n---\nbody\n", encoding="utf-8")
    rec = Recorder(_ok(_reply()))
    out = env.run(_job(), rec)
    assert out.code == "REFLECT_FAILED"
    assert out.detail.startswith("alice:")
    assert len(rec.calls) == 1
    assert env.facts("bob") == ["likes tea"]
    by = {a["persona"]: a for a in env.audit()}
    assert by["alice"]["outcome"] == "failed" and by["alice"]["reason"]
    assert by["bob"]["outcome"] == "applied"


def test_exception_for_one_persona_does_not_stop_others(env, monkeypatch):
    from mltgnt.memory._format import MemoryFormatError as Fmt
    import mltgnt.scheduler.actions.reflect as mod

    for stem in ("alice", "bob", "carol"):
        env.persona(stem)
    real = mod.archive_episodes

    def arch(path, **kw):
        if path.name == "alice":
            raise Fmt("bad record in alice")
        return real(path, **kw)

    monkeypatch.setattr(mod, "archive_episodes", arch)
    rec = Recorder(_ok(_reply()), _ok(_reply()))
    out = env.run(_job(), rec)
    assert out.outcome == "failed" and out.code == "REFLECT_FAILED"
    assert "alice" in out.detail
    assert env.facts("bob") == ["likes tea"] and env.facts("carol") == ["likes tea"]
    assert env.state()["alice"]["failures"] == 1

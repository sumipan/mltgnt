"""run_skill: persona engine/model choice, refused arguments, audit lines, notes commit, command tools."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest
from ghdag.dag import DONE_FANOUT_CHILD_FAILED
from ghdag.llm import ENGINE_SPECS

import mltgnt.config
from mltgnt.bridges.permission import uses_command_tools
from mltgnt.config import HostRoots, NotesCommitConfig, set_notes_commit_config
from mltgnt.persona.schema import system_default_engine
from mltgnt.scheduler.actions.skill import run_skill
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.models import ProducesSpec, SideEffectsSpec, SkillCommand, SkillMeta
from mltgnt.skill.outcome import Outcome

TASK_UUID = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
PERSONA_BODY = (
    "## Background\nb\n\n## Values\nv\n\n## Reaction patterns\nr\n\n"
    "## Tone\nt\n\n## Output format\no\n"
)
PERSONA_ENGINE = "codex"
PERSONA_MODEL = "fixture-model-alpha"


class Fake:
    """Scripted engine boundary: records enqueued steps, replays replies."""

    def __init__(self) -> None:
        self.steps: list[SimpleNamespace] = []
        self.replies: list[str] = []
        self.repeat_last = False
        self.outcomes: list[str] = []
        self.details: list[str] = []
        self.reply_obj: object = None
        self.on_wait: Callable[[], None] | None = None


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(mltgnt.config, "_host_roots", None)
    monkeypatch.delenv("REPO_ROOT", raising=False)
    yield
    set_notes_commit_config(None)


@pytest.fixture
def repo_root(tmp_path) -> Path:
    root = tmp_path / "repo"
    (root / "jobs").mkdir(parents=True)
    return root


@pytest.fixture
def fake(monkeypatch) -> Fake:
    f = Fake()
    line = json.dumps({"uuid": TASK_UUID, "engine": "claude"})

    def _enqueue(self, steps, *a, **k):
        f.steps.extend(
            SimpleNamespace(
                engine=s.engine,
                model=s.model,
                prompt=s.template,
                permission=getattr(s, "permission", None),
            )
            for s in steps
        )
        return [line]

    def _wait(*_a, **_k):
        if f.on_wait is not None:
            f.on_wait()
        body = f.replies[0] if f.repeat_last and len(f.replies) == 1 else f.replies.pop(0)
        outcome = f.outcomes.pop(0) if f.outcomes else "success"
        detail = f.details.pop(0) if f.details else ""
        return SimpleNamespace(
            outcome=outcome,
            final_body=body,
            reply=f.reply_obj,
            output_tail=detail,
            done="",
            stderr_path=None,
            resumed=False,
        )

    monkeypatch.setattr("ghdag.pipeline.TaskQueue.enqueue", _enqueue)
    monkeypatch.setattr("ghdag.pipeline.wait_result", _wait)
    return f


def _meta(tmp_path: Path, **kw) -> SkillMeta:
    d = tmp_path / "skills" / "demo"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "SKILL.md"
    path.write_text("---\nname: demo\ndescription: demo\n---\nDo the thing.\n", encoding="utf-8")
    base = dict(
        name="demo",
        description="demo",
        argument_hint="",
        model=None,
        path=path,
        skill_io="v1",
        produces=ProducesSpec(status_markers=["DONE"]),
    )
    base.update(kw)
    return SkillMeta(**base)


def _job(**args) -> ScheduleJob:
    action_args = {"skill": "demo", "enforce_status_markers": False, **args}
    return ScheduleJob(
        id="job-fixture",
        mode="interval",
        action="skill",
        notify="none",
        timezone="UTC",
        timeout_seconds=5,
        action_args=action_args,
    )


def _persona(
    tmp_path: Path, name: str = "fixture-alpha", skills: list[str] | None = None
) -> Path:
    pdir = tmp_path / "personas"
    pdir.mkdir(exist_ok=True)
    skills_line = f"  skills: [{', '.join(skills)}]\n" if skills is not None else ""
    (pdir / f"{name}.md").write_text(
        f"---\npersona:\n  name: {name}\nops:\n  engine: {PERSONA_ENGINE}\n"
        f"  model: {PERSONA_MODEL}\n{skills_line}---\n{PERSONA_BODY}",
        encoding="utf-8",
    )
    return pdir


def _run(tmp_path, repo_root, meta, job, skill_registry=None) -> Outcome:
    pdir = tmp_path / "personas"
    pdir.mkdir(exist_ok=True)
    return run_skill(
        job,
        persona_dir=pdir,
        skill_registry=skill_registry if skill_registry is not None else {"demo": meta},
        default_tz="UTC",
        repo_root=repo_root,
    )


def _audit(repo_root: Path, event: str) -> list[dict]:
    assert not (repo_root / "jobs" / "audit.jsonl").exists()
    path = repo_root / "jobs" / "mltgnt-records.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    return [r for r in rows if r.get("event_type") == event]


# --- 1. persona decides engine and model -------------------------------------


def test_persona_engine_and_model_are_used(tmp_path, repo_root, fake):
    _persona(tmp_path)
    fake.replies.append("ok")
    out = _run(tmp_path, repo_root, _meta(tmp_path), _job(persona="fixture-alpha"))
    assert out.outcome == "ok"
    assert (fake.steps[0].engine, fake.steps[0].model) == (PERSONA_ENGINE, PERSONA_MODEL)


def test_action_args_engine_and_model_override_persona(tmp_path, repo_root, fake):
    _persona(tmp_path)
    fake.replies.append("ok")
    job = _job(persona="fixture-alpha", engine="cursor", model="fixture-model-beta")
    _run(tmp_path, repo_root, _meta(tmp_path), job)
    assert (fake.steps[0].engine, fake.steps[0].model) == ("cursor", "fixture-model-beta")


def test_without_persona_the_system_default_engine_is_used(tmp_path, repo_root, fake):
    fake.replies.append("ok")
    _run(tmp_path, repo_root, _meta(tmp_path), _job())
    assert fake.steps[0].engine == system_default_engine()


def test_configured_records_path_receives_skill_result(tmp_path, repo_root, fake):
    fake.replies.append("ok")
    target = tmp_path / "elsewhere" / "records.jsonl"
    target.parent.mkdir()
    persona_dir = tmp_path / "personas"
    persona_dir.mkdir(exist_ok=True)
    out = run_skill(
        _job(),
        persona_dir=persona_dir,
        skill_registry={"demo": _meta(tmp_path)},
        default_tz="UTC",
        repo_root=repo_root,
        records_path=target,
    )
    assert out.outcome == "ok"
    rows = [json.loads(x) for x in target.read_text(encoding="utf-8").splitlines() if x]
    assert [r for r in rows if r.get("event_type") == "skill_result"]
    assert not (repo_root / "jobs" / "mltgnt-records.jsonl").exists()
    assert not (repo_root / "jobs" / "audit.jsonl").exists()


# --- 2. refused job arguments ------------------------------------------------


def _refusal_cases():
    return [
        ("no_skill", {"skill": ""}, False, "job-fixture"),
        ("unknown_skill", {"skill": "missing-skill"}, False, "missing-skill"),
        ("unknown_persona", {"persona": "fixture-ghost"}, False, "fixture-ghost"),
        ("bad_argv", {"argv": ["ok", 3]}, True, "job-fixture"),
        ("memory_without_persona", {"memory_max_bytes": 100}, False, "job-fixture"),
    ]


@pytest.mark.parametrize(
    "args,script,needle",
    [c[1:] for c in _refusal_cases()],
    ids=[c[0] for c in _refusal_cases()],
)
def test_refused_job_arguments_fail_with_usage_error(
    tmp_path, repo_root, fake, args, script, needle
):
    meta = _meta(tmp_path, run=("echo",)) if script else _meta(tmp_path)
    out = _run(tmp_path, repo_root, meta, _job(**args))
    assert out.outcome == "failed"
    assert out.code == "USAGE_ERROR"
    assert needle in (out.detail or "")
    assert fake.steps == []


# --- 3. context injection audit ----------------------------------------------


def test_knowledge_context_writes_one_context_injection_record(tmp_path, repo_root, fake):
    know = tmp_path / "know.md"
    know.write_text("first paragraph\n\nsecond paragraph\n", encoding="utf-8")
    fake.replies.append("ok")
    meta = _meta(tmp_path, knowledge_paths=[know])
    _run(tmp_path, repo_root, meta, _job(knowledge_count=2))
    records = _audit(repo_root, "context_injection")
    assert len(records) == 1
    assert records[0]["knowledge_count"] > 0
    assert records[0]["job_id"] == "job-fixture"


def test_job_without_context_writes_no_context_injection_record(tmp_path, repo_root, fake):
    fake.replies.append("ok")
    _run(tmp_path, repo_root, _meta(tmp_path), _job())
    assert _audit(repo_root, "context_injection") == []


# --- 4. fan-out audit --------------------------------------------------------


def test_fanout_reply_children_are_counted_in_audit(tmp_path, repo_root, fake):
    fake.replies.append("ok")
    fake.reply_obj = SimpleNamespace(children=[object(), object(), object()], status="ok")
    _run(tmp_path, repo_root, _meta(tmp_path), _job(enable_fanout=True))
    records = _audit(repo_root, "skill_fanout")
    assert len(records) == 1
    assert records[0]["children"] == 3
    assert records[0]["ok"] is True


def test_fanout_child_failure_is_audited_as_not_ok(tmp_path, repo_root, fake):
    fake.replies.append("")
    fake.outcomes.append("failed_exit")
    fake.details.append(f"{DONE_FANOUT_CHILD_FAILED} child 2")
    out = _run(tmp_path, repo_root, _meta(tmp_path), _job(enable_fanout=True))
    assert out.outcome == "failed"
    records = _audit(repo_root, "skill_fanout")
    assert len(records) == 1
    assert records[0]["ok"] is False


# --- 5. notes commit ---------------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    )
    return done.stdout


def test_notes_commit_contains_only_declared_writes(tmp_path, repo_root, fake, monkeypatch):
    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir()
    host.mkdir()
    _git(notes, "init", "-q")
    _git(notes, "config", "user.name", "fixture")
    _git(notes, "config", "user.email", "fixture@example.invalid")
    _git(notes, "config", "commit.gpgsign", "false")
    (notes / "seed.txt").write_text("seed", encoding="utf-8")
    _git(notes, "add", "-A")
    _git(notes, "commit", "-q", "-m", "seed")
    before = _git(notes, "rev-list", "--count", "HEAD").strip()

    monkeypatch.setattr(mltgnt.config, "_host_roots", HostRoots(notes=notes, host=host))
    set_notes_commit_config(NotesCommitConfig(subject_prefix="notes"))

    def _write() -> None:
        (notes / "out").mkdir(exist_ok=True)
        (notes / "out" / "a.md").write_text("a", encoding="utf-8")
        (notes / "other.txt").write_text("o", encoding="utf-8")

    fake.on_wait = _write
    fake.replies.append("ok")
    meta = _meta(tmp_path, side_effects=SideEffectsSpec(writes=["${NOTES_ROOT}/out/*.md"]))
    _run(tmp_path, repo_root, meta, _job(permission="text_only"))

    assert int(_git(notes, "rev-list", "--count", "HEAD").strip()) == int(before) + 1
    assert "out/a.md" in _git(notes, "show", "--name-only", "--format=", "HEAD")
    assert "other.txt" in _git(notes, "status", "--porcelain")


# --- 6. command tools --------------------------------------------------------


def _command_engine() -> str:
    return next(e for e in ENGINE_SPECS if uses_command_tools(e))


def _tool_setup(tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir()
    host.mkdir()
    monkeypatch.setattr(mltgnt.config, "_host_roots", HostRoots(notes=notes, host=host))
    return _meta(tmp_path, commands=[SkillCommand(name="say", run=("printf", "result[%s]"))])


TOOL_CALL = 'working\n```mltgnt-tool\n{"tool": "say", "args": ["fixture-token"]}\n```'


def test_command_tool_result_is_fed_back_to_the_engine(tmp_path, repo_root, fake, monkeypatch):
    meta = _tool_setup(tmp_path, monkeypatch)
    fake.replies.extend([TOOL_CALL, "final answer"])
    out = _run(tmp_path, repo_root, meta, _job(engine=_command_engine()))
    assert out.outcome == "ok"
    assert out.body == "final answer"
    assert len(fake.steps) == 2
    assert "result[fixture-token]" in fake.steps[1].prompt


def test_command_tool_rounds_are_limited(tmp_path, repo_root, fake, monkeypatch):
    meta = _tool_setup(tmp_path, monkeypatch)
    fake.replies.append(TOOL_CALL)
    fake.repeat_last = True
    out = _run(tmp_path, repo_root, meta, _job(engine=_command_engine()))
    assert out.outcome == "failed"
    assert out.code == "COMMAND_TOOL_ROUNDS_EXCEEDED"


# --- 6b. the running skill joins the persona's listed skills -----------------


def _assembled_engine() -> str:
    return next(e for e in ENGINE_SPECS if not uses_command_tools(e) and e != "shell")


def _named_meta(tmp_path: Path, name: str, command: str) -> SkillMeta:
    return _meta(
        tmp_path,
        name=name,
        commands=[SkillCommand(name=command, run=(command, "x"))],
    )


def _selection_registry(tmp_path: Path) -> dict[str, SkillMeta]:
    return {
        "demo": _named_meta(tmp_path, "demo", "demo-say"),
        "other": _named_meta(tmp_path, "other", "other-say"),
        "stranger": _named_meta(tmp_path, "stranger", "stranger-say"),
    }


def _roots_setup(tmp_path, monkeypatch) -> None:
    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir()
    host.mkdir()
    monkeypatch.setattr(mltgnt.config, "_host_roots", HostRoots(notes=notes, host=host))


def _call(name: str) -> str:
    return f'```mltgnt-tool\n{{"tool": "{name}", "args": []}}\n```'


def _run_selection(tmp_path, repo_root, engine, skills):
    reg = _selection_registry(tmp_path)
    _persona(tmp_path, skills=skills)
    job = _job(engine=engine, persona="fixture-alpha")
    return reg, lambda: _run(tmp_path, repo_root, reg["demo"], job, skill_registry=reg)


def test_job_allowed_tools_include_running_and_listed_skill(
    tmp_path, repo_root, fake, monkeypatch
):
    _roots_setup(tmp_path, monkeypatch)
    fake.replies.append("done")
    _reg, run = _run_selection(tmp_path, repo_root, _assembled_engine(), ["other"])
    assert run().outcome == "ok"
    allowed = " ".join(fake.steps[0].permission.allowed_tools)
    assert "Bash(demo-say" in allowed
    assert "Bash(other-say" in allowed
    assert "stranger-say" not in allowed


def test_job_allowed_tools_cover_all_skills_without_persona_list(
    tmp_path, repo_root, fake, monkeypatch
):
    _roots_setup(tmp_path, monkeypatch)
    fake.replies.append("done")
    _reg, run = _run_selection(tmp_path, repo_root, _assembled_engine(), None)
    assert run().outcome == "ok"
    allowed = " ".join(fake.steps[0].permission.allowed_tools)
    for name in ("demo-say", "other-say", "stranger-say"):
        assert f"Bash({name}" in allowed


def test_job_command_tool_runs_the_running_skills_command(
    tmp_path, repo_root, fake, monkeypatch
):
    _roots_setup(tmp_path, monkeypatch)
    fake.replies.extend([_call("demo-say"), "final"])
    _reg, run = _run_selection(tmp_path, repo_root, _command_engine(), ["other"])
    reg = _reg
    reg["demo"].commands[0] = SkillCommand(name="demo-say", run=("printf", "demo-out"))
    out = run()
    assert out.outcome == "ok"
    assert len(fake.steps) == 2
    assert "demo-out" in fake.steps[1].prompt


def test_job_command_tool_offers_listed_skill_but_not_stranger(
    tmp_path, repo_root, fake, monkeypatch
):
    _roots_setup(tmp_path, monkeypatch)
    fake.replies.extend([_call("other-say"), _call("stranger-say"), "final"])
    reg, run = _run_selection(tmp_path, repo_root, _command_engine(), ["other"])
    reg["other"].commands[0] = SkillCommand(name="other-say", run=("printf", "other-out"))
    reg["stranger"].commands[0] = SkillCommand(
        name="stranger-say", run=("printf", "stranger-out")
    )
    run()
    assert "other-out" in fake.steps[1].prompt
    assert all("stranger-out" not in s.prompt for s in fake.steps)


def test_job_command_tool_offers_every_skill_without_persona_list(
    tmp_path, repo_root, fake, monkeypatch
):
    _roots_setup(tmp_path, monkeypatch)
    fake.replies.extend([_call("stranger-say"), "final"])
    reg, run = _run_selection(tmp_path, repo_root, _command_engine(), None)
    reg["stranger"].commands[0] = SkillCommand(
        name="stranger-say", run=("printf", "stranger-out")
    )
    run()
    assert "stranger-out" in fake.steps[1].prompt


def test_job_does_not_change_the_persona_skills_list(
    tmp_path, repo_root, fake, monkeypatch
):
    _roots_setup(tmp_path, monkeypatch)
    fake.replies.append("done")
    _reg, run = _run_selection(tmp_path, repo_root, _assembled_engine(), ["other"])
    run()
    from mltgnt.persona import load_persona

    persona = load_persona("fixture-alpha", persona_dir=tmp_path / "personas")
    assert persona.fm.skills == ["other"]
    from mltgnt.scheduler.actions.skill import _job_tool_selection

    listed = ["other"]
    assert _job_tool_selection(listed, "demo") == frozenset({"other", "demo"})
    assert listed == ["other"]
    assert _job_tool_selection([], "demo") == frozenset({"demo"})
    assert _job_tool_selection(None, "demo") is None


def test_job_allowed_tools_with_empty_persona_list_hold_only_running_skill(
    tmp_path, repo_root, fake, monkeypatch
):
    _roots_setup(tmp_path, monkeypatch)
    fake.replies.append("done")
    _reg, run = _run_selection(tmp_path, repo_root, _assembled_engine(), [])
    assert run().outcome == "ok"
    allowed = " ".join(fake.steps[0].permission.allowed_tools)
    assert "Bash(demo-say" in allowed
    assert "other-say" not in allowed
    assert "stranger-say" not in allowed


def test_job_command_tool_with_empty_persona_list_runs_only_running_skill(
    tmp_path, repo_root, fake, monkeypatch
):
    _roots_setup(tmp_path, monkeypatch)
    fake.replies.extend([_call("demo-say"), _call("other-say"), "final"])
    reg, run = _run_selection(tmp_path, repo_root, _command_engine(), [])
    reg["demo"].commands[0] = SkillCommand(name="demo-say", run=("printf", "demo-out"))
    reg["other"].commands[0] = SkillCommand(name="other-say", run=("printf", "other-out"))
    run()
    assert "demo-out" in fake.steps[1].prompt
    assert all("other-out" not in st.prompt for st in fake.steps)

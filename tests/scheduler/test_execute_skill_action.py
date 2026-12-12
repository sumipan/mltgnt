"""execute_action skill action and fanout tests."""
from __future__ import annotations

import json
import shlex
from unittest.mock import MagicMock, patch

import pytest
from pathlib import Path

from mltgnt.scheduler import PersonaScheduler, ScheduleJob
from mltgnt.skill.models import Declaration, SkillMeta
from mltgnt.skill.outcome import Outcome



def _make_skill_meta(name: str, tmp_path: Path) -> SkillMeta:
    skill_dir = tmp_path / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        "---\nname: {}\ndescription: test skill\n---\n\nskill body".format(name),
        encoding="utf-8",
    )
    return SkillMeta(
        name=name,
        description="test skill",
        argument_hint="",
        model=None,
        path=skill_file,
    )


def _make_persona(tmp_path: Path, name: str, engine: str = "claude", model: str = "claude-sonnet-4-6") -> Path:
    persona_dir = tmp_path / "agents"
    persona_dir.mkdir(parents=True, exist_ok=True)
    p = persona_dir / f"{name}.md"
    p.write_text(
        "---\n"
        f"persona:\n  name: {name}\n"
        f"ops:\n  engine: {engine}\n  model: {model}\n"
        "---\n\n## Basic information\n\npersona body",
        encoding="utf-8",
    )
    return p


def _make_skill_scheduler(tmp_path: Path, skill_name: str = "test-skill") -> tuple[PersonaScheduler, SkillMeta]:
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[], repo_root=tmp_path)
    meta = _make_skill_meta(skill_name, tmp_path)
    sch._skill_registry = {skill_name: meta}
    return sch, meta


def _skill_job(**overrides) -> ScheduleJob:
    defaults = dict(
        id="skill_job",
        mode="scheduled",
        action="skill",
        notify="silent",
        every_day_at="10:00",
        action_args={
            "skill": "test-skill",
            "persona": "persona-a",
        },
    )
    defaults.update(overrides)
    return ScheduleJob.from_dict(defaults)


_RUN_JOB = "mltgnt.bridges.ghdag_bridge.run_job_with_reply"


def _tuple_result(result: Outcome | tuple[bool, str]) -> tuple[bool, str]:
    if isinstance(result, Outcome):
        if result.outcome == "ok":
            return True, result.body
        if result.outcome == "skipped":
            return True, ""
        return False, result.detail or result.code or ""
    return result


def _enqueue_side_effect(return_value=(True, "")):
    captured: list[dict] = []

    def _fake(**kwargs):
        captured.append(kwargs)
        ok, msg = return_value
        if ok:
            return Outcome.ok(msg), None
        if isinstance(msg, str) and msg.startswith("timeout"):
            return Outcome.failed("TIMEOUT", msg), None
        return Outcome.failed("OTHER", msg), None

    return captured, _fake


def test_skill_action_success(tmp_path: Path) -> None:
    """skill action: enqueue_and_wait Home (True, stdout) → (True, stdout) """
    sch, meta = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a", engine="claude", model="claude-sonnet-4-6")
    job = _skill_job()

    _capt, _fake = _enqueue_side_effect((True, "Response text"))
    with patch(_RUN_JOB, side_effect=_fake):
        ok, msg = _tuple_result(sch.execute_action(job))

    _enqueue_kw = _capt[-1]
    assert ok is True
    assert msg == "Response text"


def test_skill_action_persona_in_prompt(tmp_path: Path) -> None:
    """Persona body appears in the prompt before the skill body."""
    sch, meta = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a", engine="claude", model="claude-sonnet-4-6")
    job = _skill_job()

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    prompt = _enqueue_kw["prompt"]
    assert "persona body" in prompt
    assert "skill body" in prompt
    assert prompt.index("persona body") < prompt.index("skill body")


def test_skill_action_engine_explicit(tmp_path: Path) -> None:
    """action_args.engine When specified enqueue_and_wait correct engine is passed."""
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a", engine="claude", model="claude-sonnet-4-6")
    job = _skill_job(action_args={"skill": "test-skill", "persona": "persona-a", "engine": "gemini"})

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    assert _enqueue_kw["engine"] == "gemini"


def test_skill_action_model_explicit(tmp_path: Path) -> None:
    """action_args.model When specified enqueue_and_wait correct model is passed."""
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a", engine="claude", model="claude-sonnet-4-6")
    job = _skill_job(action_args={"skill": "test-skill", "persona": "persona-a", "model": "claude-opus-4-6"})

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    assert _enqueue_kw["model"] == "claude-opus-4-6"


def test_skill_action_engine_fallback_to_persona(tmp_path: Path) -> None:
    """engine Persona when not specified engine Use the field."""
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a", engine="gemini", model="gemini-2.5-flash")
    job = _skill_job(action_args={"skill": "test-skill", "persona": "persona-a"})

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    assert _enqueue_kw["engine"] == "gemini"


def test_skill_action_model_fallback_to_persona(tmp_path: Path) -> None:
    """model Persona when not specified model Use the field."""
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a", engine="gemini", model="gemini-2.5-pro")
    job = _skill_job(action_args={"skill": "test-skill", "persona": "persona-a"})

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    assert _enqueue_kw["model"] == "gemini-2.5-pro"


def test_skill_action_no_argv(tmp_path: Path) -> None:
    """argv If not specified, it will be prompted 'Argument:' not included."""
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a")
    job = _skill_job(action_args={"skill": "test-skill", "persona": "persona-a"})

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    assert "Argument:" not in _enqueue_kw["prompt"]


def test_skill_action_engine_error(tmp_path: Path) -> None:
    """enqueue_and_wait Home (False, ...) → execute_action Home (False, ...) """
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a")
    job = _skill_job()

    with patch(_RUN_JOB, return_value=(Outcome.failed("ENGINE_ERROR", "engine error detail"), None)):
        ok, msg = _tuple_result(sch.execute_action(job))

    assert ok is False
    assert "engine error detail" in msg


def test_skill_action_timeout(tmp_path: Path) -> None:
    """enqueue_and_wait Home timeout return execute_action Home (False, "timeout ...") """
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a")
    job = _skill_job()

    with patch(_RUN_JOB, return_value=(Outcome.failed("TIMEOUT", "timeout (120s)"), None)):
        ok, msg = _tuple_result(sch.execute_action(job))

    assert ok is False
    assert msg == "timeout (120s)"


def test_skill_action_rejected(tmp_path: Path) -> None:
    """REJECTED Status (False, 'rejected: REJECTED') """
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a")
    job = _skill_job()

    with patch(_RUN_JOB, return_value=(Outcome.failed("REJECTED", "rejected: REJECTED"), None)):
        ok, msg = _tuple_result(sch.execute_action(job))

    assert ok is False
    assert msg == "rejected: REJECTED"


def test_skill_action_empty_result(tmp_path: Path) -> None:
    """EMPTY_RESULT Status (False, 'empty_result: EMPTY_RESULT') """
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a")
    job = _skill_job()

    with patch(_RUN_JOB, return_value=(Outcome.failed("EMPTY_RESULT", "empty_result: EMPTY_RESULT"), None)):
        ok, msg = _tuple_result(sch.execute_action(job))

    assert ok is False
    assert msg == "empty_result: EMPTY_RESULT"


def test_skill_action_idempotency_key_format(tmp_path: Path) -> None:
    """enqueue_and_wait Passed to idempotency_key Home 'scheduler:{job.id}:...' format."""
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a")
    job = _skill_job()

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    key = _enqueue_kw["idempotency_key"]
    assert key.startswith(f"scheduler:{job.id}:")


_UUID_V4_RE = (
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)


def test_skill_action_request_id_uuid_v4(tmp_path: Path) -> None:
    """run_skill_action generate request_id Home UUID v4 format."""
    import re

    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a")
    job = _skill_job()

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    request_id = _enqueue_kw["request_id"]
    assert re.match(_UUID_V4_RE, request_id)


def test_skill_action_missing_skill_name(tmp_path: Path) -> None:
    """action_args.skill Not specified → (False, Error message)."""
    sch, _ = _make_skill_scheduler(tmp_path)
    job = _skill_job(action_args={"persona": "persona-a"})

    ok, msg = _tuple_result(sch.execute_action(job))

    assert ok is False
    assert "action_args.skill" in msg


def test_skill_action_llm_without_persona(tmp_path: Path) -> None:
    """Issue #8728: LLM skill (no run) without action_args.persona enqueues and returns output."""
    sch, _ = _make_skill_scheduler(tmp_path)
    job = _skill_job(action_args={"skill": "test-skill"})

    _capt, _fake = _enqueue_side_effect((True, "Response text"))
    with patch(_RUN_JOB, side_effect=_fake):
        ok, msg = _tuple_result(sch.execute_action(job))

    assert ok is True
    assert msg == "Response text"


def test_skill_action_skill_not_found(tmp_path: Path) -> None:
    """A name absent from the skill registry → (False, 'Skill not found')."""
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a")
    job = _skill_job(action_args={"skill": "nonexistent-skill", "persona": "persona-a"})

    ok, msg = _tuple_result(sch.execute_action(job))

    assert ok is False
    assert "Skill not found" in msg
    assert "nonexistent-skill" in msg


def test_skill_action_persona_file_not_found(tmp_path: Path) -> None:
    """Persona file absent → (False, 'Persona file not found')."""
    sch, _ = _make_skill_scheduler(tmp_path)
    # Don't make a persona file
    job = _skill_job(action_args={"skill": "test-skill", "persona": "Not Found"})

    ok, msg = _tuple_result(sch.execute_action(job))

    assert ok is False
    assert "Persona file not found" in msg



def _make_skill_meta_with_body(name: str, tmp_path: Path, body: str, model: str | None = None) -> SkillMeta:
    """body Home model Contact Us SkillMeta """
    skill_dir = tmp_path / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    fm_model = f"model: {model}\n" if model is not None else ""
    skill_file.write_text(
        f"---\nname: {name}\ndescription: test skill\n{fm_model}---\n\n{body}",
        encoding="utf-8",
    )
    return SkillMeta(name=name, description="test skill", argument_hint="", model=model, path=skill_file)


# ---------------------------------------------------------------------------
# Issue #270: runner.run() Variable subst tion viaAC1-AC4)
# ---------------------------------------------------------------------------


def test_skill_action_substitutes_skill_dir(tmp_path: Path) -> None:
    """AC1: expand $SKILL_DIR to the skill file's parent directory."""
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[], repo_root=tmp_path)
    meta = _make_skill_meta_with_body("test-skill", tmp_path, "$SKILL_DIR/scripts/run.py Run")
    sch._skill_registry = {"test-skill": meta}
    _make_persona(tmp_path, "persona-a")
    job = _skill_job()

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    skill_dir_path = (tmp_path / "skills" / "test-skill").resolve()
    expected = str(skill_dir_path) + "/scripts/run.py Run"
    assert expected in _enqueue_kw["prompt"]


def test_skill_action_substitutes_arguments(tmp_path: Path) -> None:
    """AC2: expand $ARGUMENTS, $0, and $1."""
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[], repo_root=tmp_path)
    meta = _make_skill_meta_with_body("test-skill", tmp_path, "$ARGUMENTS → $0 $1")
    sch._skill_registry = {"test-skill": meta}
    _make_persona(tmp_path, "persona-a")
    job = _skill_job(action_args={"skill": "test-skill", "persona": "persona-a", "argv": ["hello", "world"]})

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    assert "hello world → hello world" in _enqueue_kw["prompt"]


def test_skill_action_substitutes_persona_name(tmp_path: Path) -> None:
    """AC5: expand $PERSONA to persona.name."""
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[], repo_root=tmp_path)
    meta = _make_skill_meta_with_body("test-skill", tmp_path, "Assignee: $PERSONA")
    sch._skill_registry = {"test-skill": meta}
    _make_persona(tmp_path, "persona-a")
    job = _skill_job()

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    assert "Assignee: persona-a" in _enqueue_kw["prompt"]


def test_skill_action_arguments_empty_when_no_argv(tmp_path: Path) -> None:
    """AC2: expand $ARGUMENTS to empty when argv is omitted."""
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[], repo_root=tmp_path)
    meta = _make_skill_meta_with_body("test-skill", tmp_path, "Argument: [$ARGUMENTS]")
    sch._skill_registry = {"test-skill": meta}
    _make_persona(tmp_path, "persona-a")
    job = _skill_job()

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    assert "Argument: []" in _enqueue_kw["prompt"]


def test_skill_action_model_from_skill_meta(tmp_path: Path) -> None:
    """AC4: skill.meta.model takes priority over action_args.model."""
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[], repo_root=tmp_path)
    meta = _make_skill_meta_with_body("test-skill", tmp_path, "", model="sonnet")
    sch._skill_registry = {"test-skill": meta}
    _make_persona(tmp_path, "persona-a")
    job = _skill_job(action_args={"skill": "test-skill", "persona": "persona-a", "model": "opus"})

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    assert _enqueue_kw["model"] == "sonnet"


def test_skill_action_model_action_args_when_skill_meta_none(tmp_path: Path) -> None:
    """AC4: fall back to action_args.model when skill.meta.model is None."""
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[], repo_root=tmp_path)
    meta = _make_skill_meta_with_body("test-skill", tmp_path, "", model=None)
    sch._skill_registry = {"test-skill": meta}
    _make_persona(tmp_path, "persona-a")
    job = _skill_job(action_args={"skill": "test-skill", "persona": "persona-a", "model": "opus"})

    _capt, _fake = _enqueue_side_effect((True, ""))
    with patch(_RUN_JOB, side_effect=_fake):
        sch.execute_action(job)

    _enqueue_kw = _capt[-1]
    assert _enqueue_kw["model"] == "opus"
_RUN_JOB_DAG = "mltgnt.bridges.ghdag_bridge.enqueue_dag"


def test_fanout_no_block_returns_initial_result(tmp_path: Path) -> None:
    """AC-4: enable_fanout=true But ghdag_fanout No block → enqueue_and_wait You can check the result as it is."""
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a", engine="claude", model="claude-sonnet-4-6")
    job = _skill_job(action_args={
        "skill": "test-skill",
        "persona": "persona-a",
        "enable_fanout": True,
    })

    with patch(_RUN_JOB, return_value=(Outcome.ok("fanout Normal response without"), None)), \
         patch(_RUN_JOB_DAG) as mock_dag:
        ok, msg = _tuple_result(sch.execute_action(job))

    assert ok is True
    assert msg == "fanout Normal response without"
    mock_dag.assert_not_called()


def test_execute_action_declaration_context_reaches_declaration_input(
    tmp_path: Path,
) -> None:
    """AC-1: PersonaScheduler declaration_context supplies keys for declaration needs."""
    skill_name = "note-skill"
    skill_dir = tmp_path / "skills" / skill_name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        "---\n"
        f"name: {skill_name}\n"
        "description: test skill\n"
        "---\n\nbody",
        encoding="utf-8",
    )
    meta = SkillMeta(
        name=skill_name,
        description="test skill",
        argument_hint="",
        model=None,
        path=skill_file,
        declarations=[
            Declaration(
                name="NOTE",
                run=("true",),
                payload="none",
                needs=("note_path",),
            )
        ],
    )

    def decl_ctx(_job: ScheduleJob, _at) -> dict:
        return {"note_path": "notes/today.md"}

    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[],
        repo_root=tmp_path,
        declaration_context=decl_ctx,
    )
    sch._skill_registry = {skill_name: meta}
    _make_persona(tmp_path, "persona-a")
    job = _skill_job(
        action_args={"skill": skill_name, "persona": "persona-a"},
    )

    calls: list[dict] = []

    def fake_enqueue(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        return Outcome.ok("NOTE\n"), None

    decl_calls: list[str] = []

    def fake_decl_enqueue(command, *args, **kwargs):
        decl_calls.append(command)
        return True, '{"text": ""}'

    with (
        patch(_RUN_JOB, side_effect=fake_enqueue),
        patch(
            "mltgnt.bridges.ghdag_bridge.enqueue_and_wait",
            side_effect=fake_decl_enqueue,
        ),
    ):
        ok, _msg = _tuple_result(sch.execute_action(job))

    assert ok is True
    assert len(calls) == 1
    assert decl_calls
    cmd = decl_calls[0]
    input_path = Path(shlex.split(cmd)[-1])
    data = json.loads(input_path.read_text(encoding="utf-8"))
    assert data["context"]["note_path"] == "notes/today.md"


def test_fanout_disabled_does_not_call_enqueue_dag(tmp_path: Path) -> None:
    """AC-4: enable_fanout=false In the job enqueue_dag not called."""
    sch, _ = _make_skill_scheduler(tmp_path)
    _make_persona(tmp_path, "persona-a", engine="claude", model="claude-sonnet-4-6")
    job = _skill_job(action_args={
        "skill": "test-skill",
        "persona": "persona-a",
    })

    from tests.scheduler.actions.skill_helpers import _FANOUT_RESPONSE

    with patch(_RUN_JOB, return_value=(Outcome.ok(_FANOUT_RESPONSE), None)), \
         patch(_RUN_JOB_DAG) as mock_dag:
        ok, msg = _tuple_result(sch.execute_action(job))

    assert ok is True
    mock_dag.assert_not_called()


def _audit_skill_results(audit_path: Path) -> list[dict]:
    if not audit_path.is_file():
        return []
    out: list[dict] = []
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("event_type") == "skill_result":
            out.append(rec)
    return out


def _make_script_skill_meta(
    tmp_path: Path, name: str, status_markers: list[str]
) -> SkillMeta:
    import sys

    from mltgnt.skill.models import ProducesSpec

    skill_dir = tmp_path / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    script = skill_dir / "run.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        "---\n"
        f"name: {name}\n"
        "description: script\n"
        "skill_io: v1\n"
        "produces:\n"
        "  status_markers:\n"
        f"    - {status_markers[0]}\n"
        "run:\n"
        f"  - {sys.executable}\n"
        "  - run.py\n"
        "---\n\n",
        encoding="utf-8",
    )
    return SkillMeta(
        name=name,
        description="script",
        argument_hint="",
        model=None,
        path=skill_file,
        skill_io="v1",
        produces=ProducesSpec(status_markers=list(status_markers)),
        run=(sys.executable, "run.py"),
    )


def test_script_skill_warns_when_status_line_missing(tmp_path: Path) -> None:
    """Issue #9681 AC6."""
    sch, _ = _make_skill_scheduler(tmp_path, "script-skill")
    meta = _make_script_skill_meta(tmp_path, "script-skill", ["ACCEPTED"])
    sch._skill_registry = {"script-skill": meta}
    job = _skill_job(action_args={"skill": "script-skill"})
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    with patch(_RUN_JOB, return_value=(Outcome.ok("report body"), None)):
        ok, msg = _tuple_result(sch.execute_action(job))
    assert ok is True
    assert msg == "report body"
    recs = _audit_skill_results(audit_path)
    assert len(recs) == 1
    assert "status_warning: P3: status line missing" in recs[0]["diagnostics"]


def test_script_skill_warns_on_unknown_pipeline_status(tmp_path: Path) -> None:
    """Issue #9681 AC14."""
    sch, _ = _make_skill_scheduler(tmp_path, "script-skill")
    meta = _make_script_skill_meta(tmp_path, "script-skill", ["ACCEPTED"])
    sch._skill_registry = {"script-skill": meta}
    job = _skill_job(action_args={"skill": "script-skill"})
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    with patch(_RUN_JOB, return_value=(Outcome.ok("report body\nPIPELINE_STATUS: FOO"), None)):
        ok, msg = _tuple_result(sch.execute_action(job))
    assert ok is True
    recs = _audit_skill_results(audit_path)
    assert any(
        "status_warning: P4: unknown status FOO" in d for d in recs[-1]["diagnostics"]
    )


def test_enable_pipeline_warns_when_final_step_lacks_status_line(
    tmp_path: Path,
) -> None:
    """Issue #9681 AC15."""
    from unittest.mock import AsyncMock

    from mltgnt.skill.models import SkillMatchResult

    sch, meta = _make_skill_scheduler(tmp_path)
    from tests.scheduler.actions.skill_helpers import _make_skill_meta

    meta = _make_skill_meta("test-skill", tmp_path, status_markers=["ACCEPTED"])
    sch._skill_registry = {"test-skill": meta}
    _make_persona(tmp_path, "persona-a")
    job = _skill_job(
        action_args={
            "skill": "test-skill",
            "persona": "persona-a",
            "enable_pipeline": True,
            "argv": ["x"],
        }
    )
    match_results = [
        SkillMatchResult(
            decisive=meta,
            candidates=[meta],
            rationale="slash:test-skill",
            arguments="x",
        )
    ]
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    with (
        patch(
            "mltgnt.skill.matcher.match_pipeline",
            new_callable=AsyncMock,
            return_value=match_results,
        ),
        patch(_RUN_JOB_DAG, return_value=[(True, "report body")]),
    ):
        ok, msg = _tuple_result(sch.execute_action(job))
    assert ok is True
    recs = _audit_skill_results(audit_path)
    assert any(
        "status_warning: P3: status line missing" in d for d in recs[-1]["diagnostics"]
    )


def test_llm_skill_accepts_pipeline_status_rejected_without_repair(
    tmp_path: Path,
) -> None:
    """Issue #9681 AC7."""
    from tests.scheduler.actions.skill_helpers import _make_skill_meta

    sch, _ = _make_skill_scheduler(tmp_path)
    meta = _make_skill_meta("test-skill", tmp_path, status_markers=["ACCEPTED"])
    sch._skill_registry = {"test-skill": meta}
    _make_persona(tmp_path, "persona-a")
    job = _skill_job(
        action_args={
            "skill": "test-skill",
            "persona": "persona-a",
            "enforce_status_markers": True,
        }
    )
    calls: list[dict] = []

    def fake_enqueue(**kwargs):
        calls.append(kwargs)
        return Outcome.ok("PIPELINE_STATUS: REJECTED"), None

    with patch(_RUN_JOB, side_effect=fake_enqueue):
        ok, msg = _tuple_result(sch.execute_action(job))
    assert ok is True
    assert len(calls) == 1


def test_run_skill_action_keeps_status_line_in_return_message(
    tmp_path: Path,
) -> None:
    """Issue #9681 AC8."""
    from mltgnt.scheduler.actions.skill import run_skill_action
    from tests.scheduler.actions.skill_helpers import (
        _ENQUEUE,
        _make_persona,
        _make_skill_meta,
        _skill_job,
    )

    meta = _make_skill_meta("test-skill", tmp_path, status_markers=["ACCEPTED"])
    persona_dir = _make_persona(tmp_path, "persona-a")
    job = _skill_job()
    with patch(_ENQUEUE, return_value=(True, "report body\nACCEPTED")):
        ok, msg = run_skill_action(
            job,
            persona_dir=persona_dir,
            skill_registry={"test-skill": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert ok is True
    assert msg == "report body\nACCEPTED"

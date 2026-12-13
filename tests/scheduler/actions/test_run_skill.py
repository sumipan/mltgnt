"""Tests for run_skill (Issue #9705)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.scheduler.actions.skill import run_skill
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.declarations import DeclarationResult
from mltgnt.skill.models import Declaration, ProducesSpec, SkillMeta
from mltgnt.skill.outcome import Outcome

_RUN = "mltgnt.bridges.ghdag_bridge.run_job_with_reply"


def _job(**args) -> ScheduleJob:
    base = {
        "id": "j1",
        "mode": "scheduled",
        "action": "skill",
        "notify": "silent",
        "every_day_at": "09:00",
        "action_args": {"skill": "demo", "persona": "p"},
    }
    base["action_args"].update(args.get("action_args", {}))
    if "action_args" in args:
        del args["action_args"]
    base.update(args)
    return ScheduleJob.from_dict(base)


def _meta(
    tmp_path: Path,
    *,
    name: str = "demo",
    markers: list[str] | None = None,
    declarations: list[Declaration] | None = None,
) -> SkillMeta:
    skill_dir = tmp_path / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_md = skill_dir / "SKILL.md"
    markers_yaml = ""
    if markers:
        joined = ", ".join(json.dumps(m) for m in markers)
        markers_yaml = f"produces:\n  status_markers: [{joined}]\n"
    skill_md.write_text(
        f"---\nname: {name}\ndescription: d\n{markers_yaml}---\n\nbody",
        encoding="utf-8",
    )
    return SkillMeta(
        name=name,
        description="d",
        argument_hint="",
        model=None,
        path=skill_md,
        produces=ProducesSpec(status_markers=markers or ["ACCEPTED"]),
        declarations=declarations or [],
    )


def _persona(tmp_path: Path) -> Path:
    persona_dir = tmp_path / "agents"
    persona_dir.mkdir(exist_ok=True)
    (persona_dir / "p.md").write_text(
        "---\npersona:\n  name: p\nops:\n  engine: claude\n  model: m\n---\n\nP",
        encoding="utf-8",
    )
    return persona_dir


def _ok(body: str):
    return lambda **kwargs: (Outcome.ok(body), None)


def test_pipeline_status_accepted(tmp_path: Path) -> None:
    """Issue #9705 AC8."""
    meta = _meta(tmp_path)
    with patch(_RUN, side_effect=_ok("body\nPIPELINE_STATUS: ACCEPTED")):
        outcome = run_skill(
            _job(),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome == Outcome.ok("body", status="ACCEPTED")


def test_already_applied_keeps_body(tmp_path: Path) -> None:
    """Issue #9705 AC9."""
    meta = _meta(tmp_path)
    with patch(
        _RUN,
        side_effect=_ok("nothing to do\nPIPELINE_STATUS: ALREADY_APPLIED"),
    ):
        outcome = run_skill(
            _job(),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome.body == "nothing to do"
    assert outcome.status == "ALREADY_APPLIED"


def test_invalid_state_fails(tmp_path: Path) -> None:
    """Issue #9705 AC10."""
    meta = _meta(tmp_path)
    with patch(_RUN, side_effect=_ok("PIPELINE_STATUS: INVALID_STATE")):
        outcome = run_skill(
            _job(),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome.outcome == "failed"
    assert outcome.code == "INVALID_STATE"


def test_contract_violation_after_repair(tmp_path: Path) -> None:
    """Issue #9705 AC11."""
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    calls = {"n": 0}

    def _side(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return Outcome.ok("no marker"), None
        return Outcome.ok("still no marker"), None

    with patch(_RUN, side_effect=_side):
        outcome = run_skill(
            _job(),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome.outcome == "failed"
    assert outcome.code == "CONTRACT_VIOLATION"
    assert "P3: status line missing" in outcome.detail


def test_note_marker_declaration_not_repaired(tmp_path: Path) -> None:
    """Issue #9705 AC12."""
    meta = _meta(
        tmp_path,
        markers=["NOTE:"],
        declarations=[
            Declaration(name="NOTE", run=(), payload="text"),
        ],
    )
    with patch(_RUN, side_effect=_ok("NOTE: x")):
        outcome = run_skill(
            _job(action_args={"skill": "demo", "persona": "p"}),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome.outcome == "ok"


def test_runless_declaration_from_handler_text(tmp_path: Path) -> None:
    """Issue #9705 AC13."""
    meta = _meta(
        tmp_path,
        markers=["ACCEPTED"],
        declarations=[
            Declaration(name="WORK", run=("true",), payload="none"),
            Declaration(name="SUMMARY", run=(), payload="text"),
        ],
    )

    def _side(**kwargs):
        return Outcome.ok("body\nPIPELINE_STATUS: ACCEPTED\nWORK:\n"), None

    def _fake_run_declaration(line, **kwargs):
        assert line.declaration.name == "WORK"
        return DeclarationResult(status="done", text="SUMMARY: x")

    with (
        patch(_RUN, side_effect=_side),
        patch(
            "mltgnt.skill.declarations.run_declaration",
            side_effect=_fake_run_declaration,
        ),
    ):
        outcome = run_skill(
            _job(action_args={"skill": "demo", "persona": "p"}),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
            declaration_context=lambda _j, _t: {},
        )
    assert outcome.outcome == "ok"
    assert "SUMMARY" not in outcome.body
    names = {d.declaration.name for d in outcome.declarations}
    assert "SUMMARY" in names


def test_order_pipeline_status_hint_appended(tmp_path: Path) -> None:
    """Issue #9705 AC14."""
    meta_plain = _meta(tmp_path, markers=["ACCEPTED", "REJECTED"])
    meta_prefix = _meta(tmp_path, name="demo2", markers=["ACCEPTED", "REJECTED:"])
    captured: list[str] = []

    def _capture(**kwargs):
        captured.append(kwargs["prompt"])
        return Outcome.ok("body\nPIPELINE_STATUS: ACCEPTED"), None

    with patch(_RUN, side_effect=_capture):
        run_skill(
            _job(),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta_plain},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    from mltgnt.scheduler.actions.skill import PIPELINE_STATUS_PLAIN_TOKEN_HINT

    assert PIPELINE_STATUS_PLAIN_TOKEN_HINT in captured[0]

    captured.clear()
    with patch(_RUN, side_effect=_capture):
        run_skill(
            _job(action_args={"skill": "demo2", "persona": "p"}),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo2": meta_prefix},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert "## Pipeline status" not in captured[0]


def test_script_skill_strips_status_line(tmp_path: Path) -> None:
    """Script-only skills keep the scheduler's status-line split."""
    import dataclasses

    meta = dataclasses.replace(_meta(tmp_path, markers=["DONE"]), run=("true",))
    with patch(
        _RUN,
        side_effect=lambda *a, **k: (Outcome.ok("report\nPIPELINE_STATUS: DONE"), None),
    ):
        outcome = run_skill(
            _job(),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome == Outcome.ok("report", status="DONE")


def test_llm_skill_pipeline_skipped_without_contract_violation_audit(
    tmp_path: Path,
) -> None:
    """Issue #9708 AC2."""
    (tmp_path / "jobs").mkdir()
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    run_calls: list[int] = []

    def _side(**kwargs):
        run_calls.append(1)
        return Outcome.ok("body\nPIPELINE_STATUS: SKIPPED"), None

    with patch(_RUN, side_effect=_side):
        outcome = run_skill(
            _job(),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome == Outcome.skipped("SKIPPED")
    assert len(run_calls) == 1
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    if audit_path.is_file():
        assert "contract_violation" not in audit_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("status_word", ["ALREADY_APPLIED", "REJECTED"])
def test_script_skill_reserved_word_keeps_body(
    tmp_path: Path, status_word: str
) -> None:
    """Issue #9785 AC2."""
    import dataclasses

    meta = dataclasses.replace(_meta(tmp_path, markers=[status_word]), run=("true",))
    body = f"reason\nPIPELINE_STATUS: {status_word}"
    with patch(_RUN, side_effect=lambda *a, **k: (Outcome.ok(body), None)):
        outcome = run_skill(
            _job(action_args={"skill": "demo"}),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome == Outcome.ok("reason", status=status_word)


def test_script_skill_invalid_state_fails(tmp_path: Path) -> None:
    """Issue #9785 AC1."""
    import dataclasses

    meta = dataclasses.replace(_meta(tmp_path, markers=["ACCEPTED"]), run=("true",))
    with patch(
        _RUN,
        side_effect=lambda *a, **k: (
            Outcome.ok("body\nPIPELINE_STATUS: INVALID_STATE"),
            None,
        ),
    ):
        outcome = run_skill(
            _job(action_args={"skill": "demo"}),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome == Outcome.failed("INVALID_STATE", "body")


def test_script_skill_returns_runless_declaration(tmp_path: Path) -> None:
    """Issue #9785 AC3."""
    import dataclasses

    meta = dataclasses.replace(
        _meta(
            tmp_path,
            markers=["ACCEPTED"],
            declarations=[Declaration(name="NOTE", run=(), payload="text")],
        ),
        run=("true",),
    )
    msg = "body\nNOTE: y\nPIPELINE_STATUS: ACCEPTED"
    with patch(_RUN, side_effect=lambda *a, **k: (Outcome.ok(msg), None)):
        outcome = run_skill(
            _job(action_args={"skill": "demo"}),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome.body == "body"
    assert outcome.status == "ACCEPTED"
    assert len(outcome.declarations) == 1
    assert outcome.declarations[0].declaration.name == "NOTE"
    assert outcome.declarations[0].payload == "y"


def test_script_skill_runs_declaration_handler(tmp_path: Path) -> None:
    """Issue #9785 AC4."""
    import dataclasses

    meta = dataclasses.replace(
        _meta(
            tmp_path,
            markers=["ACCEPTED"],
            declarations=[Declaration(name="WORK", run=("true",), payload="none")],
        ),
        run=("true",),
    )
    msg = "body\nWORK:\nPIPELINE_STATUS: ACCEPTED"
    contexts: list[dict] = []

    def _fake_run_declaration(line, *, context, **kwargs):
        contexts.append(dict(context))
        return DeclarationResult(status="done", text="handled")

    with (
        patch(_RUN, side_effect=lambda *a, **k: (Outcome.ok(msg), None)),
        patch(
            "mltgnt.skill.declarations.run_declaration",
            side_effect=_fake_run_declaration,
        ),
    ):
        outcome = run_skill(
            _job(action_args={"skill": "demo"}),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
            declaration_context=lambda _j, _t: {"host_key": "v"},
        )
    assert outcome == Outcome.ok("body\n\nhandled", status="ACCEPTED")
    assert contexts
    assert contexts[0]["job_id"] == "j1"
    assert contexts[0]["host_key"] == "v"


def test_script_skill_not_started_when_declaration_context_fails(
    tmp_path: Path,
) -> None:
    """Issue #9785 AC5."""
    import dataclasses

    meta = dataclasses.replace(
        _meta(
            tmp_path,
            declarations=[Declaration(name="NOTE", run=(), payload="text")],
        ),
        run=("true",),
    )
    run_calls: list[int] = []

    def _boom(_j, _t):
        raise RuntimeError("host broke")

    def _should_not_run(**kwargs):
        run_calls.append(1)
        return Outcome.ok(""), None

    with patch(_RUN, side_effect=_should_not_run):
        outcome = run_skill(
            _job(action_args={"skill": "demo"}),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
            declaration_context=_boom,
        )
    assert outcome.outcome == "failed"
    assert outcome.code == "USAGE_ERROR"
    assert run_calls == []


def test_script_skill_declaration_after_status_line_is_not_a_violation(
    tmp_path: Path,
) -> None:
    """Issue #9785 AC6."""
    import dataclasses

    (tmp_path / "jobs").mkdir()
    meta = dataclasses.replace(
        _meta(
            tmp_path,
            markers=["ACCEPTED"],
            declarations=[Declaration(name="NOTE", run=(), payload="text")],
        ),
        run=("true",),
    )
    msg = "body\nPIPELINE_STATUS: ACCEPTED\nNOTE: y"
    with patch(_RUN, side_effect=lambda *a, **k: (Outcome.ok(msg), None)):
        outcome = run_skill(
            _job(action_args={"skill": "demo"}),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome.status == "ACCEPTED"
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    if audit_path.is_file():
        assert "status_warning" not in audit_path.read_text(encoding="utf-8")


def test_pipeline_output_returns_status_and_declarations(tmp_path: Path) -> None:
    """Issue #9785 AC7."""
    meta = _meta(
        tmp_path,
        markers=["ACCEPTED"],
        declarations=[Declaration(name="NOTE", run=(), payload="text")],
    )
    pipe_msg = "body\nNOTE: y\nPIPELINE_STATUS: ACCEPTED"

    with patch(
        "mltgnt.scheduler.actions.skill._run_pipeline_action",
        return_value=(True, pipe_msg),
    ):
        outcome = run_skill(
            _job(action_args={"skill": "demo", "persona": "p", "enable_pipeline": True}),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome.body == "body"
    assert outcome.status == "ACCEPTED"
    assert len(outcome.declarations) == 1
    assert outcome.declarations[0].declaration.name == "NOTE"


def test_script_skill_pipeline_skipped_without_status_warning_audit(
    tmp_path: Path,
) -> None:
    """Issue #9708 AC3."""
    import dataclasses

    meta = dataclasses.replace(_meta(tmp_path, markers=["DONE"]), run=("true",))
    with patch(
        _RUN,
        side_effect=lambda *a, **k: (Outcome.ok("PIPELINE_STATUS: SKIPPED"), None),
    ):
        outcome = run_skill(
            _job(action_args={"skill": "demo"}),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome == Outcome.skipped("SKIPPED")
    audit_path = tmp_path / "jobs" / "audit.jsonl"
    if audit_path.is_file():
        assert "status_warning" not in audit_path.read_text(encoding="utf-8")

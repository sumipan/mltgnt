"""Tests for run_skill (Issue #9705)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.scheduler.actions.skill import run_skill
from mltgnt.scheduler.models import ScheduleJob
from tests.ghdag_bridge_helpers import _WAIT, _task_result
from mltgnt.skill.declarations import DeclarationResult
from mltgnt.skill.models import Declaration, ProducesSpec, SkillMeta
from mltgnt.skill.outcome import Outcome

_RUN = "mltgnt.bridges.ghdag_bridge.run_job_with_reply"


def _latest_order_body(jobs_dir: Path) -> str:
    orders = sorted(jobs_dir.glob("*-order-*.md"), key=lambda p: p.stat().st_mtime)
    assert orders, "expected a written order file"
    return orders[-1].read_text(encoding="utf-8")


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


def test_only_skill_body_is_substituted(tmp_path: Path) -> None:
    """Issue #9901 AC3: only the skill body gets ``$ARGUMENTS`` substitution."""
    import dataclasses
    from types import SimpleNamespace

    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        "---\nname: demo\ndescription: d\n---\n\ndo $ARGUMENTS",
        encoding="utf-8",
    )
    meta = SkillMeta(
        name="demo",
        description="d",
        argument_hint="",
        model=None,
        path=skill_md,
        produces=ProducesSpec(status_markers=["ACCEPTED"]),
    )
    meta = dataclasses.replace(meta, produces=None)
    (tmp_path / "jobs").mkdir()
    jobs_dir = tmp_path / "jobs"
    (jobs_dir / "done").mkdir()

    with (
        patch(
            "mltgnt.skill.context.build_extra_context",
            return_value=SimpleNamespace(
                text="price $ts", knowledge_paragraphs=0, memory_bytes=0
            ),
        ),
        patch(_WAIT, return_value=_task_result("ok\nPIPELINE_STATUS: ACCEPTED")),
    ):
        outcome = run_skill(
            _job(
                action_args={
                    "skill": "demo",
                    "persona": "p",
                    "argv": ["x"],
                    "enforce_status_markers": False,
                }
            ),
            persona_dir=_persona(tmp_path),
            skill_registry={"demo": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )

    assert outcome.outcome == "ok"
    order = _latest_order_body(jobs_dir)
    assert "do x" in order
    assert "price $ts" in order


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
    """Issue #9705 AC14 / AC9: one ``## Pipeline status`` section listing both words."""
    meta_plain = _meta(tmp_path, markers=["ACCEPTED", "REJECTED"])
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
    from mltgnt.skill.signals import (
        PIPELINE_STATUS_PLAIN_TOKEN_HINT,
        format_status_line,
        status_line_instruction,
    )

    instruction = status_line_instruction(["ACCEPTED", "REJECTED"], [])
    assert captured[0].endswith(instruction)
    assert PIPELINE_STATUS_PLAIN_TOKEN_HINT in captured[0]
    from mltgnt.skill.signals import split_status_lines

    template = next(
        line for line in instruction.splitlines() if line.endswith(": <value>")
    )
    status_line = template.replace("<value>", "ACCEPTED")
    assert status_line == format_status_line("ACCEPTED")
    assert (
        split_status_lines(f"ignored\n{status_line}", ["ACCEPTED"]).status == "ACCEPTED"
    )
    assert captured[0].count("## Pipeline status") == 1
    assert "- ACCEPTED" in captured[0]
    assert "- REJECTED" in captured[0]


def test_order_hint_not_excluded_by_marker_shape(tmp_path: Path) -> None:
    """The hint no longer skips skills whose markers are not name-shaped."""
    from mltgnt.scheduler.actions.skill import _append_pipeline_status_order_hint

    meta = _meta(tmp_path, markers=["ACCEPTED", "REJECTED:"])
    out = _append_pipeline_status_order_hint("prompt", meta)
    assert out.count("## Pipeline status") == 1
    assert "- REJECTED:" in out


def test_order_hint_absent_without_markers_and_for_script_skills(tmp_path: Path) -> None:
    import dataclasses

    from mltgnt.scheduler.actions.skill import _append_pipeline_status_order_hint

    no_markers = dataclasses.replace(_meta(tmp_path), produces=None)
    assert _append_pipeline_status_order_hint("prompt", no_markers) == "prompt"
    script = dataclasses.replace(_meta(tmp_path), run=("true",))
    assert _append_pipeline_status_order_hint("prompt", script) == "prompt"


def test_hint_text_has_no_colon_marker_guidance() -> None:
    from mltgnt.skill.signals import PIPELINE_STATUS_PLAIN_TOKEN_HINT

    assert "ends with ':'" not in PIPELINE_STATUS_PLAIN_TOKEN_HINT
    assert "colon" not in PIPELINE_STATUS_PLAIN_TOKEN_HINT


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
        return_value=Outcome.ok(pipe_msg),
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


def _script_meta(tmp_path: Path, **kwargs) -> SkillMeta:
    import dataclasses

    return dataclasses.replace(_meta(tmp_path, **kwargs), run=("true",))


def _run(tmp_path: Path, meta: SkillMeta, **action_args):
    return run_skill(
        _job(action_args={"skill": "demo", "persona": "p", **action_args}),
        persona_dir=_persona(tmp_path),
        skill_registry={"demo": meta},
        default_tz="Asia/Tokyo",
        repo_root=tmp_path,
    )


def test_script_skill_without_status_line_is_contract_violation(
    tmp_path: Path,
) -> None:
    """AC5: P3 fails script-only skills without any repair attempt."""
    meta = _script_meta(tmp_path, markers=["ACCEPTED"])
    calls: list[dict] = []

    def _side(*a, **k):
        calls.append(k)
        return Outcome.ok("report without status"), None

    with patch(_RUN, side_effect=_side):
        outcome = _run(tmp_path, meta)
    assert outcome.outcome == "failed"
    assert outcome.code == "CONTRACT_VIOLATION"
    assert "P3: status line missing" in outcome.detail
    assert outcome.detail.startswith("report without status")
    assert len(calls) == 1


def test_script_skill_unknown_status_is_contract_violation(tmp_path: Path) -> None:
    meta = _script_meta(tmp_path, markers=["ACCEPTED"])
    with patch(
        _RUN,
        side_effect=lambda *a, **k: (Outcome.ok("x\nPIPELINE_STATUS: FOO"), None),
    ):
        outcome = _run(tmp_path, meta)
    assert outcome.code == "CONTRACT_VIOLATION"
    assert "P4: unknown status FOO" in outcome.detail


def test_contract_violation_detail_keeps_output_tail_only(tmp_path: Path) -> None:
    meta = _script_meta(tmp_path, markers=["ACCEPTED"])
    out = "A" * 3000 + "TAIL"
    with patch(_RUN, side_effect=lambda *a, **k: (Outcome.ok(out), None)):
        outcome = _run(tmp_path, meta)
    first_line, violation = outcome.detail.rsplit("\n", 1)
    assert len(first_line) == 2000
    assert first_line.endswith("TAIL")
    assert violation == "P3: status line missing"


def test_enforce_status_markers_false_disables_p3_p4_on_script_path(
    tmp_path: Path,
) -> None:
    meta = _script_meta(tmp_path, markers=["ACCEPTED"])
    with patch(_RUN, side_effect=lambda *a, **k: (Outcome.ok("report"), None)):
        outcome = _run(tmp_path, meta, enforce_status_markers=False)
    assert outcome == Outcome.ok("report")


def test_enforce_status_markers_false_disables_p3_p4_on_llm_path(
    tmp_path: Path,
) -> None:
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    calls: list[int] = []

    def _side(**kwargs):
        calls.append(1)
        return Outcome.ok("body\nPIPELINE_STATUS: FOO"), None

    with patch(_RUN, side_effect=_side):
        outcome = _run(tmp_path, meta, enforce_status_markers=False)
    assert calls == [1]
    assert outcome == Outcome.ok("body", status="FOO")


def test_llm_unknown_status_twice_is_p4_violation_after_two_runs(
    tmp_path: Path,
) -> None:
    """AC6: the job runs twice; the repaired reply is still unknown."""
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    calls: list[dict] = []

    def _side(**kwargs):
        calls.append(kwargs)
        return Outcome.ok("body\nPIPELINE_STATUS: FOO"), None

    with patch(_RUN, side_effect=_side):
        outcome = _run(tmp_path, meta)
    assert len(calls) == 2
    assert calls[1]["idempotency_key"].endswith(":marker_repair")
    assert calls[1]["permission"] == "text_only"
    assert outcome.outcome == "failed"
    assert outcome.code == "CONTRACT_VIOLATION"
    assert "P4: unknown status FOO" in outcome.detail


def test_llm_declarations_without_status_line_still_violate_p3(
    tmp_path: Path,
) -> None:
    """A declaration line no longer excuses a missing status line."""
    meta = _meta(
        tmp_path,
        markers=["ACCEPTED"],
        declarations=[Declaration(name="NOTE", run=(), payload="text")],
    )
    with patch(_RUN, side_effect=_ok("body\nNOTE: x")):
        outcome = _run(tmp_path, meta)
    assert outcome.code == "CONTRACT_VIOLATION"
    assert "P3: status line missing" in outcome.detail


@pytest.mark.parametrize(
    "repaired",
    ["PIPELINE_STATUS: done", "PIPELINE_STATUS: `DONE` because x"],
)
def test_llm_repair_non_name_status_is_contract_violation(
    tmp_path: Path, repaired: str
) -> None:
    """Issue #9900 AC3."""
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    calls: list[int] = []

    def _side(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            return Outcome.ok("body"), None
        return Outcome.ok(repaired), None

    with patch(_RUN, side_effect=_side):
        outcome = _run(tmp_path, meta)
    assert outcome.outcome == "failed"
    assert outcome.code == "CONTRACT_VIOLATION"
    assert "P4: unknown status" in outcome.detail


def test_llm_repair_supplies_status_word_only(tmp_path: Path) -> None:
    """The repair reply only gives the status word; the body is the first reply's."""
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    prompts: list[str] = []

    def _side(**kwargs):
        prompts.append(kwargs["prompt"])
        if len(prompts) == 1:
            return Outcome.ok("first body\nPIPELINE_STATUS: FOO"), None
        return Outcome.ok("ignored text\nPIPELINE_STATUS: ACCEPTED"), None

    with patch(_RUN, side_effect=_side):
        outcome = _run(tmp_path, meta)
    assert outcome == Outcome.ok("first body", status="ACCEPTED")
    assert "PIPELINE_STATUS_VIOLATION: P4: unknown status FOO" in prompts[1]
    assert "PIPELINE_STATUS_GOT: FOO" in prompts[1]
    assert "<<<REPLY" in prompts[1]


def test_llm_repair_failure_keeps_first_violation(tmp_path: Path) -> None:
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    calls: list[int] = []

    def _side(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            return Outcome.ok("body"), None
        return Outcome.failed("TIMEOUT", "timeout (1s)"), None

    with patch(_RUN, side_effect=_side):
        outcome = _run(tmp_path, meta)
    assert len(calls) == 2
    assert outcome.code == "CONTRACT_VIOLATION"
    assert "P3: status line missing" in outcome.detail


def test_status_text_in_the_middle_stays_in_body(tmp_path: Path) -> None:
    """AC8: only the trailing status line counts; middle text stays in the body."""
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    msg = "intro\nPIPELINE_STATUS: INVALID_STATE\nmore\nPIPELINE_STATUS: ACCEPTED"
    with patch(_RUN, side_effect=_ok(msg)):
        outcome = _run(tmp_path, meta)
    assert outcome.outcome == "ok"
    assert outcome.status == "ACCEPTED"
    assert outcome.body == "intro\nPIPELINE_STATUS: INVALID_STATE\nmore"


def test_script_path_status_text_in_the_middle_stays_in_body(tmp_path: Path) -> None:
    meta = _script_meta(tmp_path, markers=["ACCEPTED"])
    msg = "intro\nPIPELINE_STATUS: INVALID_STATE\nmore\nPIPELINE_STATUS: ACCEPTED"
    with patch(_RUN, side_effect=lambda *a, **k: (Outcome.ok(msg), None)):
        outcome = _run(tmp_path, meta)
    assert outcome.outcome == "ok"
    assert outcome.status == "ACCEPTED"
    assert "PIPELINE_STATUS: INVALID_STATE" in outcome.body


def test_bare_token_status_is_not_read(tmp_path: Path) -> None:
    """A bare `ACCEPTED` last line is not a status line any more (AC7 via run_skill)."""
    meta = _script_meta(tmp_path, markers=["ACCEPTED"])
    with patch(_RUN, side_effect=lambda *a, **k: (Outcome.ok("report\nACCEPTED"), None)):
        outcome = _run(tmp_path, meta)
    assert outcome.code == "CONTRACT_VIOLATION"
    assert "P3: status line missing" in outcome.detail


def test_job_failure_is_returned_unchanged(tmp_path: Path) -> None:
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    failed = Outcome.failed("FAILED_EXIT", "exit 1")
    with patch(_RUN, side_effect=lambda **k: (failed, None)):
        outcome = _run(tmp_path, meta)
    assert outcome == failed


def test_job_duplicate_is_returned_as_skipped(tmp_path: Path) -> None:
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    with patch(_RUN, side_effect=lambda **k: (Outcome.skipped("DUPLICATE"), None)):
        outcome = _run(tmp_path, meta)
    assert outcome == Outcome.skipped("DUPLICATE")


def _audit_records(tmp_path: Path) -> list[dict]:
    audit = tmp_path / "jobs" / "audit.jsonl"
    if not audit.is_file():
        return []
    return [json.loads(ln) for ln in audit.read_text().splitlines() if ln.strip()]


@pytest.mark.parametrize(
    ("reply", "expected_exit"),
    [
        ("body\nPIPELINE_STATUS: ACCEPTED", 0),
        ("body\nPIPELINE_STATUS: ALREADY_APPLIED", 1),
        ("body\nPIPELINE_STATUS: INVALID_STATE", 2),
        ("body\nPIPELINE_STATUS: SKIPPED", 0),
        ("body\nPIPELINE_STATUS: REJECTED", 0),
    ],
)
def test_audit_exit_code_is_decided_from_outcome(
    tmp_path: Path, reply: str, expected_exit: int
) -> None:
    (tmp_path / "jobs").mkdir()
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    with patch(_RUN, side_effect=_ok(reply)):
        _run(tmp_path, meta)
    records = [r for r in _audit_records(tmp_path) if r["event_type"] == "skill_result"]
    assert len(records) == 1
    assert records[0]["exit_code"] == expected_exit


def test_audit_exit_code_for_contract_violation_and_job_failure(
    tmp_path: Path,
) -> None:
    (tmp_path / "jobs").mkdir()
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    with patch(_RUN, side_effect=_ok("no status")):
        _run(tmp_path, meta)
    with patch(_RUN, side_effect=lambda **k: (Outcome.failed("TIMEOUT", "t"), None)):
        _run(tmp_path, meta)
    codes = [
        r["exit_code"]
        for r in _audit_records(tmp_path)
        if r["event_type"] == "skill_result"
    ]
    assert codes == [3, 64]
    first = [r for r in _audit_records(tmp_path) if r["event_type"] == "skill_result"][0]
    assert any(d == "marker_repair=1" for d in first["diagnostics"])
    assert any("contract_violation: P3: status line missing" in d for d in first["diagnostics"])


def test_pipeline_path_contract_violation_has_no_repair(tmp_path: Path) -> None:
    """enable_pipeline: P3 against the job's own skill; no repair run."""
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    with patch(
        "mltgnt.scheduler.actions.skill._run_pipeline_action",
        return_value=Outcome.ok("final output"),
    ), patch(_RUN) as mock_run:
        outcome = _run(tmp_path, meta, enable_pipeline=True)
    assert outcome.code == "CONTRACT_VIOLATION"
    assert "P3: status line missing" in outcome.detail
    mock_run.assert_not_called()


def test_pipeline_path_failure_and_skip_pass_through(tmp_path: Path) -> None:
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    for result in (Outcome.failed("PIPELINE_FAILED", "step failed"), Outcome.skipped("SKIPPED")):
        with patch(
            "mltgnt.scheduler.actions.skill._run_pipeline_action", return_value=result
        ):
            assert _run(tmp_path, meta, enable_pipeline=True) == result


def test_pipeline_path_enforce_false(tmp_path: Path) -> None:
    meta = _meta(tmp_path, markers=["ACCEPTED"])
    with patch(
        "mltgnt.scheduler.actions.skill._run_pipeline_action",
        return_value=Outcome.ok("final output"),
    ):
        outcome = _run(tmp_path, meta, enable_pipeline=True, enforce_status_markers=False)
    assert outcome == Outcome.ok("final output")

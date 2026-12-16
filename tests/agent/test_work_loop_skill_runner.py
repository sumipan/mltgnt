"""Tests for work-loop skill tooling."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import textwrap
from unittest.mock import patch

from mltgnt.agent.work_loop import (
    GhdagSkillRunner,
    WorkLoopConfig,
    make_skill_tool,
    run_skill_contract,
    run_work_loop,
)
from mltgnt.interfaces.types import ChatInput, Message
from mltgnt.skill.models import SkillMeta, SkillRunResult
from mltgnt.persona import load_persona
from mltgnt.skill.outcome import Outcome


def _write_persona(agents_dir: Path, name: str = "persona-a") -> None:
    agents_dir.mkdir(parents=True, exist_ok=True)
    agents_dir.joinpath(f"{name}.md").write_text(
        textwrap.dedent(
            f"""\
            ---
            persona:
              name: {name}
            ops:
              engine: claude
            ---

            ## Basic information

            Work loop test persona.

            ## Values

            Values.

            ## Reaction patterns

            Patterns.

            ## Tone

            Tone.

            ## Output format

            Format.
            """
        ),
        encoding="utf-8",
    )


def test_run_skill_contract() -> None:
    text = run_skill_contract(["a", "b"])
    assert "run_skill" in text
    assert "a" in text and "b" in text
    assert run_skill_contract([]) == ""


def test_make_skill_tool_allowed_and_errors() -> None:
    calls: list[tuple[str, str, str | None]] = []

    def runner(
        skill_name: str,
        arguments: str,
        *,
        parent_correlation_id: str | None,
    ) -> Outcome:
        calls.append((skill_name, arguments, parent_correlation_id))
        return Outcome.ok("body")

    inner_calls: list[tuple[str, dict]] = []

    def inner(tool: str, args: dict) -> str:
        inner_calls.append((tool, args))
        return "inner"

    wrapped = make_skill_tool(
        inner,
        runner,
        allowed=frozenset({"alpha"}),
        parent_correlation_id="parent-1",
    )
    assert wrapped("run_skill", {"skill": "alpha", "arguments": "hi"}) == "body"
    assert calls == [("alpha", "hi", "parent-1")]

    err = wrapped("run_skill", {"skill": "beta"})
    assert err == "[ERROR] skill not allowed: beta"
    assert len(calls) == 1

    assert wrapped("run_skill", {}).startswith("[ERROR]")
    assert wrapped("run_skill", {"skill": 3}).startswith("[ERROR]")
    assert wrapped("other", {"k": 1}) == "inner"
    assert inner_calls == [("other", {"k": 1})]

    calls.clear()

    def fail_runner(
        skill_name: str,
        arguments: str,
        *,
        parent_correlation_id: str | None,
    ) -> Outcome:
        return Outcome.failed("FAILED_EXIT", "boom")

    wrapped2 = make_skill_tool(
        inner,
        fail_runner,
        allowed=frozenset({"alpha"}),
        parent_correlation_id=None,
    )
    # AC11
    assert (
        wrapped2("run_skill", {"skill": "alpha"})
        == "[ERROR] skill alpha failed: FAILED_EXIT: boom"
    )


def test_make_skill_tool_skipped_and_failed_without_detail() -> None:
    def skipped_runner(
        skill_name: str,
        arguments: str,
        *,
        parent_correlation_id: str | None,
    ) -> Outcome:
        return Outcome.skipped("SKIPPED")

    def bare_fail_runner(
        skill_name: str,
        arguments: str,
        *,
        parent_correlation_id: str | None,
    ) -> Outcome:
        return Outcome.failed("TIMEOUT")

    def inner(tool: str, args: dict) -> str:
        return "inner"

    skipped = make_skill_tool(
        inner, skipped_runner, allowed=frozenset({"alpha"}), parent_correlation_id=None
    )
    assert skipped("run_skill", {"skill": "alpha"}) == "skill alpha skipped: SKIPPED"
    bare = make_skill_tool(
        inner, bare_fail_runner, allowed=frozenset({"alpha"}), parent_correlation_id=None
    )
    assert bare("run_skill", {"skill": "alpha"}) == "[ERROR] skill alpha failed: TIMEOUT"


def test_run_work_loop_with_run_skill_integration() -> None:
    responses = iter(
        [
            '{"items": [{"id": "1", "title": "t"}]}',
            '{"tool": "run_skill", "args": {"skill": "nope"}}',
            '{"tool": "finish", "args": {"message": "done", "artifacts": []}}',
        ]
    )

    def llm_call(prompt: str, *, tool_result: str | None = None) -> str | None:
        return next(responses)

    def runner(
        skill_name: str,
        arguments: str,
        *,
        parent_correlation_id: str | None,
    ) -> Outcome:
        return Outcome.ok("unused")

    outcome = run_work_loop(
        "order",
        llm_call=llm_call,
        tools=lambda _t, _a: "never",
        cfg=WorkLoopConfig(tool_skills=("allowed",)),
        skill_runner=runner,
        parent_correlation_id="corr",
    )
    assert outcome.status == "IMPL_DONE"
    assert outcome.message == "done"


def test_ghdag_skill_runner_enqueue(tmp_path: Path) -> None:
    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        "---\nname: demo\ndescription: d\n---\n\nbody",
        encoding="utf-8",
    )
    meta = SkillMeta(name="demo", description="d", argument_hint="", model=None, path=skill_file)
    agents_dir = tmp_path / "agents"
    _write_persona(agents_dir)
    persona = load_persona("persona-a", persona_dir=agents_dir)

    captured: dict[str, Any] = {}

    def fake_enqueue(**kwargs: Any) -> Outcome:
        captured.update(kwargs)
        return Outcome.ok("result-body")

    runner = GhdagSkillRunner(
        {"demo": meta},
        persona,
        engine="cursor",
        model="m1",
        jobs_dir=tmp_path / "jobs",
        exec_done_dir=tmp_path / "jobs" / "done",
        timeout=30.0,
        permission_by_skill={"demo": "allow"},
        enqueue=fake_enqueue,
    )
    outcome = runner("demo", "argv", parent_correlation_id="parent-corr")
    assert outcome == Outcome.ok("result-body")
    run_result = captured["run_result"]
    assert isinstance(run_result, SkillRunResult)
    sys_msg = next(m["content"] for m in run_result.chat_input.messages if m["role"] == "system")
    assert "body" in sys_msg
    assert captured["prompt"] == sys_msg
    assert captured["parent_correlation_id"] == "parent-corr"
    assert captured["persona_name"] == "persona-a"
    assert captured["permission"] == "allow"

    captured.clear()
    runner_no_perm = GhdagSkillRunner(
        {"demo": meta},
        persona,
        engine="cursor",
        model="m1",
        jobs_dir=tmp_path / "jobs",
        exec_done_dir=tmp_path / "jobs" / "done",
        timeout=30.0,
        enqueue=fake_enqueue,
    )
    runner_no_perm("demo", "argv", parent_correlation_id=None)
    assert captured["permission"] is None

    runner2 = GhdagSkillRunner(
        {},
        persona,
        engine="cursor",
        model=None,
        jobs_dir=tmp_path / "jobs",
        exec_done_dir=tmp_path / "jobs" / "done",
        timeout=30.0,
        enqueue=fake_enqueue,
    )
    missing = runner2("missing", "", parent_correlation_id=None)
    assert missing.outcome == "failed"
    assert missing.detail == "skill not found: missing"


def test_default_enqueue_drops_persona_keywords_and_calls_run_job(
    tmp_path: Path,
) -> None:
    """The default enqueue keeps the keyword contract but calls run_job without them."""
    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        "---\nname: demo\ndescription: d\n---\n\nbody",
        encoding="utf-8",
    )
    meta = SkillMeta(name="demo", description="d", argument_hint="", model=None, path=skill_file)
    agents_dir = tmp_path / "agents"
    _write_persona(agents_dir)
    persona = load_persona("persona-a", persona_dir=agents_dir)
    runner = GhdagSkillRunner(
        {"demo": meta},
        persona,
        engine="cursor",
        model=None,
        jobs_dir=tmp_path / "jobs",
        exec_done_dir=tmp_path / "jobs" / "done",
        timeout=30.0,
        persona_dir=tmp_path / "agents",
    )
    with patch(
        "mltgnt.agent.work_loop.run_job", return_value=Outcome.ok("from-run-job")
    ) as mock_run_job:
        outcome = runner("demo", "argv", parent_correlation_id="parent-corr")
    assert outcome == Outcome.ok("from-run-job")
    kwargs = mock_run_job.call_args.kwargs
    assert "run_result" not in kwargs
    assert "persona_name" not in kwargs
    assert "persona_dir" not in kwargs
    assert kwargs["parent_correlation_id"] == "parent-corr"
    assert kwargs["engine"] == "cursor"

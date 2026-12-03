"""Scheduled skill action: post-LLM declaration lines (Issue #8627)."""
from __future__ import annotations

import json
import shlex
from pathlib import Path
from unittest.mock import patch

from mltgnt.scheduler.actions.skill import run_skill_action
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.models import Declaration, SkillMeta

from .skill_helpers import _ENQUEUE, _make_persona, _skill_job


def _meta_with_declarations(
    tmp_path: Path,
    name: str,
    declarations: list[Declaration],
) -> SkillMeta:
    skill_dir = tmp_path / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        "---\n"
        f"name: {name}\n"
        "description: test skill\n"
        "---\n\nbody",
        encoding="utf-8",
    )
    return SkillMeta(
        name=name,
        description="test skill",
        argument_hint="",
        model=None,
        path=skill_file,
        declarations=declarations,
    )


def _run_with_declarations(
    tmp_path: Path,
    meta: SkillMeta,
    *,
    enqueue_returns: list[tuple[bool, str]],
    job: ScheduleJob | None = None,
):
    persona_dir = _make_persona(tmp_path)
    if job is None:
        job = _skill_job(action_args={"skill": meta.name, "persona": "persona-a"})
    calls: list[dict] = []

    def fake_enqueue(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        idx = len(calls) - 1
        if idx < len(enqueue_returns):
            return enqueue_returns[idx]
        return enqueue_returns[-1]

    with patch(_ENQUEUE, side_effect=fake_enqueue):
        with patch("mltgnt.skill.runner.run") as runner_run:
            from mltgnt.interfaces.types import ChatInput, Message
            from mltgnt.skill.models import SkillRunResult

            runner_run.return_value = SkillRunResult(
                chat_input=ChatInput(
                    source="scheduler",
                    session_key=job.id,
                    messages=[Message(role="system", content="sys")],
                    persona_name="persona-a",
                    model="m",
                ),
                expected_markers=[],
                skill_io="legacy",
            )
            ok, msg = run_skill_action(
                job,
                persona_dir=persona_dir,
                skill_registry={meta.name: meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
    return ok, msg, calls


class TestScheduledSkillDeclarations:
  def test_declaration_line_runs_shell_handler_and_is_stripped(
      self, tmp_path: Path
  ) -> None:
      """Issue #8627 AC-1: declaration shell job runs; line stripped from posted text."""
      script = tmp_path / "skills" / "job-skill" / "scripts" / "h.py"
      script.parent.mkdir(parents=True)
      script.write_text("x", encoding="utf-8")
      decl = Declaration(name="STORE", run=("python3", "scripts/h.py"), payload="text")
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      llm_out = "body\nSTORE: hello"
      handler_out = '{"text": "processed"}'
      ok, msg, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(True, llm_out), (True, handler_out)],
      )
      assert ok is True
      assert "STORE:" not in msg
      assert "processed" in msg
      assert len(calls) == 2
      assert calls[1]["args"][1] == "shell"

  def test_declaration_input_file_has_job_context(self, tmp_path: Path) -> None:
      """Issue #8627 AC-2: declaration input JSON carries job_id and fired_at."""
      decl = Declaration(name="CTX", run=("true",), payload="none")
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      ok, _, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(True, "CTX\n"), (True, '{"text": ""}')],
      )
      assert ok is True
      cmd = calls[1]["args"][0]
      input_path = Path(shlex.split(cmd)[-1])
      data = json.loads(input_path.read_text(encoding="utf-8"))
      assert data["context"]["job_id"] == "skill_job"
      assert "T" in data["context"]["fired_at"]

  def test_declaration_failure_fails_job(self, tmp_path: Path) -> None:
      """Issue #8627 AC-3: failed declaration shell job fails the schedule job."""
      decl = Declaration(name="FAIL", run=("false",), payload="none")
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      ok, msg, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(True, "FAIL\n"), (False, "boom")],
      )
      assert ok is False
      assert "FAIL" in msg
      assert "boom" in msg
      assert len(calls) == 2

  def test_unreadable_declaration_keeps_success(self, tmp_path: Path) -> None:
      """Issue #8627 AC-4: unreadable JSON payload does not enqueue; job stays success."""
      decl = Declaration(
          name="JSON_DECL",
          run=("true",),
          payload="json",
      )
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      ok, msg, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(True, "JSON_DECL: not-json\n")],
      )
      assert ok is True
      assert "unreadable payload" in msg
      assert len(calls) == 1

  def test_unknown_needs_fails_before_llm(self, tmp_path: Path) -> None:
      """Issue #8627 AC-5: missing declaration needs rejects before LLM enqueue."""
      decl = Declaration(
          name="NEEDS",
          run=("true",),
          payload="none",
          needs=("persona",),
      )
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      ok, msg, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(True, "ok")],
      )
      assert ok is False
      assert "needs unknown context key" in msg
      assert not calls

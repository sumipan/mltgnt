"""Scheduled skill action: post-LLM declaration lines (Issue #8627)."""
from __future__ import annotations

import json
import shlex
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from mltgnt.scheduler.actions.skill import run_skill
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.models import Declaration, SkillMeta
from mltgnt.skill.outcome import Outcome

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
    enqueue_returns: list[tuple[Outcome, None]],
    job: ScheduleJob | None = None,
    declaration_context=None,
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
            outcome = run_skill(
                job,
                persona_dir=persona_dir,
                skill_registry={meta.name: meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
                declaration_context=declaration_context,
            )
    return outcome, calls


def _text(outcome: Outcome) -> str:
    """Body for ok outcomes, failure detail otherwise."""
    return outcome.body if outcome.outcome == "ok" else outcome.detail


def _declaration_input_context(calls: list[dict]) -> dict:
    cmd = calls[1]["args"][0]
    input_path = Path(shlex.split(cmd)[-1])
    data = json.loads(input_path.read_text(encoding="utf-8"))
    return data["context"]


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
      outcome, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok(llm_out), None), (Outcome.ok(handler_out), None)],
      )
      assert outcome.outcome == "ok"
      assert "STORE:" not in _text(outcome)
      assert "processed" in _text(outcome)
      assert len(calls) == 2
      assert calls[1]["args"][1] == "shell"

  def test_declaration_input_file_has_job_context(self, tmp_path: Path) -> None:
      """Issue #8627 AC-2: declaration input JSON carries job_id and fired_at."""
      decl = Declaration(name="CTX", run=("true",), payload="none")
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      outcome, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok("CTX\n"), None), (Outcome.ok('{"text": ""}'), None)],
      )
      assert outcome.outcome == "ok"
      cmd = calls[1]["args"][0]
      input_path = Path(shlex.split(cmd)[-1])
      data = json.loads(input_path.read_text(encoding="utf-8"))
      assert data["context"]["job_id"] == "skill_job"
      assert "T" in data["context"]["fired_at"]

  def test_declaration_failure_fails_job(self, tmp_path: Path) -> None:
      """Issue #8627 AC-3: failed declaration shell job fails the schedule job."""
      decl = Declaration(name="FAIL", run=("false",), payload="none")
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      outcome, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok("FAIL\n"), None), (Outcome.failed("FAILED_EXIT", "boom"), None)],
      )
      assert outcome.outcome == "failed"
      assert "FAIL" in _text(outcome)
      assert "boom" in _text(outcome)
      assert len(calls) == 2

  def test_unreadable_declaration_keeps_success(self, tmp_path: Path) -> None:
      """Issue #8627 AC-4: unreadable JSON payload does not enqueue; job stays success."""
      decl = Declaration(
          name="JSON_DECL",
          run=("true",),
          payload="json",
      )
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      outcome, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok("JSON_DECL: not-json\n"), None)],
      )
      assert outcome.outcome == "ok"
      assert "unreadable payload" in _text(outcome)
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
      outcome, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok("ok"), None)],
      )
      assert outcome.outcome == "failed"
      assert "needs unknown context key" in _text(outcome)
      assert not calls

  def test_declaration_context_overrides_default_keys(self, tmp_path: Path) -> None:
      """AC-2: host declaration_context overrides default job_id and adds keys."""
      decl = Declaration(name="CTX", run=("true",), payload="none")
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])

      def host_ctx(_job: ScheduleJob, _at: datetime) -> dict:
          return {"job_id": "host-id", "extra": "v"}

      outcome, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok("CTX\n"), None), (Outcome.ok('{"text": ""}'), None)],
          declaration_context=host_ctx,
      )
      assert outcome.outcome == "ok"
      ctx = _declaration_input_context(calls)
      assert ctx["job_id"] == "host-id"
      assert ctx["extra"] == "v"

  def test_declaration_context_has_persona_name_from_action_args(
      self, tmp_path: Path
  ) -> None:
      """AC-3: persona_name comes from action_args.persona when no host context."""
      decl = Declaration(name="CTX", run=("true",), payload="none")
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      outcome, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok("CTX\n"), None), (Outcome.ok('{"text": ""}'), None)],
      )
      assert outcome.outcome == "ok"
      ctx = _declaration_input_context(calls)
      assert set(ctx.keys()) == {"job_id", "fired_at", "persona_name"}
      assert ctx["persona_name"] == "persona-a"

  def test_declaration_context_persona_name_falls_back_to_job_persona(
      self, tmp_path: Path
  ) -> None:
      """AC-4: persona_name falls back to job.persona when action_args has no persona."""
      decl = Declaration(name="CTX", run=("true",), payload="none")
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      job = _skill_job(action_args={"skill": meta.name}, persona="persona-b")
      outcome, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok("CTX\n"), None), (Outcome.ok('{"text": ""}'), None)],
          job=job,
      )
      assert outcome.outcome == "ok"
      ctx = _declaration_input_context(calls)
      assert ctx["persona_name"] == "persona-b"

  def test_declaration_context_without_persona_or_host_has_two_keys(
      self, tmp_path: Path
  ) -> None:
      """AC-5: without persona or host context only job_id and fired_at are set."""
      decl = Declaration(name="CTX", run=("true",), payload="none")
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      job = _skill_job(action_args={"skill": meta.name})
      outcome, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok("CTX\n"), None), (Outcome.ok('{"text": ""}'), None)],
          job=job,
      )
      assert outcome.outcome == "ok"
      ctx = _declaration_input_context(calls)
      assert set(ctx.keys()) == {"job_id", "fired_at"}

  def test_declaration_context_exception_fails_job_before_llm(
      self, tmp_path: Path
  ) -> None:
      """AC-6: declaration_context exception fails before LLM enqueue."""

      def boom(_job: ScheduleJob, _at: datetime) -> dict:
          raise RuntimeError("boom\nsecond")

      decl = Declaration(name="CTX", run=("true",), payload="none")
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      outcome, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok("CTX\n"), None)],
          declaration_context=boom,
      )
      assert outcome.outcome == "failed"
      assert "declaration_context failed: boom" in _text(outcome)
      assert "second" not in _text(outcome)
      assert not calls

  def test_declaration_context_non_dict_fails_job_before_llm(
      self, tmp_path: Path
  ) -> None:
      """AC-7: non-dict declaration_context return fails before LLM enqueue."""

      def bad(_job: ScheduleJob, _at: datetime):
          return ["x"]

      decl = Declaration(name="CTX", run=("true",), payload="none")
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      outcome, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok("CTX\n"), None)],
          declaration_context=bad,
      )
      assert outcome.outcome == "failed"
      assert "declaration_context must return dict, got list" in _text(outcome)
      assert not calls

  def test_scheduler_does_not_run_approval_declaration(
      self, tmp_path: Path
  ) -> None:
      """Issue #9312 AC-6: approval declarations are not enqueued on scheduled skill."""
      decl = Declaration(
          name="POST_OUT",
          run=("true",),
          payload="none",
          approval=True,
      )
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      outcome, calls = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok("POST_OUT\n"), None)],
      )
      assert outcome.outcome == "ok"
      assert "POST_OUT: not run (approval required)" in _text(outcome)
      assert len(calls) == 1

  def test_scheduler_writes_needs_approval_audit(self, tmp_path: Path) -> None:
      """Issue #9312 AC-7: skipped approval declaration is recorded in audit.jsonl."""
      decl = Declaration(
          name="POST_OUT",
          run=("true",),
          payload="none",
          approval=True,
      )
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      (tmp_path / "jobs").mkdir(parents=True)
      outcome, _ = _run_with_declarations(
          tmp_path,
          meta,
          enqueue_returns=[(Outcome.ok("POST_OUT\n"), None)],
      )
      assert outcome.outcome == "ok"
      audit_path = tmp_path / "jobs" / "audit.jsonl"
      assert audit_path.is_file()
      lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
      matches = [
          json.loads(line)
          for line in lines
          if json.loads(line).get("event_type") == "declaration_needs_approval"
      ]
      assert len(matches) == 1
      record = matches[0]
      assert record["declaration"] == "POST_OUT"
      assert record["job_id"] == "skill_job"

  def test_keep_approval_lines_leaves_raw_line_for_patrol(
      self, tmp_path: Path
  ) -> None:
      """Issue #9313."""
      from mltgnt.scheduler.actions.skill import _process_run_declarations_outcome
      from mltgnt.skill.declarations import DeclaredLine
      from mltgnt.skill.models import Declaration

      decl_approval = Declaration(
          name="POST_OUT", run=("true",), payload="none", approval=True
      )
      decl_plain = Declaration(name="PLAIN", run=("true",), payload="none")
      meta = _meta_with_declarations(
          tmp_path, "job-skill", [decl_approval, decl_plain]
      )
      job = _skill_job(action_args={"skill": meta.name, "persona": "persona-a"})
      fired_at = datetime(2026, 12, 8, 14, 0)
      context = {"job_id": job.id, "fired_at": fired_at.isoformat()}

      with patch(
          "mltgnt.skill.declarations.run_declaration"
      ) as run_decl:
          from mltgnt.skill.declarations import DeclarationResult

          run_decl.side_effect = [DeclarationResult(status="done", text="plain ran")]
          run_lines = tuple(
              DeclaredLine(
                  skill=meta.name,
                  skill_dir=meta.path.parent,
                  declaration=d,
                  payload="x",
                  raw=f"{d.name}: x",
              )
              for d in (decl_approval, decl_plain)
          )
          outcome = _process_run_declarations_outcome(
              job,
              skill_name=meta.name,
              meta=meta,
              body="body",
              run_lines=run_lines,
              fired_at=fired_at,
              repo_root=tmp_path,
              context=context,
              keep_approval_lines=True,
          )
      assert outcome.outcome == "ok"
      assert "not run (approval required)" not in outcome.body
      assert "plain ran" in outcome.body
      assert [d.declaration.name for d in outcome.declarations] == ["POST_OUT"]
      audit_path = tmp_path / "jobs" / "audit.jsonl"
      assert not audit_path.exists()

  def test_run_approved_declaration_runs_with_approval_and_context(
      self, tmp_path: Path
  ) -> None:
      """Issue #9313."""
      from mltgnt.scheduler.actions.skill import run_approved_declaration
      from mltgnt.skill.declarations import DeclaredLine, DeclarationResult
      from mltgnt.skill.models import Declaration

      decl = Declaration(name="RUN", run=("true",), payload="text", approval=True)
      meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
      line = DeclaredLine(
          skill=meta.name,
          skill_dir=meta.path.parent,
          declaration=decl,
          payload="payload",
          raw="RUN: payload",
      )
      job = _skill_job(action_args={"skill": meta.name, "persona": "persona-a"})
      captured: dict = {}

      def fake_run(line, **kwargs):
          captured.update(kwargs)
          return DeclarationResult(status="done", text="ok")

      with patch(
          "mltgnt.skill.declarations.run_declaration", side_effect=fake_run
      ):
          result = run_approved_declaration(
              job,
              line,
              idempotency_key="patrol:patrol:approval:post-1",
              repo_root=tmp_path,
              default_tz="Asia/Tokyo",
          )
      assert result.status == "done"
      assert captured["approved"] is True
      assert captured["idempotency_key"] == "patrol:patrol:approval:post-1"
      assert captured["context"]["job_id"] == job.id
      assert captured["context"]["job_id"] == "skill_job"


def test_run_skill_returns_runless_declaration_as_declaration(
    tmp_path: Path,
) -> None:
    """Issue #9705 AC22."""
    decl = Declaration(name="LATER", run=(), payload="text")
    meta = _meta_with_declarations(tmp_path, "job-skill", [decl])
    outcome, calls = _run_with_declarations(
        tmp_path,
        meta,
        enqueue_returns=[(Outcome.ok("body\nLATER: note"), None)],
    )
    assert outcome.outcome == "ok"
    assert outcome.body.strip() == "body"
    assert [d.declaration.name for d in outcome.declarations] == ["LATER"]
    assert len(calls) == 1

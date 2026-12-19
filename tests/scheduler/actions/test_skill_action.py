"""Unit tests for run_skill (Issue #2076, ported to Outcome in #9719)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.skill.models import ExitStatus
from mltgnt.skill.outcome import Outcome

from .skill_helpers import _run_skill

class TestExitStatus:
    def test_constants(self) -> None:
        assert ExitStatus.SUCCESS == 0
        assert ExitStatus.ALREADY_APPLIED == 1
        assert ExitStatus.INVALID_STATE == 2
        assert ExitStatus.CONTRACT_VIOLATION == 3
        assert ExitStatus.USAGE_ERROR == 64


class TestFanoutPrompt:
    def test_fanout_prompt_uses_reply_block(self, tmp_path: Path) -> None:
        """Issue #7554 AC2: fan-out suffix uses ghdag reply block, not ghdag_fanout."""
        from unittest.mock import patch

        from mltgnt.scheduler.actions.skill import run_skill
        from mltgnt.scheduler.models import ScheduleJob

        from .skill_helpers import _ENQUEUE, _make_persona, _make_skill_meta

        persona_dir = _make_persona(tmp_path)
        meta = _make_skill_meta("test-skill", tmp_path)
        job = ScheduleJob.from_dict(
            {
                "id": "skill_job",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "10:00",
                "action_args": {
                    "skill": "test-skill",
                    "persona": "persona-a",
                    "enable_fanout": True,
                    "permission": "dangerous_full_access",
                },
            }
        )
        captured: list[dict] = []

        def _fake(**kwargs):
            captured.append(kwargs)
            return Outcome.ok("ok"), None

        with patch(_ENQUEUE, side_effect=_fake):
            run_skill(
                job,
                persona_dir=persona_dir,
                skill_registry={"test-skill": meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )

        prompt = captured[0]["prompt"]
        assert "```ghdag" in prompt
        assert "children:" in prompt
        assert "prompt:" in prompt
        assert "permission: dangerous_full_access" in prompt
        assert "ghdag_fanout" not in prompt


class TestRunSkillOutcomeBranch:
    def test_success_returns_original_msg(self, tmp_path: Path) -> None:
        outcome = _run_skill(tmp_path, job_outcome=Outcome.ok("response text"))
        assert outcome == Outcome.ok("response text")

    def test_already_applied_keeps_body_and_status(self, tmp_path: Path) -> None:
        outcome = _run_skill(
            tmp_path,
            job_outcome=Outcome.ok("PIPELINE_STATUS: ALREADY_APPLIED"),
        )
        assert outcome == Outcome.ok("", status="ALREADY_APPLIED")

    def test_invalid_state_is_failed(self, tmp_path: Path) -> None:
        outcome = _run_skill(
            tmp_path,
            job_outcome=Outcome.ok("blocked\nPIPELINE_STATUS: INVALID_STATE"),
        )
        assert outcome == Outcome.failed("INVALID_STATE", "blocked")

    def test_job_failure_is_returned_unchanged(self, tmp_path: Path) -> None:
        failed = Outcome.failed("ENGINE_ERROR", "engine error detail")
        assert _run_skill(tmp_path, job_outcome=failed) == failed


class TestScheduledSkillRun:
    """Issue #8626: persona-free scheduled shell jobs via SkillMeta.run."""

    @staticmethod
    def _run_meta(job, tmp_path: Path, meta, *, job_outcome=None):
        if job_outcome is None:
            job_outcome = Outcome.ok("ok")
        from unittest.mock import patch

        from mltgnt.scheduler.actions.skill import run_skill

        from .skill_helpers import _make_persona

        persona_dir = _make_persona(tmp_path)
        captured: list[dict] = []

        def fake_enqueue(*args, **kwargs):
            captured.append({"args": args, "kwargs": kwargs})
            return job_outcome, None

        with patch(
            "mltgnt.bridges.ghdag_bridge.run_job_with_reply", side_effect=fake_enqueue
        ), patch("mltgnt.persona.load_persona") as load_persona, patch(
            "mltgnt.skill.runner.run"
        ) as runner_run:
            outcome = run_skill(
                job,
                persona_dir=persona_dir,
                skill_registry={meta.name: meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
        return outcome, captured, load_persona, runner_run

    def test_scheduled_run_enqueues_one_shell_command_without_llm(
        self, tmp_path: Path
    ) -> None:
        """Issue #8626 AC-3: run skill enqueues shell once without persona or runner."""
        import shlex

        from mltgnt.scheduler.models import ScheduleJob
        from mltgnt.skill.models import SkillMeta

        skill_dir = tmp_path / "skills" / "job-skill"
        skill_dir.mkdir(parents=True)
        script = skill_dir / "scripts" / "report.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text("# stub", encoding="utf-8")
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text(
            "---\nname: job-skill\ndescription: d\n---\nbody",
            encoding="utf-8",
        )
        meta = SkillMeta(
            name="job-skill",
            description="d",
            argument_hint="",
            model=None,
            path=skill_md,
            run=("python3", "scripts/report.py"),
        )
        job = ScheduleJob.from_dict(
            {
                "id": "weekly",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": {
                    "skill": "job-skill",
                    "argv": ["--format", "html"],
                },
            }
        )
        outcome, captured, load_persona, runner_run = self._run_meta(
            job, tmp_path, meta
        )
        assert outcome == Outcome.ok("ok")
        assert len(captured) == 1
        call = captured[0]
        assert call["args"][1] == "shell"
        assert call["args"][2] == "bash"
        expected_cmd = shlex.join(
            [
                "python3",
                str((skill_dir / "scripts/report.py").resolve()),
                "--format",
                "html",
            ]
        )
        assert call["args"][0] == expected_cmd
        load_persona.assert_not_called()
        runner_run.assert_not_called()

    def test_script_skill_job_carries_env_passthrough(self, tmp_path: Path) -> None:
        """Issue #10359 AC6: scheduled script skill passes env names to ghdag."""
        from unittest.mock import patch

        from mltgnt.scheduler.actions.skill import run_skill
        from mltgnt.scheduler.models import ScheduleJob
        from mltgnt.skill.models import SkillMeta

        from tests.ghdag_bridge_helpers import _WAIT

        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text("---\nname: s\ndescription: d\n---\n", encoding="utf-8")
        run_meta = SkillMeta(
            name="s",
            description="d",
            argument_hint="",
            model=None,
            path=skill_md,
            run=("echo", "ok"),
            env_passthrough=("EXAMPLE_TOKEN",),
        )
        job = ScheduleJob.from_dict(
            {
                "id": "j-env",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "timeout_seconds": 1,
                "action_args": {"skill": "s"},
            }
        )
        jobs_dir = tmp_path / "jobs"
        jobs_dir.mkdir()
        (jobs_dir / "exec.jsonl").write_text("", encoding="utf-8")
        (jobs_dir / "done").mkdir()

        with patch(_WAIT, side_effect=TimeoutError("timed out")):
            outcome = run_skill(
                job,
                persona_dir=tmp_path / "agents",
                skill_registry={"s": run_meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
        assert outcome.outcome == "failed"
        assert outcome.code == "TIMEOUT"
        lines = [
            ln
            for ln in (tmp_path / "jobs" / "exec.jsonl").read_text().splitlines()
            if ln.strip()
        ]
        record = json.loads(lines[0])
        annotations = record.get("annotations") or {}
        assert annotations.get("env_passthrough") == ["EXAMPLE_TOKEN"]

    def test_persona_is_optional_only_for_scheduled_run(self, tmp_path: Path) -> None:
        """Issue #8626 AC-4: missing persona OK with SkillMeta.run shell jobs.

        ``run_job_with_reply`` to ghdag is the external execution effect under test.
        """
        from unittest.mock import patch

        from mltgnt.scheduler.actions.skill import run_skill
        from mltgnt.scheduler.models import ScheduleJob
        from mltgnt.skill.models import SkillMeta

        from .skill_helpers import _make_persona

        persona_dir = _make_persona(tmp_path)
        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text("---\nname: s\ndescription: d\n---\n", encoding="utf-8")

        run_meta = SkillMeta(
            name="s",
            description="d",
            argument_hint="",
            model=None,
            path=skill_md,
            run=("echo", "hi"),
        )
        job_no_persona = ScheduleJob.from_dict(
            {
                "id": "j1",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": {"skill": "s"},
            }
        )

        with patch(
            "mltgnt.bridges.ghdag_bridge.run_job_with_reply",
            return_value=(Outcome.ok("out"), None),
        ) as mock_eq:
            outcome = run_skill(
                job_no_persona,
                persona_dir=persona_dir,
                skill_registry={"s": run_meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
        assert outcome == Outcome.ok("out")
        mock_eq.assert_called_once()

    def test_scheduled_run_propagates_shell_result(self, tmp_path: Path) -> None:
        """Issue #8626 AC-5: shell enqueue result passed through unchanged."""
        from mltgnt.scheduler.models import ScheduleJob
        from mltgnt.skill.models import SkillMeta

        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text("---\nname: s\ndescription: d\n---\n", encoding="utf-8")
        meta = SkillMeta(
            name="s",
            description="d",
            argument_hint="",
            model=None,
            path=skill_md,
            run=("echo",),
        )
        job = ScheduleJob.from_dict(
            {
                "id": "j",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": {"skill": "s"},
            }
        )
        outcome, _, _, _ = self._run_meta(
            job, tmp_path, meta, job_outcome=Outcome.ok("report.html\n")
        )
        assert outcome == Outcome.ok("report.html\n")

        failed = Outcome.failed("FAILED_EXIT", "7")
        outcome, _, _, _ = self._run_meta(job, tmp_path, meta, job_outcome=failed)
        assert outcome == failed

    def test_scheduled_run_rejects_dollar_before_enqueue(self, tmp_path: Path) -> None:
        """Issue #8626 AC-6: $ in run or argv rejects before enqueue."""
        from mltgnt.scheduler.models import ScheduleJob
        from mltgnt.skill.models import SkillMeta

        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text("---\nname: s\ndescription: d\n---\n", encoding="utf-8")
        meta_dollar_run = SkillMeta(
            name="s",
            description="d",
            argument_hint="",
            model=None,
            path=skill_md,
            run=("echo", "$HOME"),
        )
        job = ScheduleJob.from_dict(
            {
                "id": "j",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": {"skill": "s"},
            }
        )
        outcome, captured, _, _ = self._run_meta(job, tmp_path, meta_dollar_run)
        assert outcome.outcome == "failed"
        assert outcome.code == "USAGE_ERROR"
        assert "$" in outcome.detail
        assert not captured

        meta = SkillMeta(
            name="s",
            description="d",
            argument_hint="",
            model=None,
            path=skill_md,
            run=("echo",),
        )
        job_argv = ScheduleJob.from_dict(
            {
                "id": "j",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": {"skill": "s", "argv": ["$HOME"]},
            }
        )
        outcome, captured, _, _ = self._run_meta(job_argv, tmp_path, meta)
        assert outcome.outcome == "failed"
        assert "$" in outcome.detail
        assert not captured

    def test_run_skill_passes_upstream_output_via_file(self, tmp_path: Path) -> None:
        """Issue #9379 AC-1: run skill gets upstream output via MLTGNT_UPSTREAM_FILE."""
        import re

        from mltgnt.scheduler.models import ScheduleJob
        from mltgnt.skill.models import SkillMeta

        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text("---\nname: s\ndescription: d\n---\n", encoding="utf-8")
        meta = SkillMeta(
            name="s",
            description="d",
            argument_hint="",
            model=None,
            path=skill_md,
            run=("echo",),
        )
        job = ScheduleJob.from_dict(
            {
                "id": "j",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": {"skill": "s"},
            }
        )
        job.upstream_output = "hello upstream"
        outcome, captured, _, _ = self._run_meta(job, tmp_path, meta)
        assert outcome == Outcome.ok("ok")
        cmd = captured[0]["args"][0]
        assert cmd.startswith("MLTGNT_UPSTREAM_FILE=")
        match = re.match(r"MLTGNT_UPSTREAM_FILE=(\S+)\s", cmd)
        assert match is not None
        import shlex

        path = Path(shlex.split(match.group(1))[0])
        assert path.read_text(encoding="utf-8") == "hello upstream"

    def test_run_skill_upstream_special_chars_not_in_command(
        self, tmp_path: Path
    ) -> None:
        """Issue #9379 AC-2: upstream body stays in file, not in shell command."""
        import re

        from mltgnt.scheduler.models import ScheduleJob
        from mltgnt.skill.models import SkillMeta

        upstream = 'a $HOME "q" \'s\'\nline2'
        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text("---\nname: s\ndescription: d\n---\n", encoding="utf-8")
        meta = SkillMeta(
            name="s",
            description="d",
            argument_hint="",
            model=None,
            path=skill_md,
            run=("echo",),
        )
        job = ScheduleJob.from_dict(
            {
                "id": "j",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": {"skill": "s"},
            }
        )
        job.upstream_output = upstream
        _, captured, _, _ = self._run_meta(job, tmp_path, meta)
        cmd = captured[0]["args"][0]
        assert "$HOME" not in cmd
        assert "line2" not in cmd
        match = re.match(r"MLTGNT_UPSTREAM_FILE=(\S+)\s", cmd)
        assert match is not None
        import shlex

        path = Path(shlex.split(match.group(1))[0])
        assert path.read_bytes() == upstream.encode("utf-8")

    def test_run_skill_upstream_file_stays_in_upstream_dir(
        self, tmp_path: Path
    ) -> None:
        """Issue #9379 AC-3: upstream file stays under jobs/upstream."""
        import re

        from mltgnt.scheduler.models import ScheduleJob
        from mltgnt.skill.models import SkillMeta

        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text("---\nname: s\ndescription: d\n---\n", encoding="utf-8")
        meta = SkillMeta(
            name="s",
            description="d",
            argument_hint="",
            model=None,
            path=skill_md,
            run=("echo",),
        )
        job = ScheduleJob.from_dict(
            {
                "id": "../a b/c",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": {"skill": "s"},
            }
        )
        job.upstream_output = "x"
        _, captured, _, _ = self._run_meta(job, tmp_path, meta)
        cmd = captured[0]["args"][0]
        match = re.match(r"MLTGNT_UPSTREAM_FILE=(\S+)\s", cmd)
        assert match is not None
        import shlex

        path = Path(shlex.split(match.group(1))[0]).resolve()
        upstream_root = (tmp_path / "jobs" / "upstream").resolve()
        assert path.parent == upstream_root

    @pytest.mark.parametrize("upstream_output", [None, "  \n"])
    def test_run_skill_without_upstream_output_command_unchanged(
        self, tmp_path: Path, upstream_output: str | None
    ) -> None:
        """Issue #9379 AC-4: no upstream means unchanged shell command."""
        import shlex

        from mltgnt.scheduler.models import ScheduleJob
        from mltgnt.skill.declarations import build_run_command
        from mltgnt.skill.models import SkillMeta

        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text("---\nname: s\ndescription: d\n---\n", encoding="utf-8")
        meta = SkillMeta(
            name="s",
            description="d",
            argument_hint="",
            model=None,
            path=skill_md,
            run=("echo",),
        )
        job = ScheduleJob.from_dict(
            {
                "id": "j",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": {"skill": "s"},
            }
        )
        if upstream_output is not None:
            job.upstream_output = upstream_output
        _, captured, _, _ = self._run_meta(job, tmp_path, meta)
        cmd = captured[0]["args"][0]
        expected = build_run_command(meta.run, meta.path.parent, ())
        assert cmd == expected
        upstream_dir = tmp_path / "jobs" / "upstream"
        assert not upstream_dir.exists() or not any(upstream_dir.iterdir())

    def test_scheduled_run_rejects_non_string_argv_before_enqueue(
        self, tmp_path: Path
    ) -> None:
        """Issue #8626 AC-7: argv must be a list of strings."""
        from mltgnt.scheduler.models import ScheduleJob
        from mltgnt.skill.models import SkillMeta

        skill_md = tmp_path / "SKILL.md"
        skill_md.write_text("---\nname: s\ndescription: d\n---\n", encoding="utf-8")
        meta = SkillMeta(
            name="s",
            description="d",
            argument_hint="",
            model=None,
            path=skill_md,
            run=("echo",),
        )
        for argv in ("--format html", [1]):
            job = ScheduleJob.from_dict(
                {
                    "id": "j",
                    "mode": "scheduled",
                    "action": "skill",
                    "notify": "silent",
                    "every_day_at": "09:00",
                    "action_args": {"skill": "s", "argv": argv},
                }
            )
            outcome, captured, _, _ = self._run_meta(job, tmp_path, meta)
            assert outcome == Outcome.failed(
                "USAGE_ERROR", "job j: action_args.argv must be a list of strings"
            )
            assert not captured


class TestLlmSkillWithoutPersona:
    """Issue #8728: scheduled LLM skills without action_args.persona."""

    def test_llm_skill_without_persona_enqueues_body_only_prompt(
        self, tmp_path: Path
    ) -> None:
        """AC-1: enqueue prompt has skill body, not persona framing text."""
        from unittest.mock import patch

        from mltgnt.scheduler.actions.skill import run_skill
        from mltgnt.scheduler.models import ScheduleJob

        from .skill_helpers import _ENQUEUE, _make_persona, _make_skill_meta

        persona_dir = _make_persona(tmp_path)
        meta = _make_skill_meta("extract-skill", tmp_path)
        job = ScheduleJob.from_dict(
            {
                "id": "extract",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": {"skill": "extract-skill"},
            }
        )
        captured: list[dict] = []

        def _fake(**kwargs):
            captured.append(kwargs)
            return Outcome.ok("llm output"), None

        with patch(_ENQUEUE, side_effect=_fake):
            outcome = run_skill(
                job,
                persona_dir=persona_dir,
                skill_registry={"extract-skill": meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )

        assert outcome == Outcome.ok("llm output")
        assert len(captured) == 1
        prompt = captured[0]["prompt"]
        assert "skill body" in prompt
        assert "persona body" not in prompt

    @staticmethod
    def _llm_job_no_persona(*, engine=None, model=None):
        from mltgnt.scheduler.models import ScheduleJob

        action_args: dict = {"skill": "extract-skill"}
        if engine is not None:
            action_args["engine"] = engine
        if model is not None:
            action_args["model"] = model
        return ScheduleJob.from_dict(
            {
                "id": "extract",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": action_args,
            }
        )

    @staticmethod
    def _run_no_persona(tmp_path: Path, job):
        from unittest.mock import patch

        from mltgnt.scheduler.actions.skill import run_skill

        from .skill_helpers import _ENQUEUE, _make_skill_meta

        meta = _make_skill_meta("extract-skill", tmp_path)
        captured: list[dict] = []

        def _fake(**kwargs):
            captured.append(kwargs)
            return Outcome.ok("ok"), None

        with patch(_ENQUEUE, side_effect=_fake):
            run_skill(
                job,
                persona_dir=tmp_path / "unused-personas",
                skill_registry={"extract-skill": meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
        return captured[0]

    @pytest.mark.parametrize(
        ("engine", "model", "env_engine", "expected_engine", "expected_model"),
        [
            ("cursor", "m1", None, "cursor", "m1"),
            (None, None, "codex", "codex", None),
        ],
        ids=["explicit", "defaults"],
    )
    def test_llm_skill_without_persona_resolves_engine_and_model(
        self,
        tmp_path: Path,
        monkeypatch,
        engine,
        model,
        env_engine,
        expected_engine,
        expected_model,
    ) -> None:
        """AC-2: engine/model come from action_args, else system default engine and None."""
        if env_engine is not None:
            monkeypatch.setenv("MLTGNT_DEFAULT_ENGINE", env_engine)
        call = self._run_no_persona(
            tmp_path, self._llm_job_no_persona(engine=engine, model=model)
        )
        assert call["engine"] == expected_engine
        assert call["model"] == expected_model

    @staticmethod
    def _reject_job(tmp_path: Path, action_args: dict):
        from unittest.mock import patch

        from mltgnt.scheduler.actions.skill import run_skill
        from mltgnt.scheduler.models import ScheduleJob

        from .skill_helpers import _ENQUEUE, _RUN_DAG, _make_skill_meta

        meta = _make_skill_meta("extract-skill", tmp_path)
        job = ScheduleJob.from_dict(
            {
                "id": "extract",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": {"skill": "extract-skill", **action_args},
            }
        )
        with (
            patch(_ENQUEUE) as mock_wait,
            patch(_RUN_DAG) as mock_dag,
        ):
            outcome = run_skill(
                job,
                persona_dir=tmp_path / "unused",
                skill_registry={"extract-skill": meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
        mock_wait.assert_not_called()
        mock_dag.assert_not_called()
        return outcome

    @pytest.mark.parametrize(
        ("action_args", "key"),
        [
            ({"enable_pipeline": True}, "enable_pipeline"),
            ({"memory_max_bytes": 100}, "memory_max_bytes"),
        ],
        ids=["enable_pipeline", "memory_max_bytes"],
    )
    def test_llm_skill_without_persona_rejects_persona_only_settings(
        self, tmp_path: Path, action_args: dict, key: str
    ) -> None:
        """AC-3: persona-only settings without persona are rejected before enqueue."""
        outcome = self._reject_job(tmp_path, action_args)
        assert outcome == Outcome.failed(
            "USAGE_ERROR", f"job extract: action_args.{key} requires action_args.persona"
        )


class TestMarkerRepair:
    """Issue #9600: repair only the status marker line after a contract violation."""

    @staticmethod
    def _skill_result_record(audit_path: Path) -> dict:
        assert audit_path.is_file()
        for line in audit_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("event_type") == "skill_result":
                return rec
        raise AssertionError("no skill_result audit record")

    @staticmethod
    def _run_marker_job(
        tmp_path: Path,
        *,
        meta,
        enqueue_returns: list[tuple[Outcome, None]],
        action_args: dict | None = None,
    ):
        from mltgnt.scheduler.actions.skill import run_skill
        from mltgnt.scheduler.models import ScheduleJob

        from .skill_helpers import _ENQUEUE

        base_args = {"skill": meta.name}
        if action_args:
            base_args.update(action_args)
        job = ScheduleJob.from_dict(
            {
                "id": "marker_job",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": base_args,
            }
        )
        calls: list[dict] = []

        def _fake_enqueue(**kwargs):
            calls.append(kwargs)
            return enqueue_returns[len(calls) - 1]

        (tmp_path / "jobs").mkdir(parents=True, exist_ok=True)
        with patch(_ENQUEUE, side_effect=_fake_enqueue):
            outcome = run_skill(
                job,
                persona_dir=tmp_path / "unused-personas",
                skill_registry={meta.name: meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
        return outcome, calls

    def test_missing_marker_repair_succeeds(self, tmp_path: Path) -> None:
        """Issue #9600: missing marker is repaired with a single marker line."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        outcome, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (Outcome.ok("work done"), None),
                (Outcome.ok("PIPELINE_STATUS: DONE"), None),
            ],
        )
        assert outcome == Outcome.ok("work done", status="DONE")
        assert len(calls) == 2
        assert calls[1]["idempotency_key"].endswith(":marker_repair")
        rec = self._skill_result_record(tmp_path / "jobs" / "audit.jsonl")
        assert "marker_repair=1" in rec["diagnostics"]
        assert "repaired_marker=DONE" in rec["diagnostics"]

    def test_repair_prompt_excludes_skill_body(self, tmp_path: Path) -> None:
        """Issue #9600: repair prompt has the first reply, not the skill system prompt."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        _, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (Outcome.ok("work done"), None),
                (Outcome.ok("PIPELINE_STATUS: DONE"), None),
            ],
        )
        repair_prompt = calls[1]["prompt"]
        assert "work done" in repair_prompt
        assert "DONE" in repair_prompt
        assert "skill body" not in repair_prompt

    def test_repair_permission_is_text_only(self, tmp_path: Path) -> None:
        """Issue #9600: repair job always uses text_only permission."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        _, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (Outcome.ok("work done"), None),
                (Outcome.ok("PIPELINE_STATUS: DONE"), None),
            ],
            action_args={"permission": "dangerous_full_access"},
        )
        assert calls[0]["permission"] == "dangerous_full_access"
        assert calls[1]["permission"] == "text_only"

    def test_side_effect_skill_gets_repair(self, tmp_path: Path) -> None:
        """Issue #9600: skills with side effects receive marker repair."""
        from mltgnt.skill.models import SideEffectsSpec

        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta(
            "marker-skill",
            tmp_path,
            side_effects=SideEffectsSpec(network=["slack"]),
            status_markers=["DONE"],
        )
        outcome, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (Outcome.ok("work done"), None),
                (Outcome.ok("PIPELINE_STATUS: DONE"), None),
            ],
        )
        assert outcome == Outcome.ok("work done", status="DONE")
        assert len(calls) == 2

    def test_fanout_job_gets_repair(self, tmp_path: Path) -> None:
        """Issue #9600: fan-out jobs get marker repair without fan-out suffix."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        _, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (Outcome.ok("work done"), None),
                (Outcome.ok("PIPELINE_STATUS: DONE"), None),
            ],
            action_args={"enable_fanout": True},
        )
        assert len(calls) == 2
        assert "```ghdag" in calls[0]["prompt"]
        assert "```ghdag" not in calls[1]["prompt"]

    def test_undeclared_marker_gets_repair(self, tmp_path: Path) -> None:
        """Issue #9600: undeclared marker on first reply triggers repair."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        _, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (Outcome.ok("PIPELINE_STATUS: FOO"), None),
                (Outcome.ok("PIPELINE_STATUS: DONE"), None),
            ],
        )
        assert len(calls) == 2
        assert calls[1]["idempotency_key"].endswith(":marker_repair")

    def test_repair_without_marker_is_contract_violation(
        self, tmp_path: Path
    ) -> None:
        """Issue #9600: repair without a valid marker yields CONTRACT_VIOLATION."""
        from mltgnt.skill.models import ExitStatus

        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        outcome, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (Outcome.ok("work done"), None),
                (Outcome.ok("still no marker"), None),
            ],
        )
        assert outcome.outcome == "failed"
        assert outcome.code == "CONTRACT_VIOLATION"
        assert outcome.detail.endswith("P3: status line missing")
        assert len(calls) == 2
        rec = self._skill_result_record(tmp_path / "jobs" / "audit.jsonl")
        assert rec["exit_code"] == ExitStatus.CONTRACT_VIOLATION
        assert "repaired_marker=<absent>" in rec["diagnostics"]

    def test_repair_job_failure_is_contract_violation(self, tmp_path: Path) -> None:
        """Issue #9600: failed repair job yields CONTRACT_VIOLATION."""
        from mltgnt.skill.models import ExitStatus

        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        outcome, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (Outcome.ok("work done"), None),
                (Outcome.failed("TIMEOUT", "timeout"), None),
            ],
        )
        assert outcome.outcome == "failed"
        assert outcome.code == "CONTRACT_VIOLATION"
        assert len(calls) == 2
        rec = self._skill_result_record(tmp_path / "jobs" / "audit.jsonl")
        assert rec["exit_code"] == ExitStatus.CONTRACT_VIOLATION

    def test_repair_colon_marker_with_reason(self, tmp_path: Path) -> None:
        """Issue #9600: colon marker with reason is appended as one line."""
        from mltgnt.skill.models import ProducesSpec, SkillMeta

        skill_dir = tmp_path / "skills" / "colon-marker"
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_file = skill_dir / "SKILL.md"
        skill_file.write_text(
            "---\n"
            "name: colon-marker\n"
            "description: test skill\n"
            "skill_io: v1\n"
            "produces:\n"
            "  content_type: text/plain\n"
            "  status_markers:\n"
            "    - DONE\n"
            '    - "REJECTED:"\n'
            "---\n\nskill body",
            encoding="utf-8",
        )
        meta = SkillMeta(
            name="colon-marker",
            description="test skill",
            argument_hint="",
            model=None,
            path=skill_file,
            skill_io="v1",
            produces=ProducesSpec(
                content_type="text/plain",
                status_markers=["DONE", "REJECTED:"],
            ),
        )
        outcome, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (Outcome.ok("work done"), None),
                (Outcome.ok("PIPELINE_STATUS: REJECTED no data"), None),
            ],
        )
        assert outcome.outcome == "ok"
        assert outcome.status == "REJECTED"
        assert len(calls) == 2

    def test_repair_extra_lines_dropped(self, tmp_path: Path) -> None:
        """Issue #9600: only the marker line is merged into the first reply."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        outcome, _ = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (Outcome.ok("work done"), None),
                (Outcome.ok("Sure.\nPIPELINE_STATUS: DONE"), None),
            ],
        )
        assert outcome == Outcome.ok("work done", status="DONE")
        assert "Sure." not in outcome.body

    def test_first_reply_with_marker_skips_repair(self, tmp_path: Path) -> None:
        """Issue #9600: valid marker on first reply skips repair."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        outcome, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[(Outcome.ok("PIPELINE_STATUS: DONE"), None)],
        )
        assert outcome == Outcome.ok("", status="DONE")
        assert len(calls) == 1

    def test_declarations_processed_once_after_repair(self, tmp_path: Path) -> None:
        """Issue #9600: declarations run once on the repaired result message."""
        from mltgnt.scheduler.actions.skill import run_skill
        from mltgnt.scheduler.models import ScheduleJob
        from mltgnt.skill.models import Declaration, SkillMeta

        from .skill_helpers import _ENQUEUE, _make_skill_meta

        base = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        meta = SkillMeta(
            name=base.name,
            description=base.description,
            argument_hint=base.argument_hint,
            model=base.model,
            path=base.path,
            skill_io=base.skill_io,
            produces=base.produces,
            declarations=[Declaration(name="CTX", run=("true",), payload="none")],
        )
        job = ScheduleJob.from_dict(
            {
                "id": "marker_job",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "09:00",
                "action_args": {"skill": meta.name},
            }
        )
        calls: list[dict] = []
        enqueue_returns = [
            (Outcome.ok("CTX\nwork done"), None),
            (Outcome.ok("PIPELINE_STATUS: DONE"), None),
        ]

        def _fake_enqueue(*_args, **kwargs):
            calls.append(kwargs)
            return enqueue_returns[len(calls) - 1]

        (tmp_path / "jobs").mkdir(parents=True, exist_ok=True)
        with (
            patch(_ENQUEUE, side_effect=_fake_enqueue),
            patch(
                "mltgnt.scheduler.actions.skill._process_run_declarations_outcome",
                return_value=Outcome.ok("posted"),
            ) as decl_mock,
        ):
            outcome = run_skill(
                job,
                persona_dir=tmp_path / "unused-personas",
                skill_registry={meta.name: meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
        assert outcome.outcome == "ok"
        assert len(calls) == 2
        decl_mock.assert_called_once()

    def test_missing_marker_twice_is_contract_violation(self, tmp_path: Path) -> None:
        """Issue #9188: second reply still missing marker yields CONTRACT_VIOLATION."""
        from mltgnt.skill.models import ExitStatus

        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        outcome, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (Outcome.ok("no marker"), None),
                (Outcome.ok("no marker"), None),
            ],
        )
        assert outcome.outcome == "failed"
        assert outcome.code == "CONTRACT_VIOLATION"
        assert len(calls) == 2
        rec = self._skill_result_record(tmp_path / "jobs" / "audit.jsonl")
        assert rec["exit_code"] == ExitStatus.CONTRACT_VIOLATION

    def test_enforce_false_keeps_old_exit_code(self, tmp_path: Path) -> None:
        """Issue #9188: enforce_status_markers false keeps observe-only exit code."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        outcome, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[(Outcome.ok("no marker"), None)],
            action_args={"enforce_status_markers": False},
        )
        assert outcome == Outcome.ok("no marker")
        assert len(calls) == 1
        rec = self._skill_result_record(tmp_path / "jobs" / "audit.jsonl")
        assert rec["exit_code"] == ExitStatus.SUCCESS

    def test_skill_without_markers_does_not_retry(self, tmp_path: Path) -> None:
        """Issue #9188: skills without status_markers are unchanged."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("plain-skill", tmp_path)
        outcome, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[(Outcome.ok("no marker"), None)],
        )
        assert outcome == Outcome.ok("no marker")
        assert len(calls) == 1


class TestScheduledSkillPermissionAssembly:
    """Issue #10104 AC19."""

    @pytest.fixture
    def restore_host_roots(self, monkeypatch: pytest.MonkeyPatch):
        import mltgnt.config as config_module

        monkeypatch.setattr(config_module, "_host_roots", None, raising=False)
        yield
        monkeypatch.setattr(config_module, "_host_roots", None, raising=False)

    def test_assembles_permission_without_action_arg(
        self, tmp_path: Path, restore_host_roots: None
    ) -> None:
        from ghdag.llm import Permission

        from mltgnt.config import HostRoots, set_host_roots
        from mltgnt.scheduler.actions.skill import run_skill
        from mltgnt.scheduler.models import ScheduleJob
        from mltgnt.skill.loader import build_meta

        from .skill_helpers import _ENQUEUE, _make_persona

        notes = tmp_path / "notes"
        host = tmp_path / "host"
        notes.mkdir()
        host.mkdir()
        set_host_roots(HostRoots(notes=notes, host=host))

        skill_dir = tmp_path / "skills" / "job-skill"
        skill_dir.mkdir(parents=True)
        script = skill_dir / "scripts" / "run.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text("# stub\n", encoding="utf-8")
        skill_file = skill_dir / "SKILL.md"
        skill_file.write_text(
            "---\nname: job-skill\ndescription: d\n"
            "commands:\n  - name: job-cmd\n    run: [python3, scripts/run.py]\n"
            "side_effects:\n  network: []\n---\n\nbody",
            encoding="utf-8",
        )
        meta = build_meta(
            {
                "name": "job-skill",
                "description": "d",
                "commands": [{"name": "job-cmd", "run": ["python3", "scripts/run.py"]}],
            },
            skill_file,
        )
        persona_dir = _make_persona(tmp_path)
        job = ScheduleJob.from_dict(
            {
                "id": "skill_job",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "10:00",
                "action_args": {"skill": "job-skill", "persona": "persona-a"},
            }
        )
        seen: list[object] = []

        def fake_enqueue(**kwargs: object) -> tuple[Outcome, None]:
            seen.append(kwargs.get("permission"))
            return Outcome.ok("ok"), None

        with patch(_ENQUEUE, side_effect=fake_enqueue):
            outcome = run_skill(
                job,
                persona_dir=persona_dir,
                skill_registry={"job-skill": meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )

        assert outcome.outcome == "ok"
        perm = seen[0]
        assert isinstance(perm, Permission)
        script_resolved = script.resolve()
        assert f"Bash(python3 {script_resolved}:*)" in perm.allowed_tools

    def test_action_args_permission_overrides_assembly(
        self, tmp_path: Path, restore_host_roots: None
    ) -> None:
        from mltgnt.config import HostRoots, set_host_roots
        from mltgnt.scheduler.actions.skill import run_skill
        from mltgnt.scheduler.models import ScheduleJob

        from .skill_helpers import _ENQUEUE, _make_persona, _make_skill_meta

        notes = tmp_path / "notes"
        host = tmp_path / "host"
        notes.mkdir()
        host.mkdir()
        set_host_roots(HostRoots(notes=notes, host=host))

        meta = _make_skill_meta("job-skill", tmp_path)
        persona_dir = _make_persona(tmp_path)
        job = ScheduleJob.from_dict(
            {
                "id": "skill_job",
                "mode": "scheduled",
                "action": "skill",
                "notify": "silent",
                "every_day_at": "10:00",
                "action_args": {
                    "skill": "job-skill",
                    "persona": "persona-a",
                    "permission": "text_only",
                },
            }
        )
        seen: list[object] = []

        def fake_enqueue(**kwargs: object) -> tuple[Outcome, None]:
            seen.append(kwargs.get("permission"))
            return Outcome.ok("ok"), None

        with patch(_ENQUEUE, side_effect=fake_enqueue):
            run_skill(
                job,
                persona_dir=persona_dir,
                skill_registry={"job-skill": meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )

        assert seen == ["text_only"]

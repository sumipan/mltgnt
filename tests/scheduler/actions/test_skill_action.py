"""Unit tests for run_skill_action / _determine_exit_code (Issue #2076)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.scheduler.actions.skill import (
    _determine_exit_code,
    _extract_status_marker,
    _matches_expected,
    _resolve_exit_code,
)
from mltgnt.skill.models import ExitStatus

from .skill_helpers import _run_skill

class TestExitStatus:
    def test_constants(self) -> None:
        assert ExitStatus.SUCCESS == 0
        assert ExitStatus.ALREADY_APPLIED == 1
        assert ExitStatus.INVALID_STATE == 2
        assert ExitStatus.CONTRACT_VIOLATION == 3
        assert ExitStatus.USAGE_ERROR == 64


class TestDetermineExitCode:
    def test_success(self) -> None:
        assert _determine_exit_code(True, "response text") == ExitStatus.SUCCESS

    def test_already_applied(self) -> None:
        msg = "done\nPIPELINE_STATUS: ALREADY_APPLIED"
        assert _determine_exit_code(True, msg) == ExitStatus.ALREADY_APPLIED

    def test_invalid_state(self) -> None:
        msg = "error\nPIPELINE_STATUS: INVALID_STATE"
        assert _determine_exit_code(False, msg) == ExitStatus.INVALID_STATE

    def test_usage_error(self) -> None:
        assert _determine_exit_code(False, "generic error") == ExitStatus.USAGE_ERROR


_HOST_MARKERS = ["ACCEPTED", "ACCEPTED:NO_ACTION", "REJECTED:missing_args"]
_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "marker_response"


class TestResolveExitCode:
    """Issue #3040 / #3172: expected_markers matching and diagnostics."""

    def test_marker_matches_expected(self) -> None:
        code, diagnostics = _resolve_exit_code(
            True, "PIPELINE_STATUS: DONE\ndetail text", ["DONE"]
        )
        assert code == ExitStatus.SUCCESS
        assert isinstance(diagnostics, list)

    def test_marker_undeclared(self) -> None:
        # #3172: with enforce=False (default), exit follows _determine_exit_code
        code, diagnostics = _resolve_exit_code(
            True, "PIPELINE_STATUS: BRUSHUP_DONE\n...", ["DONE"]
        )
        assert code == ExitStatus.SUCCESS
        assert "contract_violation: undeclared PIPELINE_STATUS marker" in diagnostics
        assert "violated_marker=BRUSHUP_DONE" in diagnostics

    def test_marker_missing_from_output(self) -> None:
        # #3172: with enforce=False (default), missing marker does not become CONTRACT_VIOLATION
        code, diagnostics = _resolve_exit_code(True, "processed", ["DONE"])
        assert code == ExitStatus.SUCCESS
        assert "contract_violation: PIPELINE_STATUS marker missing" in diagnostics
        assert "marker=<absent>" in diagnostics

    def test_empty_expected_fallback(self) -> None:
        code, diagnostics = _resolve_exit_code(
            True, "PIPELINE_STATUS: ALREADY_APPLIED", []
        )
        assert code == ExitStatus.ALREADY_APPLIED
        assert isinstance(diagnostics, list)

    def test_bare_marker_accepted_no_action(self) -> None:
        code, diagnostics = _resolve_exit_code(
            True, "ACCEPTED:NO_ACTION\n", _HOST_MARKERS
        )
        assert code == ExitStatus.SUCCESS
        assert "marker=ACCEPTED:NO_ACTION" in diagnostics

    def test_bare_marker_accepted_with_note(self) -> None:
        code, diagnostics = _resolve_exit_code(
            True, "body\n\nACCEPTED\nnote: x", _HOST_MARKERS
        )
        assert code == ExitStatus.SUCCESS
        assert "marker=ACCEPTED" in diagnostics

    def test_bare_marker_rejected_usage_error(self) -> None:
        code, diagnostics = _resolve_exit_code(
            False, "REJECTED:missing_args", _HOST_MARKERS
        )
        assert code == ExitStatus.USAGE_ERROR
        assert "marker=REJECTED:missing_args" in diagnostics

    def test_prefix_match_rejected(self) -> None:
        assert _matches_expected("REJECTED:FILE_NOT_FOUND", ["REJECTED:"]) is True
        assert (
            _extract_status_marker("REJECTED:FILE_NOT_FOUND", ["REJECTED:"])
            == "REJECTED:FILE_NOT_FOUND"
        )

    def test_missing_marker_observe_vs_enforce(self) -> None:
        msg = "processed"
        expected = ["DONE"]
        code_obs, diag_obs = _resolve_exit_code(True, msg, expected, enforce=False)
        assert code_obs == ExitStatus.SUCCESS
        assert "contract_violation: PIPELINE_STATUS marker missing" in diag_obs
        assert f"expected_markers={expected}" in diag_obs

        code_enf, diag_enf = _resolve_exit_code(True, msg, expected, enforce=True)
        assert code_enf == ExitStatus.CONTRACT_VIOLATION
        assert "contract_violation: PIPELINE_STATUS marker missing" in diag_enf

    def test_undeclared_observe_vs_enforce(self) -> None:
        msg = "PIPELINE_STATUS: UNKNOWN_MARKER"
        expected = ["DONE"]
        code_obs, diag_obs = _resolve_exit_code(True, msg, expected, enforce=False)
        assert code_obs == ExitStatus.SUCCESS
        assert "violated_marker=UNKNOWN_MARKER" in diag_obs

        code_enf, diag_enf = _resolve_exit_code(True, msg, expected, enforce=True)
        assert code_enf == ExitStatus.CONTRACT_VIOLATION
        assert "violated_marker=UNKNOWN_MARKER" in diag_enf

    def test_empty_expected_ignores_enforce_and_bare(self) -> None:
        code, diagnostics = _resolve_exit_code(
            True, "ACCEPTED\n", [], enforce=True
        )
        assert code == ExitStatus.SUCCESS
        assert all(not d.startswith("marker=") for d in diagnostics)

    def test_fixture_bare_markers(self) -> None:
        for name, expected_marker in (
            ("claude_bare_marker.txt", "ACCEPTED"),
            ("cursor_bare_marker.txt", "ACCEPTED"),
            ("codex_bare_marker.txt", "ACCEPTED:NO_ACTION"),
        ):
            msg = (_FIXTURE_DIR / name).read_text(encoding="utf-8")
            code, diagnostics = _resolve_exit_code(True, msg, _HOST_MARKERS)
            assert code == ExitStatus.SUCCESS, name
            assert f"marker={expected_marker}" in diagnostics, name

    def test_fixture_no_markers_observe(self) -> None:
        for name in (
            "claude_no_marker.txt",
            "cursor_no_marker.txt",
            "codex_no_marker.txt",
        ):
            msg = (_FIXTURE_DIR / name).read_text(encoding="utf-8")
            code, diagnostics = _resolve_exit_code(True, msg, _HOST_MARKERS)
            assert code == ExitStatus.SUCCESS, name
            assert "marker=<absent>" in diagnostics, name
            assert (
                "contract_violation: PIPELINE_STATUS marker missing" in diagnostics
            ), name


class TestFanoutPrompt:
    def test_fanout_prompt_uses_reply_block(self, tmp_path: Path) -> None:
        """Issue #7554 AC2: fan-out suffix uses ghdag reply block, not ghdag_fanout."""
        from unittest.mock import patch

        from mltgnt.scheduler.actions.skill import run_skill_action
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
            return True, "ok"

        with patch(_ENQUEUE, side_effect=_fake):
            run_skill_action(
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


class TestRunSkillActionExitCodeBranch:
    def test_success_returns_original_msg(self, tmp_path: Path) -> None:
        ok, msg = _run_skill(tmp_path, enqueue_return=(True, "response text"))
        assert ok is True
        assert msg == "response text"

    def test_already_applied_returns_idempotent_success(self, tmp_path: Path) -> None:
        ok, msg = _run_skill(
            tmp_path,
            enqueue_return=(True, "PIPELINE_STATUS: ALREADY_APPLIED"),
        )
        assert ok is True
        assert msg == "already_applied"

    def test_invalid_state_returns_retry_false(self, tmp_path: Path) -> None:
        ok, msg = _run_skill(
            tmp_path,
            enqueue_return=(False, "PIPELINE_STATUS: INVALID_STATE"),
        )
        assert ok is False
        assert msg == "invalid_state"

    def test_usage_error_returns_original_msg(self, tmp_path: Path) -> None:
        ok, msg = _run_skill(tmp_path, enqueue_return=(False, "engine error detail"))
        assert ok is False
        assert msg == "engine error detail"


class TestScheduledSkillRun:
    """Issue #8626: persona-free scheduled shell jobs via SkillMeta.run."""

    @staticmethod
    def _run_meta(job, tmp_path: Path, meta, *, enqueue_return=(True, "ok")):
        from unittest.mock import patch

        from mltgnt.scheduler.actions.skill import run_skill_action

        from .skill_helpers import _make_persona

        persona_dir = _make_persona(tmp_path)
        captured: list[dict] = []

        def fake_enqueue(*args, **kwargs):
            captured.append({"args": args, "kwargs": kwargs})
            return enqueue_return

        with patch(
            "mltgnt.bridges.ghdag_bridge.enqueue_and_wait", side_effect=fake_enqueue
        ), patch("mltgnt.persona.load_persona") as load_persona, patch(
            "mltgnt.skill.runner.run"
        ) as runner_run:
            ok, msg = run_skill_action(
                job,
                persona_dir=persona_dir,
                skill_registry={meta.name: meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
        return ok, msg, captured, load_persona, runner_run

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
        ok, msg, captured, load_persona, runner_run = self._run_meta(
            job, tmp_path, meta
        )
        assert ok is True
        assert msg == "ok"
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

    def test_persona_is_optional_only_for_scheduled_run(self, tmp_path: Path) -> None:
        """Issue #8626 AC-4: missing persona OK with SkillMeta.run shell jobs.

        ``enqueue_and_wait`` to ghdag is the external execution effect under test.
        """
        from unittest.mock import patch

        from mltgnt.scheduler.actions.skill import run_skill_action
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
            "mltgnt.bridges.ghdag_bridge.enqueue_and_wait",
            return_value=(True, "out"),
        ) as mock_eq:
            ok, _ = run_skill_action(
                job_no_persona,
                persona_dir=persona_dir,
                skill_registry={"s": run_meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
        assert ok is True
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
        ok, msg, _, _, _ = self._run_meta(
            job, tmp_path, meta, enqueue_return=(True, "report.html\n")
        )
        assert ok is True
        assert msg == "report.html\n"

        ok, msg, _, _, _ = self._run_meta(
            job, tmp_path, meta, enqueue_return=(False, "failed_exit: 7")
        )
        assert ok is False
        assert msg == "failed_exit: 7"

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
        ok, msg, captured, _, _ = self._run_meta(job, tmp_path, meta_dollar_run)
        assert ok is False
        assert "$" in msg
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
        ok, msg, captured, _, _ = self._run_meta(job_argv, tmp_path, meta)
        assert ok is False
        assert "$" in msg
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
        ok, msg, captured, _, _ = self._run_meta(job, tmp_path, meta)
        assert ok is True
        assert msg == "ok"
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
        _, _, captured, _, _ = self._run_meta(job, tmp_path, meta)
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
        _, _, captured, _, _ = self._run_meta(job, tmp_path, meta)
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
        _, _, captured, _, _ = self._run_meta(job, tmp_path, meta)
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
            ok, msg, captured, _, _ = self._run_meta(job, tmp_path, meta)
            assert ok is False
            assert msg == "job j: action_args.argv must be a list of strings"
            assert not captured


class TestLlmSkillWithoutPersona:
    """Issue #8728: scheduled LLM skills without action_args.persona."""

    def test_llm_skill_without_persona_enqueues_body_only_prompt(
        self, tmp_path: Path
    ) -> None:
        """AC-1: enqueue prompt has skill body, not persona framing text."""
        from unittest.mock import patch

        from mltgnt.scheduler.actions.skill import run_skill_action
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
            return True, "llm output"

        with patch(_ENQUEUE, side_effect=_fake):
            ok, msg = run_skill_action(
                job,
                persona_dir=persona_dir,
                skill_registry={"extract-skill": meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )

        assert ok is True
        assert msg == "llm output"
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

        from mltgnt.scheduler.actions.skill import run_skill_action

        from .skill_helpers import _ENQUEUE, _make_skill_meta

        meta = _make_skill_meta("extract-skill", tmp_path)
        captured: list[dict] = []

        def _fake(**kwargs):
            captured.append(kwargs)
            return True, "ok"

        with patch(_ENQUEUE, side_effect=_fake):
            run_skill_action(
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
            ("gemini", "m1", None, "gemini", "m1"),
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

        from mltgnt.scheduler.actions.skill import run_skill_action
        from mltgnt.scheduler.models import ScheduleJob

        from .skill_helpers import _ENQUEUE, _ENQUEUE_DAG, _make_skill_meta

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
            patch(_ENQUEUE_DAG) as mock_dag,
        ):
            ok, msg = run_skill_action(
                job,
                persona_dir=tmp_path / "unused",
                skill_registry={"extract-skill": meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
        mock_wait.assert_not_called()
        mock_dag.assert_not_called()
        return ok, msg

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
        ok, msg = self._reject_job(tmp_path, action_args)
        assert ok is False
        assert msg == f"job extract: action_args.{key} requires action_args.persona"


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
        enqueue_returns: list[tuple[bool, str]],
        action_args: dict | None = None,
    ):
        from mltgnt.scheduler.actions.skill import run_skill_action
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
            ok, msg = run_skill_action(
                job,
                persona_dir=tmp_path / "unused-personas",
                skill_registry={meta.name: meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
        return ok, msg, calls

    def test_missing_marker_repair_succeeds(self, tmp_path: Path) -> None:
        """Issue #9600: missing marker is repaired with a single marker line."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        ok, msg, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (True, "work done"),
                (True, "PIPELINE_STATUS: DONE"),
            ],
        )
        assert ok is True
        assert msg == "work done\nPIPELINE_STATUS: DONE"
        assert len(calls) == 2
        assert calls[1]["idempotency_key"].endswith(":marker_repair")
        rec = self._skill_result_record(tmp_path / "jobs" / "audit.jsonl")
        assert "marker_repair=1" in rec["diagnostics"]
        assert "repaired_marker=DONE" in rec["diagnostics"]

    def test_repair_prompt_excludes_skill_body(self, tmp_path: Path) -> None:
        """Issue #9600: repair prompt has the first reply, not the skill system prompt."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        _, _, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (True, "work done"),
                (True, "PIPELINE_STATUS: DONE"),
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
        _, _, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (True, "work done"),
                (True, "PIPELINE_STATUS: DONE"),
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
        ok, msg, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (True, "work done"),
                (True, "PIPELINE_STATUS: DONE"),
            ],
        )
        assert ok is True
        assert len(calls) == 2
        assert msg.endswith("PIPELINE_STATUS: DONE")

    def test_fanout_job_gets_repair(self, tmp_path: Path) -> None:
        """Issue #9600: fan-out jobs get marker repair without fan-out suffix."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        _, _, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (True, "work done"),
                (True, "PIPELINE_STATUS: DONE"),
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
        _, _, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (True, "PIPELINE_STATUS: FOO"),
                (True, "PIPELINE_STATUS: DONE"),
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
        ok, _, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[(True, "work done"), (True, "still no marker")],
        )
        assert ok is False
        assert len(calls) == 2
        rec = self._skill_result_record(tmp_path / "jobs" / "audit.jsonl")
        assert rec["exit_code"] == ExitStatus.CONTRACT_VIOLATION
        assert "repaired_marker=<absent>" in rec["diagnostics"]

    def test_repair_job_failure_is_contract_violation(self, tmp_path: Path) -> None:
        """Issue #9600: failed repair job yields CONTRACT_VIOLATION."""
        from mltgnt.skill.models import ExitStatus

        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        ok, _, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[(True, "work done"), (False, "timeout")],
        )
        assert ok is False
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
        ok, msg, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (True, "work done"),
                (True, "REJECTED:no data"),
            ],
        )
        assert ok is True
        assert len(calls) == 2
        assert msg.splitlines()[-1] == "REJECTED:no data"

    def test_repair_extra_lines_dropped(self, tmp_path: Path) -> None:
        """Issue #9600: only the marker line is merged into the first reply."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        ok, msg, _ = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[
                (True, "work done"),
                (True, "Sure.\nPIPELINE_STATUS: DONE"),
            ],
        )
        assert ok is True
        assert msg == "work done\nPIPELINE_STATUS: DONE"
        assert "Sure." not in msg

    def test_first_reply_with_marker_skips_repair(self, tmp_path: Path) -> None:
        """Issue #9600: valid marker on first reply skips repair."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        ok, msg, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[(True, "PIPELINE_STATUS: DONE")],
        )
        assert ok is True
        assert msg == "PIPELINE_STATUS: DONE"
        assert len(calls) == 1

    def test_declarations_processed_once_after_repair(self, tmp_path: Path) -> None:
        """Issue #9600: declarations run once on the repaired result message."""
        from mltgnt.scheduler.actions.skill import run_skill_action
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
            (True, "CTX\nwork done"),
            (True, "PIPELINE_STATUS: DONE"),
        ]

        def _fake_enqueue(*_args, **kwargs):
            calls.append(kwargs)
            return enqueue_returns[len(calls) - 1]

        (tmp_path / "jobs").mkdir(parents=True, exist_ok=True)
        with (
            patch(_ENQUEUE, side_effect=_fake_enqueue),
            patch(
                "mltgnt.scheduler.actions.skill._process_scheduler_declarations",
                return_value=(True, "posted"),
            ) as decl_mock,
        ):
            ok, _ = run_skill_action(
                job,
                persona_dir=tmp_path / "unused-personas",
                skill_registry={meta.name: meta},
                default_tz="Asia/Tokyo",
                repo_root=tmp_path,
            )
        assert ok is True
        assert len(calls) == 2
        decl_mock.assert_called_once()

    def test_missing_marker_twice_is_contract_violation(self, tmp_path: Path) -> None:
        """Issue #9188: second reply still missing marker yields CONTRACT_VIOLATION."""
        from mltgnt.skill.models import ExitStatus

        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        ok, _, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[(True, "no marker"), (True, "no marker")],
        )
        assert ok is False
        assert len(calls) == 2
        rec = self._skill_result_record(tmp_path / "jobs" / "audit.jsonl")
        assert rec["exit_code"] == ExitStatus.CONTRACT_VIOLATION

    def test_enforce_false_keeps_old_exit_code(self, tmp_path: Path) -> None:
        """Issue #9188: enforce_status_markers false keeps observe-only exit code."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("marker-skill", tmp_path, status_markers=["DONE"])
        ok, msg, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[(True, "no marker")],
            action_args={"enforce_status_markers": False},
        )
        assert ok is True
        assert msg == "no marker"
        assert len(calls) == 1
        rec = self._skill_result_record(tmp_path / "jobs" / "audit.jsonl")
        assert (
            "contract_violation: PIPELINE_STATUS marker missing" in rec["diagnostics"]
        )

    def test_skill_without_markers_does_not_retry(self, tmp_path: Path) -> None:
        """Issue #9188: skills without status_markers are unchanged."""
        from .skill_helpers import _make_skill_meta

        meta = _make_skill_meta("plain-skill", tmp_path)
        ok, msg, calls = self._run_marker_job(
            tmp_path,
            meta=meta,
            enqueue_returns=[(True, "no marker")],
        )
        assert ok is True
        assert msg == "no marker"
        assert len(calls) == 1

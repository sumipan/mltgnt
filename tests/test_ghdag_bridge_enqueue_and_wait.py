"""run_job integration tests for ghdag_bridge (exec.jsonl shape, permission, idempotency)."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
from ghdag.llm import Permission

from mltgnt.bridges.ghdag_bridge import run_job
from mltgnt.skill.outcome import Outcome
from tests.ghdag_bridge_helpers import _WAIT, _make_jobs_dir, _task_result


class TestRunJobJsonlIntegration:
    """exec.jsonl Write to valid JSON Integrated testing to ensure that."""

    def _run(self, tmp_path: Path, *, engine: str = "cursor", model: str = "auto",
             wait_return=None) -> Path:
        jobs_dir = _make_jobs_dir(tmp_path)
        if wait_return is None:
            done_dir = jobs_dir / "done"
            done_dir.mkdir()
            wait_return = _task_result("result content")

        with patch(_WAIT, return_value=wait_return):
            # We only observe exec.jsonl content here.
            run_job(
                prompt="test prompt",
                engine=engine,
                model=model,
                timeout=5.0,
                idempotency_key="scheduler:test_job:2026-05-08T00:00:00+09:00",
                jobs_dir=jobs_dir,
                exec_done_dir=jobs_dir / "done",
            )

        return jobs_dir / "exec.jsonl"

    def test_exec_jsonl_all_lines_valid_json(self, tmp_path):
        """run_job Home exec.jsonl All lines to write valid JSON."""
        exec_jsonl = self._run(tmp_path)
        lines = [ln for ln in exec_jsonl.read_text().splitlines() if ln.strip()]
        assert len(lines) >= 1, "exec.jsonl s are not written"
        for line in lines:
            try:
                json.loads(line)
            except json.JSONDecodeError as e:
                pytest.fail(f"Invalid JSON line in exec.jsonl: {line!r}\n{e}")

    def test_exec_jsonl_no_comment_lines(self, tmp_path):
        """exec.jsonl Home # does not include lines starting with the idemic key line in the text format."""
        exec_jsonl = self._run(tmp_path)
        for line in exec_jsonl.read_text().splitlines():
            assert not line.startswith("#"), f"comment line found: {line!r}"

    def test_exec_jsonl_record_has_required_fields(self, tmp_path):
        """Write JSON Record uuid / command / result_path exist."""
        exec_jsonl = self._run(tmp_path)
        lines = [ln for ln in exec_jsonl.read_text().splitlines() if ln.strip()]
        record = json.loads(lines[0])
        assert "uuid" in record
        assert "command" in record
        assert "result_path" in record

    def test_exec_jsonl_idempotency_key_in_record_not_comment(self, tmp_path):
        """idempotency_key Home JSON It is embedded as a field and cannot be written as a comment line."""
        exec_jsonl = self._run(tmp_path)
        content = exec_jsonl.read_text()
        assert '"idempotency_key"' in content
        assert "# idempotency:" not in content

    def test_exec_jsonl_cursor_engine_command_format(self, tmp_path):
        """cursor Engine command Home agent -p < order_path TypeTEXT_ONLY default)."""
        exec_jsonl = self._run(tmp_path, engine="cursor")
        lines = [ln for ln in exec_jsonl.read_text().splitlines() if ln.strip()]
        record = json.loads(lines[0])
        assert "agent" in record["command"]
        assert "-p" in record["command"]
        assert "--force" not in record["command"]

    def test_exec_jsonl_claude_engine_command_format(self, tmp_path):
        """claude Engine command Home claude -p ... TypeTEXT_ONLY default)."""
        exec_jsonl = self._run(tmp_path, engine="claude", model="claude-sonnet-4-6")
        lines = [ln for ln in exec_jsonl.read_text().splitlines() if ln.strip()]
        record = json.loads(lines[0])
        assert "claude" in record["command"]
        assert "--dangerously-skip-permissions" not in record["command"]
        assert "--permission-mode default" in record["command"]

    def test_run_job_codex_without_permission_uses_text_only(self, tmp_path):
        """Issue #9187 AC2: omitted permission applies codex text_only preset."""
        jobs_dir = _make_jobs_dir(tmp_path)
        (jobs_dir / "done").mkdir()
        with patch(_WAIT, return_value=_task_result("")):
            try:
                run_job(
                    prompt="codex probe",
                    engine="codex",
                    model=None,
                    timeout=5.0,
                    idempotency_key=f"codex:tts:{uuid.uuid4()}",
                    jobs_dir=jobs_dir,
                    exec_done_dir=jobs_dir / "done",
                )
            except (StopIteration, OSError):
                pass

        lines = [
            ln for ln in (jobs_dir / "exec.jsonl").read_text().splitlines() if ln.strip()
        ]
        record = json.loads(lines[0])
        command = record["command"]
        assert "--dangerously-bypass-approvals-and-sandbox" not in command
        annotations = record.get("annotations") or {}
        assert annotations.get("safe_default_preset") == "text_only"

    def test_run_job_shell_without_permission_adds_no_flags(self, tmp_path):
        """Issue #9187 AC3: shell jobs omit permission flags when permission is omitted."""
        jobs_dir = _make_jobs_dir(tmp_path)
        (jobs_dir / "done").mkdir()
        with patch(_WAIT, return_value=_task_result("")):
            try:
                run_job(
                    prompt="shell probe",
                    engine="shell",
                    model="bash",
                    timeout=5.0,
                    idempotency_key=f"shell:tts:{uuid.uuid4()}",
                    jobs_dir=jobs_dir,
                    exec_done_dir=jobs_dir / "done",
                )
            except (StopIteration, OSError):
                pass

        lines = [
            ln for ln in (jobs_dir / "exec.jsonl").read_text().splitlines() if ln.strip()
        ]
        record = json.loads(lines[0])
        command = record["command"]
        assert command.startswith("bash -o pipefail ")
        order_path = command[len("bash -o pipefail ") :]
        assert order_path.endswith(".md")
        assert " -" not in order_path
        assert command == f"bash -o pipefail {order_path}"

    def test_idempotency_prevents_duplicate_submission(self, tmp_path):
        """Same idempotency_key Home 2 Contact Us exec.jsonl No more lines."""
        jobs_dir = _make_jobs_dir(tmp_path)
        key = "scheduler:journal_review:2026-05-08T23:00:00+09:00"

        for _ in range(2):
            try:
                with patch(_WAIT, return_value=_task_result("")):
                    run_job(
                        prompt="prompt",
                        engine="cursor",
                        model="auto",
                        timeout=5.0,
                        idempotency_key=key,
                        jobs_dir=jobs_dir,
                        exec_done_dir=jobs_dir / "done",
                    )
            except (StopIteration, OSError):
                pass

        exec_jsonl = jobs_dir / "exec.jsonl"
        lines = [ln for ln in exec_jsonl.read_text().splitlines() if ln.strip()]
        # Second call should be a no-op due to idempotency
        assert len(lines) == 1, (
            f"idempotency not working: {len(lines)} lines written"
        )




class TestRunJobPermissionPassThrough:
    """ghdag Permission values pass through run_job to StepConfig."""

    def test_run_job_passes_permission_value_to_the_command(self, tmp_path):
        """Ref #7429: Permission.allowed_tools appear in exec.jsonl command (claude)."""
        jobs_dir = _make_jobs_dir(tmp_path)
        (jobs_dir / "done").mkdir()
        perm = Permission(allowed_tools=("Read", "Bash(ls:*)"))

        with patch(_WAIT, return_value=_task_result("")):
            try:
                run_job(
                    prompt="permission probe",
                    engine="claude",
                    model="claude-sonnet-4-6",
                    timeout=5.0,
                    idempotency_key=f"perm:wait:{uuid.uuid4()}",
                    jobs_dir=jobs_dir,
                    exec_done_dir=jobs_dir / "done",
                    permission=perm,
                )
            except (StopIteration, OSError):
                pass

        lines = [
            ln for ln in (jobs_dir / "exec.jsonl").read_text().splitlines() if ln.strip()
        ]
        assert len(lines) == 1
        command = json.loads(lines[0])["command"]
        assert "Read" in command
        assert "Bash(ls:*)" in command




class TestRunJobOutcomes:
    def test_success_returns_ok_body(self, tmp_path):
        jobs_dir = _make_jobs_dir(tmp_path)
        (jobs_dir / "done").mkdir()
        with patch(_WAIT, return_value=_task_result("hello")):
            outcome = run_job(
                "p", "cursor", "auto", 5.0, f"k:{uuid.uuid4()}", jobs_dir, jobs_dir / "done"
            )
        assert outcome == Outcome.ok("hello")

    def test_duplicate_key_is_skipped(self, tmp_path):
        jobs_dir = _make_jobs_dir(tmp_path)
        (jobs_dir / "done").mkdir()
        key = f"k:{uuid.uuid4()}"
        with patch(_WAIT, return_value=_task_result("hello")):
            run_job("p", "cursor", "auto", 5.0, key, jobs_dir, jobs_dir / "done")
            second = run_job("p", "cursor", "auto", 5.0, key, jobs_dir, jobs_dir / "done")
        assert second == Outcome.skipped("DUPLICATE")

    def test_trailing_skipped_status_line_is_skipped(self, tmp_path):
        jobs_dir = _make_jobs_dir(tmp_path)
        (jobs_dir / "done").mkdir()
        with patch(_WAIT, return_value=_task_result("nothing\nPIPELINE_STATUS: SKIPPED")):
            outcome = run_job(
                "p", "cursor", "auto", 5.0, f"k:{uuid.uuid4()}", jobs_dir, jobs_dir / "done"
            )
        assert outcome == Outcome.skipped("SKIPPED")

    def test_trailing_invalid_state_status_line_is_failed(self, tmp_path):
        jobs_dir = _make_jobs_dir(tmp_path)
        (jobs_dir / "done").mkdir()
        with patch(
            _WAIT, return_value=_task_result("blocked\nPIPELINE_STATUS: INVALID_STATE")
        ):
            outcome = run_job(
                "p", "cursor", "auto", 5.0, f"k:{uuid.uuid4()}", jobs_dir, jobs_dir / "done"
            )
        assert outcome == Outcome.failed("INVALID_STATE", "blocked")

    def test_middle_status_text_is_left_in_body(self, tmp_path):
        jobs_dir = _make_jobs_dir(tmp_path)
        (jobs_dir / "done").mkdir()
        body = "PIPELINE_STATUS: INVALID_STATE\nstill fine"
        with patch(_WAIT, return_value=_task_result(body)):
            outcome = run_job(
                "p", "cursor", "auto", 5.0, f"k:{uuid.uuid4()}", jobs_dir, jobs_dir / "done"
            )
        assert outcome == Outcome.ok(body)

    def test_failed_exit_carries_code(self, tmp_path):
        jobs_dir = _make_jobs_dir(tmp_path)
        (jobs_dir / "done").mkdir()
        with patch(
            _WAIT,
            return_value=_task_result(
                "", outcome="failed_exit", done="1", output_tail="tail text"
            ),
        ):
            outcome = run_job(
                "p", "cursor", "auto", 5.0, f"k:{uuid.uuid4()}", jobs_dir, jobs_dir / "done"
            )
        assert outcome.outcome == "failed"
        assert outcome.code == "FAILED_EXIT"
        assert "tail text" in outcome.detail

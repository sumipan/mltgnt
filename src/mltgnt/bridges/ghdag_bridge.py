"""mltgnt.bridges.ghdag_bridge — wrapper around TaskQueue + ghdag ``wait_result``.

Called from scheduler action: skill; keeps order/result files and exposes
a structured ``Outcome`` interface (``run_job`` / ``run_job_with_reply``).
"""
from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ghdag.dag import (
    DONE_RESUME_FAILED,
    DONE_RESUME_UNAVAILABLE_PREFIX,
    request_cancel,
)
from ghdag.llm import Permission
from ghdag.pipeline import OrderBuilder

from mltgnt.skill.outcome import Outcome

__all__ = [
    "Permission",
    "RESUME_UNAVAILABLE",
    "ResumeRun",
    "fanout_children_count",
    "run_job",
    "run_job_with_reply",
    "strip_reply_block",
]

_log = logging.getLogger(__name__)


_task_listener_callback: ContextVar[Callable[["EnqueuedTask"], None] | None] = ContextVar(
    "_task_listener_callback", default=None
)

_resume_run_var: ContextVar["ResumeRun | None"] = ContextVar("_resume_run_var", default=None)


@dataclass(frozen=True)
class EnqueuedTask:
    """Metadata for a task just enqueued by ``run_job_with_reply``."""

    uuid: str
    jobs_dir: Path
    exec_done_dir: Path
    deadline: float


@contextmanager
def task_listener(callback: Callable[[EnqueuedTask], None]) -> Iterator[None]:
    """While active, ``run_job_with_reply`` notifies ``callback`` after enqueue."""
    token = _task_listener_callback.set(callback)
    try:
        yield
    finally:
        _task_listener_callback.reset(token)


@dataclass
class ResumeRun:
    from_task: str | None
    task_uuid: str | None = None
    resumed: bool = False
    resume_error: str | None = None


def current_resume_run() -> ResumeRun | None:
    return _resume_run_var.get()


@contextmanager
def resume_context(from_task: str | None) -> Iterator[ResumeRun]:
    run = ResumeRun(from_task=from_task)
    token = _resume_run_var.set(run)
    try:
        yield run
    finally:
        _resume_run_var.reset(token)


RESUME_UNAVAILABLE = DONE_RESUME_UNAVAILABLE_PREFIX.rstrip(":")


def _resume_error_from_done(done: str) -> str | None:
    if done.startswith(DONE_RESUME_UNAVAILABLE_PREFIX) or done == RESUME_UNAVAILABLE:
        return RESUME_UNAVAILABLE
    if done.startswith(DONE_RESUME_FAILED):
        return DONE_RESUME_FAILED
    return None


def strip_reply_block(text: str) -> str:
    """Return skill body text without a trailing ghdag reply block, trimmed."""
    from ghdag.dag import ReplyBlockError, split_reply_block

    try:
        body, _block = split_reply_block(text)
    except ReplyBlockError:
        body = text
    return body.strip()


def _scheduler_audit_context(
    correlation_id: str | None,
    parent_correlation_id: str | None,
    request_id: str | None = None,
):
    """AuditContext for mltgnt-scheduler. Omit parent_correlation_id on ghdag < v0.25.5."""
    from ghdag.pipeline import AuditContext

    kwargs: dict = {
        "source": "mltgnt-scheduler",
        "correlation_id": correlation_id,
        "request_id": request_id,
    }
    if parent_correlation_id is not None:
        kwargs["parent_correlation_id"] = parent_correlation_id
    return AuditContext(**kwargs)


_FINAL_RESPONSE_RULE_SUFFIX = (
    "\n\n## Final response\n\n"
    "Write the complete user-facing response in your final assistant message. "
    "Earlier assistant messages are not delivered to the user. "
    "After using tools, do not end with only a verification note."
)


def _with_final_response_rule(prompt: str, engine: str) -> str:
    if engine == "shell":
        return prompt
    return prompt + _FINAL_RESPONSE_RULE_SUFFIX


class _FinalResponseRuleOrderBuilder:
    """Delegate to an inner builder after appending the final-response rule once."""

    def __init__(self, inner: OrderBuilder, engine: str) -> None:
        self._inner = inner
        self._engine = engine

    def build_order(self, step_id: str, context: dict[str, str]) -> str:
        return self._inner.build_order(
            _with_final_response_rule(step_id, self._engine),
            context,
        )


class _VerbatimOrderBuilder:
    """Return the template string unchanged (no ``string.Template`` pass)."""

    def build_order(self, step_id: str, context: dict[str, str]) -> str:
        del context
        return step_id


def _task_timeout_submit_kwargs(task_timeout_sec: float | None) -> dict:
    """Build api.enqueue kwargs carrying annotations.timeout_sec when set."""
    if task_timeout_sec is None:
        return {}
    return {"metadata": {"timeout_sec": task_timeout_sec}}


def _request_cancel(exec_done_dir: Path, step_uuid: str) -> str | None:
    """Ask ghdag to cancel a task; ghdag writes the ``<jobs>/cancel/<uuid>`` marker.

    The DAG engine picks the marker up on each loop (also after a queued task
    starts). Return None on success, or the error text on OSError.
    """
    try:
        request_cancel(Path(exec_done_dir).parent, step_uuid)
    except OSError as exc:
        return str(exc)
    return None


def _timeout_message(timeout: float, exec_done_dir: Path, step_uuid: str) -> str:
    """Request cancel for a timed-out task and build the timeout message."""
    msg = f"timeout ({timeout}s)"
    if not step_uuid:
        return msg
    err = _request_cancel(exec_done_dir, step_uuid)
    if err is not None:
        msg += f"; cancel failed: {err}"
    return msg


def _task_outcome_to_code(outcome: str, reply: Any | None) -> str:
    if outcome == "failed_exit":
        return "FAILED_EXIT"
    if outcome == "empty_result":
        return "EMPTY_RESULT"
    if outcome == "engine_error":
        return "ENGINE_ERROR"
    if outcome == "rejected" or (reply is not None and reply.status == "rejected"):
        return "REJECTED"
    return "OTHER"


def _failed_detail_from_task(tr) -> str:
    parts: list[str] = []
    if tr.output_tail:
        parts.append(tr.output_tail)
    if tr.done:
        parts.append(tr.done.strip().splitlines()[0].strip())
    if tr.stderr_path:
        parts.append(tr.stderr_path)
    return "\n".join(p for p in parts if p)


def _step_config_optional_cwd(engine: str) -> dict[str, str]:
    if engine == "shell":
        return {}
    from mltgnt.config import get_host_roots

    roots = get_host_roots()
    if roots is None:
        return {}
    return {"cwd": str(roots.notes.resolve())}


def _wait_job_with_reply(
    step_uuid: str,
    jobs_dir: Path,
    exec_done_dir: Path,
    timeout: float,
) -> tuple[Outcome, Any | None, Any | None]:
    """Wait for ``step_uuid`` and map ghdag task result to Outcome (+ reply when present).

    Trailing ``PIPELINE_STATUS`` lines of a successful body are stripped and mapped
    onto the Outcome here, once, for every caller.
    """
    from ghdag.pipeline import wait_result

    try:
        tr = wait_result(exec_done_dir, jobs_dir, step_uuid, timeout=timeout)
    except TimeoutError:
        return (
            Outcome.failed(
                "TIMEOUT",
                _timeout_message(timeout, exec_done_dir, step_uuid),
            ),
            None,
            None,
        )

    if tr.outcome == "success":
        return _apply_status_lines(Outcome.ok(tr.final_body)), tr.reply, tr

    code = _task_outcome_to_code(tr.outcome, tr.reply)
    return Outcome.failed(code, _failed_detail_from_task(tr)), tr.reply, tr


def wait_job(
    uuid: str,
    jobs_dir: Path,
    exec_done_dir: Path,
    timeout: float,
) -> Outcome:
    """Wait for an enqueued task; same Outcome mapping as ``run_job`` (incl. status lines)."""
    return _wait_job_with_reply(uuid, jobs_dir, exec_done_dir, timeout)[0]


def run_job_with_reply(
    prompt: str,
    engine: str,
    model: str | None,
    timeout: float,
    idempotency_key: str,
    jobs_dir: Path,
    exec_done_dir: Path,
    correlation_id: str | None = None,
    parent_correlation_id: str | None = None,
    request_id: str | None = None,
    permission: str | Permission | None = None,
    order_builder: OrderBuilder | None = None,
    task_timeout_sec: float | None = None,
    env_passthrough: Sequence[str] = (),
    skip_if_paused: bool = False,
) -> tuple[Outcome, Any | None]:
    """Enqueue one order, wait via ghdag ``wait_result``, return Outcome and reply.

    Trailing ``PIPELINE_STATUS`` lines are stripped and mapped onto the Outcome
    exactly as in ``run_job`` and ``wait_job``.
    """
    from ghdag import EnginePausedError
    from ghdag.io import extract_uuid
    from ghdag.pipeline import TaskQueue
    from ghdag.workflow import StepConfig

    inner_builder = order_builder or _VerbatimOrderBuilder()
    api = TaskQueue(
        state_dir=jobs_dir / ".pipeline-state",
        exec_jsonl_path=jobs_dir / "exec.jsonl",
        order_builder=_FinalResponseRuleOrderBuilder(inner_builder, engine),
        queue_dir=str(jobs_dir),
    )

    if not api.check_idempotency(idempotency_key):
        return Outcome.skipped("DUPLICATE"), None

    base_context: dict[str, str] = {"workflow_name": "scheduler"}

    resume_run = current_resume_run()
    resume_from_task: str | None = None
    resume_required = False
    if resume_run is not None and resume_run.from_task:
        resume_from_task = resume_run.from_task
        resume_required = True

    env_names = list(env_passthrough)
    optional_cwd = _step_config_optional_cwd(engine)
    if optional_cwd:
        skill_step = StepConfig(
            id="skill",
            template=prompt,
            engine=engine,
            model=model or "",
            permission=permission,
            cwd=optional_cwd["cwd"],
            resume_from_task=resume_from_task,
            resume_required=resume_required,
            env_passthrough=env_names,
            skip_if_paused=skip_if_paused,
        )
    else:
        skill_step = StepConfig(
            id="skill",
            template=prompt,
            engine=engine,
            model=model or "",
            permission=permission,
            resume_from_task=resume_from_task,
            resume_required=resume_required,
            env_passthrough=env_names,
            skip_if_paused=skip_if_paused,
        )

    try:
        exec_lines = api.enqueue(
            [
                skill_step
            ],
            base_context=base_context,
            idempotency_key=idempotency_key,
            audit_context=_scheduler_audit_context(
                correlation_id, parent_correlation_id, request_id
            ),
            **_task_timeout_submit_kwargs(task_timeout_sec),
        )
    except EnginePausedError as err:
        engines = err.engines
        reason = err.reason
        resume_at = err.resume_at
        _log.warning(
            "[ghdag_bridge] skip enqueue: engine paused engines=%s reason=%s resume_at=%s",
            engines,
            reason,
            resume_at,
        )
        return Outcome.skipped("ENGINE_PAUSED"), None

    skill_line = next(
        line for line in exec_lines
        if not line.startswith("#") and line.strip()
    )
    step_uuid = extract_uuid(skill_line)
    if step_uuid is None:
        return Outcome.failed("OTHER", f"UUID not found in exec_line: {skill_line!r}"), None
    if resume_run is not None:
        resume_run.task_uuid = step_uuid

    listener = _task_listener_callback.get()
    if listener is not None:
        try:
            listener(
                EnqueuedTask(
                    uuid=step_uuid,
                    jobs_dir=jobs_dir,
                    exec_done_dir=exec_done_dir,
                    deadline=time.time() + timeout,
                )
            )
        except Exception:
            _log.exception("[ghdag_bridge] task_listener callback failed uuid=%s", step_uuid)

    outcome, reply, tr = _wait_job_with_reply(step_uuid, jobs_dir, exec_done_dir, timeout)
    if resume_run is not None and tr is not None:
        resume_run.resumed = bool(getattr(tr, "resumed", False))
        if tr.done:
            resume_run.resume_error = _resume_error_from_done(tr.done.strip())
    return outcome, reply


def run_job(
    prompt: str,
    engine: str,
    model: str | None,
    timeout: float,
    idempotency_key: str,
    jobs_dir: Path,
    exec_done_dir: Path,
    correlation_id: str | None = None,
    parent_correlation_id: str | None = None,
    request_id: str | None = None,
    permission: str | Permission | None = None,
    order_builder: OrderBuilder | None = None,
    task_timeout_sec: float | None = None,
) -> Outcome:
    """Enqueue one order and wait; return structured Outcome without reply metadata.

    Equals ``run_job_with_reply(...)[0]``; trailing ``PIPELINE_STATUS`` lines are
    stripped the same way in ``run_job``, ``run_job_with_reply`` and ``wait_job``.
    """
    return run_job_with_reply(
        prompt,
        engine,
        model,
        timeout,
        idempotency_key,
        jobs_dir,
        exec_done_dir,
        correlation_id=correlation_id,
        parent_correlation_id=parent_correlation_id,
        request_id=request_id,
        permission=permission,
        order_builder=order_builder,
        task_timeout_sec=task_timeout_sec,
    )[0]


def _apply_status_lines(outcome: Outcome) -> Outcome:
    """Strip trailing ``PIPELINE_STATUS`` lines and map the status word onto the Outcome."""
    if outcome.outcome != "ok":
        return outcome
    from mltgnt.skill.signals import outcome_for_status, split_status_lines

    split = split_status_lines(outcome.body, [])
    return outcome_for_status(split.body, split.status)


def fanout_children_count(msg: str) -> int | None:
    """Return the number of fan-out children ghdag would spawn from *msg*, or None.

    Uses the public ``ghdag.dag.parse_fanout_spec`` (the same parser ghdag uses to
    spawn children) instead of importing ghdag internals. Invalid reply blocks /
    fan-out specs return None (ghdag fails the parent itself in that case).
    """
    import tempfile

    from ghdag.dag import parse_fanout_spec

    with tempfile.TemporaryDirectory() as tmp:
        result_path = os.path.join(tmp, "result.md")
        with open(result_path, "w", encoding="utf-8") as f:
            f.write(msg)
        try:
            spec = parse_fanout_spec(result_path)
        except Exception:  # ReplyBlockError / FanoutError (ghdag ConfigError)
            return None
    if spec is None or not spec.children:
        return None
    return len(spec.children)

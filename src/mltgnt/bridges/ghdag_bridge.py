"""mltgnt.bridges.ghdag_bridge — wrapper around TaskQueue + ghdag ``wait_result``.

Called from scheduler action: skill; keeps order/result files and exposes
a structured ``Outcome`` interface (``run_job`` / ``run_dag``).
"""
from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ghdag.llm import Permission
from ghdag.pipeline import OrderBuilder

from mltgnt.exceptions import MltgntError
from mltgnt.skill.models import SkillMatchResult, SkillMeta
from mltgnt.skill.outcome import Outcome

_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


@dataclass
class DagStep:
    """Definition of one step passed to run_dag."""

    id: str
    prompt: str
    engine: str
    model: str | None = None
    depends: list[str] = field(default_factory=list)
    context: dict[str, str] = field(default_factory=dict)
    skill_name: str | None = None


class SkillIOTypeError(MltgntError, TypeError):
    """Pipe type mismatch detected by compose-time typecheck."""

    code = "SKILL_IO_TYPE_MISMATCH"


def strip_reply_block(text: str) -> str:
    """Return skill body text without a trailing ghdag reply block, trimmed."""
    from ghdag.dag import ReplyBlockError, split_reply_block

    try:
        body, _block = split_reply_block(text)
    except ReplyBlockError:
        body = text
    return body.strip()


def compose_pipeline(
    match_results: list[SkillMatchResult],
    *,
    engine: str,
    model: str | None = None,
) -> list[DagStep]:
    """Convert a SkillMatchResult sequence into a linear DagStep pipe.

    - ValueError if any element has decisive is None
    - step_id is ``pipe_{i}_{skill_name}``; depends is the prior step_id
    - skill_io: for v1 downstream, if consumes.producer mismatches the prior
      skill name, raise SkillIOTypeError (fail fast before writing exec.jsonl).
      Skip for legacy.
    """
    if not match_results:
        raise ValueError("match_results must not be empty")

    steps: list[DagStep] = []
    for i, result in enumerate(match_results):
        if result.decisive is None:
            raise ValueError(
                f"compose_pipeline: match_results[{i}].decisive is None "
                f"(rationale={result.rationale!r})"
            )
        meta = result.decisive
        skill_name = meta.name

        if i > 0 and meta.skill_io == "v1" and meta.consumes:
            prev = match_results[i - 1].decisive
            assert prev is not None  # validated on prior iteration
            prev_name = prev.name
            if not any(req.producer == prev_name for req in meta.consumes):
                expected = ", ".join(req.producer for req in meta.consumes)
                raise SkillIOTypeError(
                    "SkillIOTypeError: pipe type mismatch in compose_pipeline "
                    f"step pipe_{i}_{skill_name} (skill: {skill_name})\n"
                    f"  field: producer\n"
                    f"  expected producer: {expected}\n"
                    f"  actual upstream skill: {prev_name}"
                )

        depends = [steps[i - 1].id] if i > 0 else []
        steps.append(
            DagStep(
                id=f"pipe_{i}_{skill_name}",
                prompt=result.arguments,
                engine=engine,
                model=model,
                depends=depends,
                skill_name=skill_name,
            )
        )
    return steps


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


def _topological_sort(steps: list[DagStep]) -> list[DagStep]:
    """Topological sort via Kahn's algorithm. Raise ValueError on cycles."""
    step_map = {s.id: s for s in steps}
    in_degree = {s.id: 0 for s in steps}
    adjacency: dict[str, list[str]] = {s.id: [] for s in steps}
    for step in steps:
        for dep_id in step.depends:
            if dep_id not in step_map:
                raise ValueError(f"Unknown dependency: {dep_id!r}")
            adjacency[dep_id].append(step.id)
            in_degree[step.id] += 1
    queue = [sid for sid, deg in in_degree.items() if deg == 0]
    result: list[DagStep] = []
    while queue:
        node = queue.pop(0)
        result.append(step_map[node])
        for neighbor in adjacency[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)
    if len(result) < len(steps):
        raise ValueError("circular dependency detected")
    return result


def _format_typecheck_error(
    downstream: DagStep,
    downstream_meta: SkillMeta,
    upstream: DagStep | None,
    upstream_meta: SkillMeta | None,
    *,
    field: str,
    expected: str,
    actual: str,
    consume_index: int | None = None,
) -> str:
    lines = [
        "SkillIOTypeError: pipe type mismatch in DAG step "
        f"'{downstream.id}' (skill: {downstream.skill_name})",
    ]
    if upstream is not None and upstream_meta is not None:
        lines.append(
            f"  upstream: '{upstream.id}' (skill: {upstream.skill_name})"
        )
    if consume_index is not None:
        lines.append(f"  field: {field}")
        lines.append(f"  expected: {expected} (downstream consumes[{consume_index}])")
        lines.append(f"  actual: {actual}")
        if upstream_meta is not None:
            lines.append(
                "  fix: align content_type in "
                f"skills/{upstream_meta.name}/SKILL.md produces section"
            )
        lines.append("  or: set skill_io: legacy on downstream to skip typecheck")
    else:
        lines.append(f"  field: {field}")
        lines.append(f"  expected producer: {expected}")
        lines.append(f"  actual upstream skill: {actual}")
    return "\n".join(lines)


def typecheck_dag(
    steps: list[DagStep],
    skills: dict[str, SkillMeta],
) -> None:
    """Validate produces/consumes type alignment on DAG edges.

    Raise SkillIOTypeError on mismatch.
    Skip steps with skill_name None or missing from skills.
    Also skip downstream with skill_io "legacy".
    """
    step_map = {s.id: s for s in steps}

    for downstream in steps:
        if downstream.skill_name is None or downstream.skill_name not in skills:
            continue
        downstream_meta = skills[downstream.skill_name]
        if downstream_meta.skill_io != "v1":
            continue

        if not downstream_meta.consumes:
            print(
                f"WARN: v1 skill '{downstream_meta.name}' (step '{downstream.id}') "
                "participates in pipe but declares no consumes",
                file=sys.stderr,
            )
            continue

        for i, req in enumerate(downstream_meta.consumes):
            resolvable: list[tuple[DagStep, SkillMeta]] = []
            for dep_id in downstream.depends:
                dep = step_map.get(dep_id)
                if dep is None or dep.skill_name is None or dep.skill_name not in skills:
                    continue
                resolvable.append((dep, skills[dep.skill_name]))

            upstream_step: DagStep | None = None
            upstream_meta: SkillMeta | None = None
            for dep, meta in resolvable:
                if meta.name == req.producer:
                    upstream_step = dep
                    upstream_meta = meta
                    break

            if upstream_step is None or upstream_meta is None:
                if not resolvable:
                    continue
                msg = _format_typecheck_error(
                    downstream,
                    downstream_meta,
                    None,
                    None,
                    field="producer",
                    expected=req.producer,
                    actual="(no matching upstream in depends)",
                    consume_index=i,
                )
                raise SkillIOTypeError(msg)

            upstream_produces = upstream_meta.produces
            actual_ct = (
                upstream_produces.content_type
                if upstream_produces is not None
                else "text/markdown"
            )
            if req.content_type != actual_ct:
                msg = _format_typecheck_error(
                    downstream,
                    downstream_meta,
                    upstream_step,
                    upstream_meta,
                    field="content_type",
                    expected=req.content_type,
                    actual=f"{actual_ct} (upstream produces.content_type)",
                    consume_index=i,
                )
                raise SkillIOTypeError(msg)


def _task_timeout_submit_kwargs(task_timeout_sec: float | None) -> dict:
    """Build api.enqueue kwargs carrying annotations.timeout_sec when set."""
    if task_timeout_sec is None:
        return {}
    return {"metadata": {"timeout_sec": task_timeout_sec}}


def _request_cancel(exec_done_dir: Path, step_uuid: str) -> str | None:
    """Ask ghdag to cancel a task by writing ``<jobs>/cancel/<uuid>``.

    The DAG engine picks the marker up on each loop (also after a queued task
    starts). Return None on success, or the error text on OSError.
    """
    try:
        cancel_dir = Path(exec_done_dir).parent / "cancel"
        cancel_dir.mkdir(parents=True, exist_ok=True)
        (cancel_dir / step_uuid).write_text("", encoding="utf-8")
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
    context: dict[str, str] | None = None,
) -> tuple[Outcome, Any | None]:
    """Enqueue one order, wait via ghdag ``wait_result``, return Outcome and reply.

    ``context`` is layered over the base context (``workflow_name``); ``run_dag``
    uses it to hand the previous step's result to the next step.
    """
    from ghdag.pipeline import InlineOrderBuilder, TaskQueue, wait_result
    from ghdag.workflow import StepConfig

    api = TaskQueue(
        state_dir=jobs_dir / ".pipeline-state",
        exec_jsonl_path=jobs_dir / "exec.jsonl",
        order_builder=order_builder or InlineOrderBuilder(),
        queue_dir=str(jobs_dir),
    )

    if not api.check_idempotency(idempotency_key):
        return Outcome.skipped("DUPLICATE"), None

    base_context: dict[str, str] = {"workflow_name": "scheduler"}
    if context:
        base_context.update(context)

    exec_lines = api.enqueue(
        [
            StepConfig(
                id="skill",
                template=prompt,
                engine=engine,
                model=model or "",
                permission=permission,
            )
        ],
        base_context=base_context,
        idempotency_key=idempotency_key,
        audit_context=_scheduler_audit_context(
            correlation_id, parent_correlation_id, request_id
        ),
        **_task_timeout_submit_kwargs(task_timeout_sec),
    )

    skill_line = next(
        line for line in exec_lines
        if not line.startswith("#") and line.strip()
    )
    m = _UUID_RE.search(skill_line)
    if not m:
        return Outcome.failed("OTHER", f"UUID not found in exec_line: {skill_line!r}"), None
    step_uuid = m.group(0)

    try:
        tr = wait_result(exec_done_dir, jobs_dir, step_uuid, timeout=timeout)
    except TimeoutError:
        return (
            Outcome.failed(
                "TIMEOUT",
                _timeout_message(timeout, exec_done_dir, step_uuid),
            ),
            None,
        )

    if tr.outcome == "success":
        return Outcome.ok(tr.body), tr.reply

    code = _task_outcome_to_code(tr.outcome, tr.reply)
    return Outcome.failed(code, _failed_detail_from_task(tr)), tr.reply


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
    """Enqueue one order and wait; return structured Outcome without reply metadata."""
    outcome, _reply = run_job_with_reply(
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
    )
    return _apply_status_lines(outcome)


def _apply_status_lines(outcome: Outcome) -> Outcome:
    """Map a trailing ``PIPELINE_STATUS: SKIPPED`` / ``INVALID_STATE`` onto the Outcome."""
    if outcome.outcome != "ok":
        return outcome
    from mltgnt.skill.signals import split_status_lines

    split = split_status_lines(outcome.body, [])
    if split.status == "SKIPPED":
        return Outcome.skipped("SKIPPED")
    if split.status == "INVALID_STATE":
        return Outcome.failed("INVALID_STATE", split.body)
    return outcome


def run_dag(
    steps: list[DagStep],
    timeout: float,
    idempotency_key: str,
    jobs_dir: Path,
    exec_done_dir: Path,
    *,
    correlation_id: str | None = None,
    parent_correlation_id: str | None = None,
    request_id: str | None = None,
    skills: dict[str, SkillMeta] | None = None,
    permission: str | Permission | None = None,
    order_builder: OrderBuilder | None = None,
    task_timeout_sec: float | None = None,
) -> list[Outcome]:
    """Run DAG steps in dependency order, one ``run_job_with_reply`` at a time.

    ``timeout`` is one budget for the whole DAG; the remaining time is handed to
    each next step. The first step uses ``idempotency_key`` as is; later steps use
    ``<idempotency_key>:<step id>``.

    A successful step's output goes through ``split_status_lines``: the body and
    the trailing ``PIPELINE_STATUS`` word are handed to dependents as
    ``<step id>_result`` and ``<step id>_pipeline_status``. ``SKIPPED`` becomes
    ``Outcome.skipped("SKIPPED")``; ``INVALID_STATE`` becomes
    ``Outcome.failed("INVALID_STATE", body)``.

    Returns:
        One ``Outcome`` per input step, in the same order as ``steps``. A step whose
        dependency is not ``ok`` is not run and gets ``failed("DEPENDENCY_FAILED")``.
        When the idempotency key was already submitted, every step is
        ``skipped("DUPLICATE")``.
    """
    if not steps:
        raise ValueError("steps must not be empty")

    from mltgnt.skill.signals import split_status_lines

    sorted_steps = _topological_sort(steps)

    if os.environ.get("SKILL_IO_TYPECHECK") != "0" and skills is not None:
        typecheck_dag(sorted_steps, skills)

    completed_results: dict[str, str] = {}
    pipeline_statuses: dict[str, str] = {}
    outcomes_by_id: dict[str, Outcome] = {}
    start = time.monotonic()

    for index, step in enumerate(sorted_steps):
        if any(
            outcomes_by_id[dep_id].outcome != "ok" for dep_id in step.depends
        ):
            outcomes_by_id[step.id] = Outcome.failed("DEPENDENCY_FAILED")
            continue

        remaining = timeout - (time.monotonic() - start)
        if remaining <= 0:
            outcomes_by_id[step.id] = Outcome.failed(
                "TIMEOUT", f"timeout ({timeout}s)"
            )
            continue

        # Merge context (priority: auto-injected < user-specified)
        step_context: dict[str, str] = {}
        for dep_id in step.depends:
            if dep_id in completed_results:
                step_context[f"{dep_id}_result"] = completed_results[dep_id]
            if dep_id in pipeline_statuses:
                step_context[f"{dep_id}_pipeline_status"] = pipeline_statuses[dep_id]
        step_context.update(step.context)

        outcome, _reply = run_job_with_reply(
            step.prompt,
            step.engine,
            step.model,
            remaining,
            idempotency_key if index == 0 else f"{idempotency_key}:{step.id}",
            jobs_dir,
            exec_done_dir,
            correlation_id=correlation_id,
            parent_correlation_id=parent_correlation_id,
            request_id=request_id,
            permission=permission,
            order_builder=order_builder,
            task_timeout_sec=task_timeout_sec,
            context=step_context,
        )

        if index == 0 and outcome.outcome == "skipped" and outcome.code == "DUPLICATE":
            return [outcome] * len(steps)

        if outcome.code == "TIMEOUT":
            # Report the DAG-wide budget, not the remaining time handed to this step.
            outcome = Outcome.failed(
                "TIMEOUT",
                outcome.detail.replace(
                    f"timeout ({remaining}s)", f"timeout ({timeout}s)", 1
                ),
            )

        if outcome.outcome == "ok":
            split = split_status_lines(outcome.body, [])
            if split.status == "SKIPPED":
                outcome = Outcome.skipped("SKIPPED")
            elif split.status == "INVALID_STATE":
                outcome = Outcome.failed("INVALID_STATE", split.body)
            else:
                completed_results[step.id] = split.body
                if split.status is not None:
                    pipeline_statuses[step.id] = split.status
                outcome = Outcome.ok(split.body, status=split.status)
        outcomes_by_id[step.id] = outcome

    return [outcomes_by_id[step.id] for step in steps]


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

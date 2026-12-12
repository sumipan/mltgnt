"""mltgnt.bridges.ghdag_bridge — wrapper around TaskQueue + wait_for_result.

Called from scheduler action: skill; keeps order/result files and exposes
a (bool, str) interface.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ghdag.dag import ReplyBlockError, parse_reply_block
from ghdag.llm import Permission
from ghdag.files import md_read
from ghdag.pipeline import OrderBuilder

from mltgnt.exceptions import MltgntError
from mltgnt.skill.models import SkillMatchResult, SkillMeta, SkillRunResult
from mltgnt.skill.outcome import Outcome
from mltgnt.skill.runner import write_result_frontmatter

_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_PIPELINE_STATUS_LINE_RE = re.compile(r"^PIPELINE_STATUS:\s*(\S+)\s*$")


@dataclass
class DagStep:
    """Definition of one step passed to enqueue_dag."""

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


def _pipeline_status_from_legacy_lines(content: str) -> str | None:
    """Return the last line-anchored ``PIPELINE_STATUS: <value>`` marker in *content*."""
    found: str | None = None
    for line in content.splitlines():
        m = _PIPELINE_STATUS_LINE_RE.match(line)
        if m:
            found = m.group(1)
    return found


def read_rejected(result_path: str) -> bool:
    """Return True when the result is rejected (reply block or legacy REJECTED: line).

    Reply-block parsing uses ghdag's public parser. When a block is present it takes
    priority over legacy line markers. Invalid reply blocks do not fall back to legacy
    lines (matching former ghdag ``default_check_rejected`` behavior).
    """
    try:
        content = Path(result_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    try:
        block = parse_reply_block(content)
    except ReplyBlockError:
        return False
    if block is not None:
        return block.status == "rejected"
    for line in content.splitlines()[:10]:
        stripped = line.strip()
        if stripped.startswith("REJECTED:"):
            return True
        if stripped.startswith("ACCEPTED"):
            return False
    return False


def strip_reply_block(text: str) -> str:
    """Return skill body text without a trailing ghdag reply block, trimmed."""
    from ghdag.dag import ReplyBlockError, split_reply_block

    try:
        body, _block = split_reply_block(text)
    except ReplyBlockError:
        body = text
    return body.strip()


def read_pipeline_status(result_path: str) -> str | None:
    """Read a result file and return pipeline status for mltgnt DAG propagation.

    Prefer ghdag reply-block parsing when present; otherwise fall back to the last
    ``PIPELINE_STATUS:`` line (legacy skill markers). Missing/unreadable files and
    bodies with no status marker return ``None``.
    """
    from ghdag.dag import check_pipeline_status as ghdag_check_pipeline_status

    status = ghdag_check_pipeline_status(result_path)
    if status is not None:
        return status
    try:
        content = Path(result_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return _pipeline_status_from_legacy_lines(content)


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


def enqueue_dag(
    steps: list[DagStep],
    timeout: float,
    idempotency_key: str,
    jobs_dir: Path,
    exec_done_dir: Path,
    persona_dir: Path | None = None,
    correlation_id: str | None = None,
    parent_correlation_id: str | None = None,
    request_id: str | None = None,
    skills: dict[str, SkillMeta] | None = None,
    permission: str | Permission | None = None,
    order_builder: OrderBuilder | None = None,
    task_timeout_sec: float | None = None,
) -> list[tuple[bool, str]]:
    """Submit multiple steps with dependencies sequentially and wait for all.

    Submit and wait one step at a time; inject prior results into later base_context.

    Args:
        permission: Built-in permission name (a key of ghdag ``PERMISSIONS``) or a
            caller-built ghdag ``Permission`` value (per-job ``allowed_tools`` /
            ``disallowed_tools`` / ``stream`` and so on), applied to every step.
            None: ghdag ``TaskQueue`` applies the ``text_only`` preset (the
            exec.jsonl record carries ``safe_default_applied``). Pass a broader
            preset such as ``dangerous_full_access`` explicitly to widen it.
            Shell engine jobs get no permission flags either way.
        task_timeout_sec: ghdag task execution limit in seconds, applied to every
            step. None uses the host default.

    Returns:
        (bool, str) list in the same order as input steps.
        (True, content)       — step succeeded
        (True, "")            — already submitted (idempotency)
        (False, "timeout Ns") — timeout
        (False, "status: msg") — step failed
        (False, "dependency failed") — upstream step failed
    """
    if not steps:
        raise ValueError("steps must not be empty")

    from ghdag.pipeline import (
        InlineOrderBuilder,
        TaskQueue,
        wait_for_result,
    )
    from ghdag.workflow import StepConfig

    api = TaskQueue(
        state_dir=jobs_dir / ".pipeline-state",
        exec_jsonl_path=jobs_dir / "exec.jsonl",
        order_builder=order_builder or InlineOrderBuilder(),
        queue_dir=str(jobs_dir),
    )

    if not api.check_idempotency(idempotency_key):
        return [(True, "")] * len(steps)

    sorted_steps = _topological_sort(steps)

    if os.environ.get("SKILL_IO_TYPECHECK") != "0" and skills is not None:
        typecheck_dag(sorted_steps, skills)

    submit_kwargs = _task_timeout_submit_kwargs(task_timeout_sec)
    completed_results: dict[str, str] = {}
    pipeline_statuses: dict[str, str] = {}
    failed_steps: set[str] = set()
    results_by_id: dict[str, tuple[bool, str]] = {}
    start = time.monotonic()
    first_submit = True

    for step in sorted_steps:
        if any(dep_id in failed_steps for dep_id in step.depends):
            results_by_id[step.id] = (False, "dependency failed")
            failed_steps.add(step.id)
            continue

        # Merge context (priority: fixed < auto-injected < user-specified)
        base_context: dict[str, str] = {"workflow_name": "scheduler"}
        for dep_id in step.depends:
            if dep_id in completed_results:
                base_context[f"{dep_id}_result"] = completed_results[dep_id]
            if dep_id in pipeline_statuses:
                base_context[f"{dep_id}_pipeline_status"] = pipeline_statuses[dep_id]
        base_context.update(step.context)

        step_config = StepConfig(
            id=step.id,
            template=step.prompt,
            engine=step.engine,
            model=step.model or "",
            depends=[],  # ordering is enforced by enqueue_dag; not needed here
            permission=permission,
        )

        exec_lines = api.enqueue(
            [step_config],
            base_context=base_context,
            idempotency_key=idempotency_key if first_submit else None,
            audit_context=_scheduler_audit_context(
                correlation_id, parent_correlation_id, request_id
            ),
            **submit_kwargs,
        )
        first_submit = False

        data_lines = [ln for ln in exec_lines if not ln.startswith("#") and ln.strip()]
        if not data_lines:
            results_by_id[step.id] = (False, "no exec line returned")
            failed_steps.add(step.id)
            continue

        exec_line = data_lines[0]
        m = _UUID_RE.search(exec_line)
        step_uuid = m.group(0) if m else ""

        remaining = timeout - (time.monotonic() - start)
        if remaining <= 0:
            results_by_id[step.id] = (
                False, _timeout_message(timeout, exec_done_dir, step_uuid)
            )
            failed_steps.add(step.id)
            continue

        try:
            status, first_line = wait_for_result(exec_done_dir, step_uuid, timeout=remaining)
        except TimeoutError:
            results_by_id[step.id] = (
                False, _timeout_message(timeout, exec_done_dir, step_uuid)
            )
            failed_steps.add(step.id)
            continue

        if status == "success":
            result_filename = _extract_result_filename(exec_line)
            try:
                content = md_read(result_filename, repo_root=jobs_dir).content.strip()
            except OSError:
                content = ""
            pipeline_status = (
                read_pipeline_status(str(jobs_dir / result_filename))
                if result_filename
                else None
            )
            # Fail on INVALID_STATE even if ghdag exit succeeded (block downstream submit)
            if pipeline_status in ("INVALID_STATE", "INVALID_STATE_FAILED"):
                results_by_id[step.id] = (False, "PIPELINE_STATUS: INVALID_STATE")
                failed_steps.add(step.id)
                continue
            completed_results[step.id] = content
            if pipeline_status is not None:
                pipeline_statuses[step.id] = pipeline_status
            results_by_id[step.id] = (True, content)
        else:
            results_by_id[step.id] = (False, f"{status}: {first_line}")
            failed_steps.add(step.id)

    return [results_by_id[step.id] for step in steps]


def enqueue_and_wait(
    prompt: str,
    engine: str,
    model: str | None,
    timeout: float,
    idempotency_key: str,
    jobs_dir: Path,
    exec_done_dir: Path,
    persona_name: str | None = None,
    persona_dir: Path | None = None,
    correlation_id: str | None = None,
    parent_correlation_id: str | None = None,
    request_id: str | None = None,
    permission: str | Permission | None = None,
    order_builder: OrderBuilder | None = None,
    run_result: SkillRunResult | None = None,
    task_timeout_sec: float | None = None,
) -> tuple[bool, str]:
    """Enqueue an order via TaskQueue and wait for the result.

    Args:
        prompt: Prompt body written to the order file (caller must already apply persona formatting)
        engine: LLM engine name ("claude", "gemini", etc.)
        model: Model ID (engine default when None)
        timeout: Max wait seconds
        idempotency_key: Idempotency key recorded in exec.jsonl
        jobs_dir: Location for order/result/exec.jsonl (jobs/)
        exec_done_dir: Location for done markers (jobs/done/<uuid>)
        permission: Built-in permission name (a key of ghdag ``PERMISSIONS``) or a
            caller-built ghdag ``Permission`` value (per-job ``allowed_tools`` /
            ``disallowed_tools`` / ``stream`` and so on).
            None: ghdag ``TaskQueue`` applies the ``text_only`` preset (the
            exec.jsonl record carries ``safe_default_applied``). Pass a broader
            preset such as ``dangerous_full_access`` explicitly to widen it.
            Shell engine jobs get no permission flags either way.
        run_result: Skill runner result; write result frontmatter when skill_io=v1
        task_timeout_sec: ghdag task execution limit in seconds. None uses the host default.

    Returns:
        (True, result_content) — success
        (False, "timeout ({N}s)") — timeout (cancel requested; "; cancel failed: ..." appended on error)
        (False, "{status}: {first_line}") — failure
    """
    from ghdag.pipeline import (
        InlineOrderBuilder,
        TaskQueue,
        wait_for_result,
    )
    from ghdag.workflow import StepConfig

    api = TaskQueue(
        state_dir=jobs_dir / ".pipeline-state",
        exec_jsonl_path=jobs_dir / "exec.jsonl",
        order_builder=order_builder or InlineOrderBuilder(),
        queue_dir=str(jobs_dir),
    )

    if not api.check_idempotency(idempotency_key):
        return True, ""

    exec_lines = api.enqueue(
        [StepConfig(id="skill", template=prompt, engine=engine, model=model or "", permission=permission)],
        base_context={"workflow_name": "scheduler"},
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
        return False, f"UUID not found in exec_line: {skill_line!r}"
    step_uuid = m.group(0)

    try:
        status, first_line = wait_for_result(exec_done_dir, step_uuid, timeout=timeout)
    except TimeoutError:
        return False, _timeout_message(timeout, exec_done_dir, step_uuid)

    if status == "success":
        result_filename = _extract_result_filename(skill_line)
        try:
            content = md_read(result_filename, repo_root=jobs_dir).content.strip()
        except OSError:
            content = ""
        if run_result is not None and result_filename:
            write_result_frontmatter(jobs_dir / result_filename, run_result)
        return True, content

    return False, f"{status}: {first_line}"


def _extract_result_filename(exec_line: str) -> str:
    """Extract the result filename from an exec line (text or JSON string).

    For JSON, take result_path directly.
    For text, derive the result filename from the order file path.
    """
    stripped = exec_line.strip()
    if stripped.startswith("{"):
        try:
            record = json.loads(stripped)
            result_path = record.get("result_path", "")
            return Path(result_path).name if result_path else ""
        except (json.JSONDecodeError, ValueError):
            pass
    return _order_to_result_filename(exec_line)


def _order_to_result_filename(exec_line: str) -> str:
    """Derive the result filename from a text-form exec line.

    Example: "jobs/20260505120000-claude-order-uuid.md" → "20260505120000-claude-result-uuid.md"
    """
    m = re.search(r"(\S+)-order-(" + _UUID_RE.pattern + r")\.md", exec_line)
    if not m:
        return ""
    prefix = m.group(1).split("/")[-1]
    uuid = m.group(2)
    return f"{prefix}-result-{uuid}.md"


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
) -> tuple[Outcome, Any | None]:
    """Enqueue one order, wait via ghdag ``wait_result``, return Outcome and reply."""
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
        base_context={"workflow_name": "scheduler"},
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
    if outcome.outcome == "ok":
        from mltgnt.skill.signals import split_status_lines

        split = split_status_lines(outcome.body, [])
        if split.status == "SKIPPED":
            return Outcome.skipped("SKIPPED")
    return outcome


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

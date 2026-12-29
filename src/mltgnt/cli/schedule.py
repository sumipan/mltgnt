from __future__ import annotations

import argparse
import json

from mltgnt.cli import run as run_module
from mltgnt.exceptions import ConfigError
from mltgnt.scheduler.runner import PersonaScheduler, exit_code_for_outcome
from mltgnt.skill.outcome import Outcome


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    schedule_parser = subparsers.add_parser("schedule", help="Schedule commands")
    schedule_sub = schedule_parser.add_subparsers(dest="schedule_cmd", required=True)

    run_once_parser = schedule_sub.add_parser(
        "run-once",
        help="Run one scheduled job immediately without daemon state",
    )
    run_once_parser.add_argument("job_id", help="Job id from the schedule definition")
    run_once_parser.add_argument(
        "--scheduler",
        required=True,
        metavar="MODULE:FUNCTION",
        help="Factory returning an unstarted PersonaScheduler",
    )
    run_once_parser.add_argument(
        "--notify",
        action="store_true",
        help="Post notifications the same way as the daemon scheduler",
    )
    run_once_parser.add_argument(
        "--chain",
        action="store_true",
        help=(
            "Also run the chain_every_run jobs that depend on this job, "
            "with its output, and wait for them"
        ),
    )
    run_once_parser.add_argument(
        "--json",
        action="store_true",
        help="Print a single JSON object on stdout",
    )


def _format_declarations(outcome: Outcome) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in outcome.declarations:
        rows.append(
            {
                "name": line.declaration.name,
                "mark": line.mark,
                "raw": line.raw,
            }
        )
    return rows


def _print_outcome(job_id: str, outcome: Outcome, exit_code: int, *, as_json: bool) -> None:
    if as_json:
        payload = {
            "job_id": job_id,
            "outcome": outcome.outcome,
            "status": outcome.status,
            "code": outcome.code,
            "body": outcome.body if outcome.outcome == "ok" else "",
            "detail": outcome.detail if outcome.outcome != "ok" else "",
            "declarations": _format_declarations(outcome),
            "exit_code": exit_code,
        }
        print(json.dumps(payload, ensure_ascii=False))
        return

    print(f"outcome: {outcome.outcome}")
    if outcome.status:
        print(f"status: {outcome.status}")
    if outcome.code:
        print(f"code: {outcome.code}")
    print()
    if outcome.outcome == "ok":
        print(outcome.body)
    else:
        print(outcome.detail)


def execute(args: argparse.Namespace) -> int:
    if args.schedule_cmd != "run-once":
        raise ConfigError(
            f"unknown schedule subcommand: {args.schedule_cmd!r}",
            hint="Use: mltgnt schedule run-once <job_id> --scheduler MODULE:FUNCTION.",
        )

    factory = run_module.resolve_factory(args.scheduler, "--scheduler")
    scheduler = factory()
    if not isinstance(scheduler, PersonaScheduler):
        raise ConfigError(
            f"scheduler factory must return PersonaScheduler, "
            f"got {type(scheduler).__name__}",
            hint="The --scheduler function must return an unstarted PersonaScheduler.",
        )

    outcome = scheduler.run_once(
        args.job_id, notify=args.notify, chain=args.chain
    )
    exit_code = exit_code_for_outcome(outcome)
    _print_outcome(args.job_id, outcome, exit_code, as_json=args.json)
    return exit_code

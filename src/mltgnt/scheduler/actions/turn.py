from __future__ import annotations

from mltgnt.interfaces.id_map import to_conversation_id
from mltgnt.interfaces.turn import TurnHandler, TurnInput
from mltgnt.scheduler.models import ScheduleJob


def run_turn_action(
    job: ScheduleJob,
    *,
    turn_handler: TurnHandler,
    channel: str,
) -> tuple[bool, str]:
    persona = (job.persona or "").strip()
    if not persona:
        return False, f"job {job.id}: persona is not set"

    raw_instruction = job.action_args.get("instruction")
    if not isinstance(raw_instruction, str) or not raw_instruction.strip():
        return False, f"job {job.id}: action_args.instruction is not set"

    if not (channel or "").strip():
        return False, f"job {job.id}: notify channel is empty"

    instruction = raw_instruction.strip()
    upstream_output = (job.upstream_output or "").strip()
    if upstream_output:
        instruction = f"{instruction}\n\n{upstream_output}"

    turn = TurnInput(
        conversation_id=to_conversation_id(channel, job.id),
        text=instruction,
        persona_id=persona,
    )
    result = turn_handler.handle(turn)
    return True, result.text

"""Patrol stamp asks and reaction hook (host registers on HookRegistry)."""
from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mltgnt.ask import Ask, answer_from_reaction
from mltgnt.ask.store import AskStore
from mltgnt.interfaces.media import MediaClient
from mltgnt.patrol.rules import PatrolApproval
from mltgnt.patrol.state import answer_pending_approval, load_approvals

PATROL_ASK_KIND = "patrol_approval"

__all__ = [
    "apply_patrol_ask_answer",
    "patrol_ask_store",
    "patrol_reaction_hook",
]


def patrol_ask_store(state_dir: Path) -> AskStore:
    return AskStore(state_dir / "patrol-asks")


def apply_patrol_ask_answer(
    state_dir: Path, ask: Ask, now: datetime
) -> PatrolApproval | None:
    if ask.status != "answered":
        return None
    payload = ask.payload
    if not isinstance(payload, dict) or payload.get("kind") != PATROL_ASK_KIND:
        return None
    job_id = payload.get("job_id")
    approval_id = payload.get("approval_id")
    post_id = payload.get("post_id")
    if not (
        isinstance(job_id, str)
        and isinstance(approval_id, str)
        and isinstance(post_id, str)
    ):
        return None
    answer_key = ask.answer_key
    if answer_key == "approve":
        status = "approved"
    elif answer_key == "cancel":
        status = "rejected"
    else:
        return None
    return answer_pending_approval(
        state_dir,
        job_id,
        post_id,
        approval_id,
        status,
        now,
    )


def _approval_settled(state_dir: Path, ask: Ask, now: datetime) -> bool:
    """True when the approval named by an open patrol ask is no longer pending."""
    payload = ask.payload
    if not isinstance(payload, dict) or payload.get("kind") != PATROL_ASK_KIND:
        return False
    job_id = payload.get("job_id")
    approval_id = payload.get("approval_id")
    post_id = payload.get("post_id")
    if not (
        isinstance(job_id, str)
        and isinstance(approval_id, str)
        and isinstance(post_id, str)
    ):
        return False
    for appr in load_approvals(state_dir, job_id, now):
        if appr.post_id == post_id and appr.approval_id == approval_id:
            return appr.status != "pending" or now >= appr.expires_at
    return False


def patrol_reaction_hook(
    state_dir: Path,
    client: MediaClient,
    *,
    clock: Callable[[], datetime] | None = None,
) -> Callable[[Any], None]:
    now_factory = clock or (lambda: datetime.now(UTC))
    store = patrol_ask_store(state_dir)

    def receiver(ask: Ask) -> None:
        apply_patrol_ask_answer(state_dir, ask, now_factory())

    def hook(reaction: Any) -> None:
        now = now_factory()
        for ask in store.load(now):
            if ask.message_id == reaction.message_id:
                if ask.status == "open" and _approval_settled(state_dir, ask, now):
                    return
                break
        answer_from_reaction(
            reaction,
            client=client,
            store=store,
            receivers=(receiver,),
            now=now,
        )

    return hook

"""Patrol per-job state (posts, acks, locking)."""
from __future__ import annotations

import json
import logging
import re
import secrets
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

from ghdag.io import file_lock

from mltgnt.exceptions import MltgntError
from mltgnt.config.language import (
    get_language_pack,
    has_cancel_word,
    is_approval,
    is_cancel_request,
    mentions_word,
)
from mltgnt.patrol.rules import (
    PatrolAck,
    PatrolAcks,
    PatrolApproval,
    PatrolPost,
    PatrolPosts,
    PostTargetSnapshot,
    QuietConfig,
    compute_ack_until,
)
import mltgnt.patrol.replies as _replies
from mltgnt.scheduler.state import atomic_write_text


_log = logging.getLogger(__name__)


class PatrolStateError(MltgntError, ValueError):
    """Invalid or corrupt patrol state."""

    code = "PATROL_STATE_INVALID"


def _invalid(path: Path, detail: str) -> PatrolStateError:
    hint = (
        f"Fix or delete {path}; deleting it resets today's patrol record for this job."
    )
    return PatrolStateError(f"{detail}: {path}", hint=hint)


@dataclass
class PatrolState:
    posts: PatrolPosts
    acks: PatrolAcks


def _job_state_dir(state_dir: Path, job_id: str) -> Path:
    return state_dir / "patrol" / job_id


def _lock_path(job_dir: Path) -> Path:
    return job_dir / ".lock"


@contextmanager
def _exclusive_lock(job_dir: Path) -> Iterator[None]:
    job_dir.mkdir(parents=True, exist_ok=True)
    lock_path = _lock_path(job_dir)
    with file_lock(lock_path):
        yield


def _local_day(now: datetime) -> date:
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    return now.date()


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _invalid(path, f"invalid JSON: {exc}") from exc


def _thread_id(raw: dict[str, Any], post_id: str, *, path: Path) -> str:
    # Rows written before #9402 have no thread_id; read post_id as the root.
    # Remove this fallback after the next breaking-change window.
    thread_id = raw.get("thread_id", post_id)
    if not isinstance(thread_id, str):
        raise _invalid(path, "thread_id must be a string")
    return thread_id


def _parse_post(raw: dict[str, Any], *, day: date, path: Path) -> PatrolPost | None:
    try:
        posted_at = datetime.fromisoformat(str(raw["posted_at"]))
        ack_until = datetime.fromisoformat(str(raw["ack_until"]))
    except (KeyError, ValueError) as exc:
        raise _invalid(path, "post entry missing valid timestamps") from exc
    if posted_at.tzinfo is None or ack_until.tzinfo is None:
        raise _invalid(path, "post timestamps must be timezone-aware")
    if posted_at.date() != day:
        return None
    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, list):
        raise _invalid(path, "post targets must be a list")
    targets: list[PostTargetSnapshot] = []
    for t in targets_raw:
        if not isinstance(t, dict):
            raise _invalid(path, "post target must be an object")
        tid = t.get("id")
        sig = t.get("signature")
        if not isinstance(tid, str) or not isinstance(sig, str):
            raise _invalid(path, "post target fields invalid")
        targets.append(PostTargetSnapshot(id=tid, signature=sig))
    post_id = str(raw.get("post_id", ""))
    return PatrolPost(
        space=str(raw.get("space", "")),
        post_id=post_id,
        thread_id=_thread_id(raw, post_id, path=path),
        posted_at=posted_at,
        ack_until=ack_until,
        urgent_only=bool(raw.get("urgent_only", False)),
        targets=tuple(targets),
    )


def _parse_ack(raw: dict[str, Any], *, day: date, path: Path) -> PatrolAck | None:
    try:
        until = datetime.fromisoformat(str(raw["until"]))
    except (KeyError, ValueError) as exc:
        raise _invalid(path, "ack entry missing valid until") from exc
    if until.tzinfo is None:
        raise _invalid(path, "ack until must be timezone-aware")
    if until.date() < day:
        return None
    target_id = raw.get("target_id")
    if not isinstance(target_id, str):
        raise _invalid(path, "ack target_id invalid")
    return PatrolAck(target_id=target_id, until=until)


def _load_posts(path: Path, *, day: date) -> PatrolPosts:
    data = _read_json(path)
    if data is None:
        return PatrolPosts(())
    if not isinstance(data, dict):
        raise _invalid(path, "posts root must be an object")
    entries = data.get("posts")
    if not isinstance(entries, list):
        raise _invalid(path, "posts must be a list")
    posts: list[PatrolPost] = []
    for item in entries:
        if not isinstance(item, dict):
            raise _invalid(path, "post entry must be an object")
        parsed = _parse_post(item, day=day, path=path)
        if parsed is not None:
            posts.append(parsed)
    return PatrolPosts(tuple(posts))


def _load_acks(path: Path, *, day: date) -> PatrolAcks:
    data = _read_json(path)
    if data is None:
        return PatrolAcks(())
    if not isinstance(data, dict):
        raise _invalid(path, "acks root must be an object")
    entries = data.get("acks")
    if not isinstance(entries, list):
        raise _invalid(path, "acks must be a list")
    acks: list[PatrolAck] = []
    for item in entries:
        if not isinstance(item, dict):
            raise _invalid(path, "ack entry must be an object")
        parsed = _parse_ack(item, day=day, path=path)
        if parsed is not None:
            acks.append(parsed)
    return PatrolAcks(tuple(acks))


_FINISHED_APPROVAL_STATUSES = frozenset(
    {"rejected", "expired", "done", "failed"}
)
_APPROVAL_RETENTION_DAYS = 7
_APPROVAL_ID_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
_APPROVAL_ID_LENGTH = 4


def _parse_approval_target(raw: dict[str, Any], path: Path) -> PostTargetSnapshot:
    tid = raw.get("id")
    sig = raw.get("signature")
    if not isinstance(tid, str) or not isinstance(sig, str):
        raise _invalid(path, "approval target fields invalid")
    return PostTargetSnapshot(id=tid, signature=sig)


def _parse_approval(raw: dict[str, Any], *, now: datetime, path: Path) -> PatrolApproval | None:
    try:
        created_at = datetime.fromisoformat(str(raw["created_at"]))
        expires_at = datetime.fromisoformat(str(raw["expires_at"]))
    except (KeyError, ValueError) as exc:
        raise _invalid(path, "approval entry missing valid timestamps") from exc
    if created_at.tzinfo is None or expires_at.tzinfo is None:
        raise _invalid(path, "approval timestamps must be timezone-aware")
    status = raw.get("status")
    if not isinstance(status, str):
        raise _invalid(path, "approval status invalid")
    approval_id = raw.get("approval_id")
    if not isinstance(approval_id, str):
        raise _invalid(path, "approval_id missing or invalid")
    post_id = raw.get("post_id")
    space = raw.get("space")
    skill = raw.get("skill")
    declaration = raw.get("declaration")
    if not (
        isinstance(post_id, str)
        and isinstance(space, str)
        and isinstance(skill, str)
        and isinstance(declaration, str)
    ):
        raise _invalid(path, "approval metadata invalid")
    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, list):
        raise _invalid(path, "approval targets must be a list")
    targets_list: list[PostTargetSnapshot] = []
    for t in targets_raw:
        if not isinstance(t, dict):
            raise _invalid(path, "approval target must be an object")
        targets_list.append(_parse_approval_target(t, path))
    targets = tuple(targets_list)
    approvers_raw = raw.get("approvers")
    approvers: tuple[str, ...] | None
    if "approvers" not in raw:
        approvers = None
    elif isinstance(approvers_raw, list) and all(
        isinstance(x, str) for x in approvers_raw
    ):
        approvers = tuple(approvers_raw)
    else:
        raise _invalid(path, "approval approvers must be a list of strings")
    if status in _FINISHED_APPROVAL_STATUSES:
        age_days = (now - created_at).total_seconds() / 86400.0
        if age_days >= _APPROVAL_RETENTION_DAYS:
            return None
    return PatrolApproval(
        approval_id=approval_id,
        post_id=post_id,
        thread_id=_thread_id(raw, post_id, path=path),
        space=space,
        skill=skill,
        declaration=declaration,
        payload=raw.get("payload"),
        targets=targets,
        created_at=created_at,
        expires_at=expires_at,
        status=status,
        approvers=approvers,
    )


def _load_approvals_unlocked(path: Path, *, now: datetime) -> tuple[PatrolApproval, ...]:
    data = _read_json(path)
    if data is None:
        return ()
    if not isinstance(data, dict):
        raise _invalid(path, "approvals root must be an object")
    entries = data.get("approvals")
    if not isinstance(entries, list):
        raise _invalid(path, "approvals must be a list")
    out: list[PatrolApproval] = []
    for item in entries:
        if not isinstance(item, dict):
            raise _invalid(path, "approval entry must be an object")
        parsed = _parse_approval(item, now=now, path=path)
        if parsed is not None:
            out.append(parsed)
    return tuple(out)


def load_approvals(state_dir: Path, job_id: str, now: datetime) -> tuple[PatrolApproval, ...]:
    job_dir = _job_state_dir(state_dir, job_id)
    path = job_dir / "approvals.json"
    if not path.is_file():
        return ()
    with _exclusive_lock(job_dir):
        return _load_approvals_unlocked(path, now=now)


def new_approval_id(state_dir: Path, job_id: str, now: datetime) -> str:
    """Pick an unused short approval ID that reads as neither OK nor cancel."""
    used = {a.approval_id for a in load_approvals(state_dir, job_id, now)}
    words = get_language_pack().approval_words
    while True:
        candidate = "".join(
            secrets.choice(_APPROVAL_ID_ALPHABET) for _ in range(_APPROVAL_ID_LENGTH)
        )
        if (
            candidate in used
            or has_cancel_word(candidate)
            or any(mentions_word(candidate, w) for w in words)
        ):
            continue
        return candidate


def _dump_approvals(approvals: tuple[PatrolApproval, ...]) -> dict[str, Any]:
    def _row(a: PatrolApproval) -> dict[str, Any]:
        row: dict[str, Any] = {
                "approval_id": a.approval_id,
                "post_id": a.post_id,
                "thread_id": a.thread_id,
                "space": a.space,
                "skill": a.skill,
                "declaration": a.declaration,
                "payload": a.payload,
                "targets": [{"id": t.id, "signature": t.signature} for t in a.targets],
                "created_at": a.created_at.isoformat(),
                "expires_at": a.expires_at.isoformat(),
                "status": a.status,
        }
        if a.approvers is not None:
            row["approvers"] = list(a.approvers)
        return row

    return {"approvals": [_row(a) for a in approvals]}


def _write_approvals(job_dir: Path, approvals: tuple[PatrolApproval, ...]) -> None:
    atomic_write_text(
        job_dir / "approvals.json",
        json.dumps(_dump_approvals(approvals), ensure_ascii=False, indent=2) + "\n",
    )


def record_approval(
    state_dir: Path,
    job_id: str,
    approval: PatrolApproval,
    now: datetime,
) -> PatrolApproval:
    job_dir = _job_state_dir(state_dir, job_id)
    with _exclusive_lock(job_dir):
        existing = _load_approvals_unlocked(job_dir / "approvals.json", now=now)
        updated = existing + (approval,)
        _write_approvals(job_dir, updated)
        return approval


def expire_approvals(
    state_dir: Path, job_id: str, now: datetime
) -> tuple[PatrolApproval, ...]:
    job_dir = _job_state_dir(state_dir, job_id)
    path = job_dir / "approvals.json"
    expired: list[PatrolApproval] = []
    with _exclusive_lock(job_dir):
        current = _load_approvals_unlocked(path, now=now) if path.is_file() else ()
        by_post = {a.post_id: a for a in current}
        for post_id, appr in list(by_post.items()):
            if appr.status == "pending" and now >= appr.expires_at:
                replaced = replace(appr, status="expired")
                by_post[post_id] = replaced
                expired.append(replaced)
        if expired:
            _write_approvals(job_dir, tuple(by_post.values()))
    return tuple(expired)


def answer_pending_approval(
    state_dir: Path,
    job_id: str,
    post_id: str,
    approval_id: str,
    status: str,
    now: datetime,
) -> PatrolApproval | None:
    job_dir = _job_state_dir(state_dir, job_id)
    path = job_dir / "approvals.json"
    with _exclusive_lock(job_dir):
        current = _load_approvals_unlocked(path, now=now) if path.is_file() else ()
        updated_list: list[PatrolApproval] = []
        found: PatrolApproval | None = None
        for appr in current:
            if appr.post_id == post_id and appr.approval_id == approval_id:
                if appr.status == "pending" and now < appr.expires_at:
                    found = replace(appr, status=status)
                    updated_list.append(found)
                else:
                    updated_list.append(appr)
            else:
                updated_list.append(appr)
        if found is None:
            return None
        _write_approvals(job_dir, tuple(updated_list))
        return found


def set_approval_status(
    state_dir: Path,
    job_id: str,
    post_id: str,
    status: str,
    now: datetime,
    *,
    expect: str | None = None,
) -> PatrolApproval | None:
    """Set an approval's status; with ``expect``, only when it currently equals it."""
    job_dir = _job_state_dir(state_dir, job_id)
    path = job_dir / "approvals.json"
    with _exclusive_lock(job_dir):
        current = _load_approvals_unlocked(path, now=now) if path.is_file() else ()
        updated_list: list[PatrolApproval] = []
        found: PatrolApproval | None = None
        for appr in current:
            if appr.post_id == post_id and (expect is None or appr.status == expect):
                found = replace(appr, status=status)
                updated_list.append(found)
            else:
                updated_list.append(appr)
        if found is None:
            return None
        _write_approvals(job_dir, tuple(updated_list))
        return found


def load_state(state_dir: Path, job_id: str, now: datetime) -> PatrolState:
    day = _local_day(now)
    job_dir = _job_state_dir(state_dir, job_id)
    posts = _load_posts(job_dir / "posts.json", day=day)
    acks = _load_acks(job_dir / "acks.json", day=day)
    return PatrolState(posts=posts, acks=acks)


def _dump_posts(posts: PatrolPosts) -> dict[str, Any]:
    return {
        "posts": [
            {
                "space": p.space,
                "post_id": p.post_id,
                "thread_id": p.thread_id,
                "posted_at": p.posted_at.isoformat(),
                "ack_until": p.ack_until.isoformat(),
                "urgent_only": p.urgent_only,
                "targets": [{"id": t.id, "signature": t.signature} for t in p.targets],
            }
            for p in posts.posts
        ]
    }


def _dump_acks(acks: PatrolAcks) -> dict[str, Any]:
    return {
        "acks": [
            {"target_id": a.target_id, "until": a.until.isoformat()} for a in acks.acks
        ]
    }


def _write_state(job_dir: Path, state: PatrolState) -> None:
    atomic_write_text(
        job_dir / "posts.json",
        json.dumps(_dump_posts(state.posts), ensure_ascii=False, indent=2) + "\n",
    )
    atomic_write_text(
        job_dir / "acks.json",
        json.dumps(_dump_acks(state.acks), ensure_ascii=False, indent=2) + "\n",
    )


def record_post(
    state_dir: Path,
    job_id: str,
    *,
    space: str,
    post_id: str,
    thread_id: str,
    posted_at: datetime,
    targets: tuple[PostTargetSnapshot, ...],
    urgent_only: bool,
    config: QuietConfig,
    now: datetime,
) -> PatrolState:
    job_dir = _job_state_dir(state_dir, job_id)
    ack_until = compute_ack_until(posted_at, config)
    new_post = PatrolPost(
        space=space,
        post_id=post_id,
        thread_id=thread_id,
        posted_at=posted_at,
        ack_until=ack_until,
        urgent_only=urgent_only,
        targets=targets,
    )
    with _exclusive_lock(job_dir):
        state = load_state(state_dir, job_id, now)
        updated = PatrolState(
            posts=PatrolPosts(state.posts.posts + (new_post,)),
            acks=state.acks,
        )
        _write_state(job_dir, updated)
        return updated


def _merge_acks(existing: PatrolAcks, added: tuple[PatrolAck, ...]) -> PatrolAcks:
    by_target: dict[str, PatrolAck] = {a.target_id: a for a in existing.acks}
    for ack in added:
        prev = by_target.get(ack.target_id)
        if prev is None or ack.until > prev.until:
            by_target[ack.target_id] = ack
    return PatrolAcks(tuple(by_target.values()))


def _pick_replied_approval(
    approvals: tuple[PatrolApproval, ...],
    *,
    space: str,
    thread_root: str | None,
    text: str,
    now: datetime,
    replied_at: datetime | None = None,
) -> PatrolApproval | None:
    in_space = [
        a
        for a in approvals
        if a.space == space and (replied_at is None or a.created_at <= replied_at)
    ]

    def is_open(appr: PatrolApproval) -> bool:
        return appr.status == "pending" and now < appr.expires_at

    mentioned = [a for a in in_space if mentions_word(text, a.approval_id)]
    if mentioned:
        if len(mentioned) == 1 and is_open(mentioned[0]):
            return mentioned[0]
        return None
    if thread_root is None:
        return None
    open_in_thread = [
        a for a in in_space if a.thread_id == thread_root and is_open(a)
    ]
    if len(open_in_thread) == 1:
        return open_in_thread[0]
    return None


@dataclass(frozen=True)
class AckReplyResult:
    target_ids: frozenset[str]
    approval_id: str | None


def _load_inbox_offsets(path: Path) -> dict[str, int]:
    data = _read_json(path)
    if not isinstance(data, dict):
        return {}
    out: dict[str, int] = {}
    for key, val in data.items():
        if isinstance(key, str) and isinstance(val, int) and not isinstance(val, bool):
            out[key] = val
    return out


def _write_inbox_offsets(job_dir: Path, offsets: dict[str, int]) -> None:
    atomic_write_text(
        job_dir / "inbox-offsets.json",
        json.dumps(offsets, ensure_ascii=False, indent=2) + "\n",
    )


def ack_inbox_replies(
    state_dir: Path,
    job_id: str,
    inbox_dir: Path,
    now: datetime,
) -> tuple[AckReplyResult, ...]:
    """Drain new inbox replies and apply same-day acks and approval updates.

    Offsets advance only past replies that were applied; a reply that raises
    stops the drain and is read again by the next run.
    """
    if not inbox_dir.is_dir():
        return ()
    day = _local_day(now)
    job_dir = _job_state_dir(state_dir, job_id)
    since = day - timedelta(days=1)
    offsets_path = job_dir / "inbox-offsets.json"
    with _exclusive_lock(job_dir):
        offsets = _load_inbox_offsets(offsets_path)
        entries, final_offsets = _replies._read_reply_entries(inbox_dir, offsets, since)
    progress = dict(offsets)
    results: list[AckReplyResult] = []
    complete = False
    try:
        for reply, file_name, end in entries:
            reply_day = reply.at.astimezone(now.tzinfo).date()
            if reply_day == day:
                try:
                    results.append(
                        _ack_reply(
                            state_dir,
                            job_id,
                            reply.space,
                            reply.thread,
                            now,
                            text=reply.text,
                            replied_at=reply.at,
                            author=reply.author,
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - keep progress, report, stop
                    _log.warning(
                        "[patrol replies] could not apply reply in %s at byte offset %d: %s; "
                        "fix or delete that inbox line; this reply and later ones "
                        "are retried on the next run",
                        inbox_dir / file_name,
                        end,
                        exc,
                    )
                    break
            progress[file_name] = end
        else:
            complete = True
    finally:
        with _exclusive_lock(job_dir):
            _write_inbox_offsets(job_dir, final_offsets if complete else progress)
    return tuple(results)


def ack_reply_result(
    state_dir: Path,
    job_id: str,
    space: str,
    thread: str | None,
    now: datetime,
    *,
    text: str | None = None,
    author: str | None = None,
) -> AckReplyResult:
    """Record same-day ack for targets linked to a patrol post; report approval use.

    When the approval carries ``approvers``, only a reply whose ``author`` is
    listed changes its status.
    """
    return _ack_reply(
        state_dir, job_id, space, thread, now, text=text, replied_at=None,
        author=author,
    )


def _ack_reply(
    state_dir: Path,
    job_id: str,
    space: str,
    thread: str | None,
    now: datetime,
    *,
    text: str | None,
    replied_at: datetime | None,
    author: str | None = None,
) -> AckReplyResult:
    job_dir = _job_state_dir(state_dir, job_id)
    approval_id: str | None = None
    with _exclusive_lock(job_dir):
        state = load_state(state_dir, job_id, now)
        in_space = [p for p in state.posts.posts if p.space == space]
        thread_root: str | None = None
        if thread is not None:
            thread_posts = [p for p in in_space if p.thread_id == thread]
            thread_root = thread
        elif in_space:
            thread_posts = [in_space[-1]]
            thread_root = in_space[-1].thread_id
        else:
            thread_posts = []

        target_ids: set[str] = set()
        if thread_posts:
            new_acks = tuple(
                PatrolAck(target_id=t.id, until=post.ack_until)
                for post in thread_posts
                for t in post.targets
            )
            updated = PatrolState(
                posts=state.posts,
                acks=_merge_acks(state.acks, new_acks),
            )
            _write_state(job_dir, updated)
            target_ids = {ack.target_id for ack in new_acks}
        else:
            thread_root = None

        if text is not None:
            appr_path = job_dir / "approvals.json"
            approvals = (
                _load_approvals_unlocked(appr_path, now=now)
                if appr_path.is_file()
                else ()
            )
            chosen = _pick_replied_approval(
                approvals,
                space=space,
                thread_root=thread_root,
                text=text,
                now=now,
                replied_at=replied_at,
            )
            rest = text
            if chosen is not None:
                rest = re.sub(
                    rf"(?<![A-Za-z0-9]){re.escape(chosen.approval_id)}(?![A-Za-z0-9])",
                    " ",
                    text,
                    flags=re.IGNORECASE,
                )
            if is_cancel_request(text):
                new_status = "rejected"
            elif is_approval(rest):
                new_status = "approved"
            else:
                new_status = None
            if (
                chosen is not None
                and new_status is not None
                and (
                    chosen.approvers is None
                    or (author is not None and author in chosen.approvers)
                )
            ):
                approval_id = chosen.approval_id
                _write_approvals(
                    job_dir,
                    tuple(
                        replace(appr, status=new_status) if appr is chosen else appr
                        for appr in approvals
                    ),
                )
    return AckReplyResult(
        target_ids=frozenset(target_ids),
        approval_id=approval_id,
    )


def ack_reply(
    state_dir: Path,
    job_id: str,
    space: str,
    thread: str | None,
    now: datetime,
    *,
    text: str | None = None,
    author: str | None = None,
) -> set[str]:
    """Record same-day ack for targets linked to a patrol post."""
    result = ack_reply_result(
        state_dir, job_id, space, thread, now, text=text, author=author
    )
    return set(result.target_ids)

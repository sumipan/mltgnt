"""Patrol per-job state (posts, acks, locking)."""
from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator

from mltgnt.exceptions import MltgntError
from mltgnt.patrol.rules import (
    PatrolAck,
    PatrolAcks,
    PatrolPost,
    PatrolPosts,
    PostTargetSnapshot,
    QuietConfig,
    compute_ack_until,
)
from mltgnt.scheduler.state import atomic_write_text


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
    with open(lock_path, "a+", encoding="utf-8") as lock_fd:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)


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
    return PatrolPost(
        space=str(raw.get("space", "")),
        post_id=str(raw.get("post_id", "")),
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


def ack_reply(
    state_dir: Path,
    job_id: str,
    space: str,
    thread: str | None,
    now: datetime,
) -> set[str]:
    job_dir = _job_state_dir(state_dir, job_id)
    with _exclusive_lock(job_dir):
        state = load_state(state_dir, job_id, now)
        posts_today = state.posts.posts
        if not posts_today:
            return set()

        target_post: PatrolPost | None = None
        if thread is not None:
            for post in posts_today:
                if post.post_id == thread:
                    target_post = post
                    break
        else:
            for post in reversed(posts_today):
                if post.space == space:
                    target_post = post
                    break

        if target_post is None or target_post.space != space:
            return set()

        target_ids = {t.id for t in target_post.targets}
        new_acks = tuple(
            PatrolAck(target_id=tid, until=target_post.ack_until) for tid in target_ids
        )
        updated = PatrolState(
            posts=state.posts,
            acks=_merge_acks(state.acks, new_acks),
        )
        _write_state(job_dir, updated)
        return target_ids

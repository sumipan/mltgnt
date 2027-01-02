"""Pure patrol gate rules (quiet config, observation, decide)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from mltgnt.exceptions import PatrolConfigError

_UNIVERSAL_SILENCE_REASONS = (
    "acked",
    "per_target_daily_cap_reached",
    "approval_held",
    "busy",
    "user_active_recently",
    "recent_post",
    "daily_cap_reached",
    "not_in_speak_window",
)


@dataclass(frozen=True)
class QuietConfig:
    active_hours: tuple[int, int]
    active_weekdays: frozenset[int]
    after_user_min: int
    between_posts_min: int
    daily_cap: int
    per_target_daily_cap: int
    speak_windows: tuple[str, ...]
    speak_window_minutes: int
    text_max_chars: int

    @classmethod
    def defaults(cls) -> QuietConfig:
        return cls(
            active_hours=(7, 23),
            active_weekdays=frozenset({1, 2, 3, 4, 5, 6, 7}),
            after_user_min=30,
            between_posts_min=120,
            daily_cap=3,
            per_target_daily_cap=2,
            speak_windows=("13:00", "17:00", "21:00"),
            speak_window_minutes=30,
            text_max_chars=400,
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> QuietConfig:
        base = cls.defaults()
        if raw is None:
            return base
        if not isinstance(raw, Mapping):
            raise PatrolConfigError(
                "quiet must be a mapping",
                hint="field: quiet",
            )
        unknown = set(raw.keys()) - {
            "active_hours",
            "active_weekdays",
            "after_user_min",
            "between_posts_min",
            "daily_cap",
            "per_target_daily_cap",
            "speak_windows",
            "speak_window_minutes",
            "text_max_chars",
        }
        if unknown:
            raise PatrolConfigError(
                f"unknown quiet keys: {sorted(unknown)}",
                hint="field: quiet; allowed keys: active_hours, active_weekdays, after_user_min, between_posts_min, daily_cap, per_target_daily_cap, speak_windows, speak_window_minutes, text_max_chars",
            )

        def _pair_hours(value: Any, default: tuple[int, int]) -> tuple[int, int]:
            if value is None:
                return default
            if (
                not isinstance(value, list)
                or len(value) != 2
                or not all(isinstance(x, int) and not isinstance(x, bool) for x in value)
            ):
                raise PatrolConfigError(
                    "active_hours must be a list of two integers",
                    hint="field: quiet.active_hours; expected [start, end] with 0 <= start < end <= 24 and start <= 23",
                )
            start, end = value
            if not (0 <= start <= 23 and 0 <= end <= 24 and start < end):
                raise PatrolConfigError(
                    "active_hours out of range",
                    hint="field: quiet.active_hours; expected [start, end] with 0 <= start < end <= 24 and start <= 23",
                )
            return start, end

        def _positive_int(key: str, default: int) -> int:
            if key not in raw or raw[key] is None:
                return default
            val = raw[key]
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise PatrolConfigError(
                    f"{key} must be a non-negative integer",
                    hint=f"field: quiet.{key}",
                )
            return val

        def _weekdays(value: Any, default: frozenset[int]) -> frozenset[int]:
            if value is None:
                return default
            if not isinstance(value, list) or not value:
                raise PatrolConfigError(
                    "active_weekdays must be a non-empty list",
                    hint="field: quiet.active_weekdays; expected ISO weekdays 1-7",
                )
            out: set[int] = set()
            for item in value:
                if (
                    not isinstance(item, int)
                    or isinstance(item, bool)
                    or not (1 <= item <= 7)
                ):
                    raise PatrolConfigError(
                        "active_weekdays entries must be integers 1-7",
                        hint="field: quiet.active_weekdays; expected ISO weekdays 1-7",
                    )
                out.add(item)
            return frozenset(out)

        def _windows(value: Any, default: tuple[str, ...]) -> tuple[str, ...]:
            if value is None:
                return default
            if not isinstance(value, list) or not value:
                raise PatrolConfigError(
                    "speak_windows must be a non-empty list",
                    hint="field: quiet.speak_windows; expected a list of HH:MM strings such as \"13:00\"",
                )
            parsed: list[str] = []
            for w in value:
                if not isinstance(w, str):
                    raise PatrolConfigError(
                        "speak_windows entries must be HH:MM strings",
                        hint="field: quiet.speak_windows; expected a list of HH:MM strings such as \"13:00\"",
                    )
                _parse_hhmm(w)
                parsed.append(w)
            return tuple(parsed)

        daily_cap = _positive_int("daily_cap", base.daily_cap)
        per_cap = _positive_int("per_target_daily_cap", base.per_target_daily_cap)
        if daily_cap == 0 or per_cap == 0:
            raise PatrolConfigError(
                "daily_cap and per_target_daily_cap must be positive",
                hint="field: quiet.daily_cap, quiet.per_target_daily_cap; expected an integer >= 1",
            )

        return cls(
            active_hours=_pair_hours(raw.get("active_hours"), base.active_hours),
            active_weekdays=_weekdays(raw.get("active_weekdays"), base.active_weekdays),
            after_user_min=_positive_int("after_user_min", base.after_user_min),
            between_posts_min=_positive_int(
                "between_posts_min", base.between_posts_min
            ),
            daily_cap=daily_cap,
            per_target_daily_cap=per_cap,
            speak_windows=_windows(raw.get("speak_windows"), base.speak_windows),
            speak_window_minutes=_positive_int(
                "speak_window_minutes", base.speak_window_minutes
            ),
            text_max_chars=_positive_int("text_max_chars", base.text_max_chars),
        )


@dataclass(frozen=True)
class Candidate:
    id: str
    title: str
    urgent: bool
    signature: str
    detail: Mapping[str, Any]


@dataclass(frozen=True)
class Observation:
    busy: bool
    last_user_at: datetime | None
    candidates: tuple[Candidate, ...]
    context: Mapping[str, Any]
    error: str | None = None

    @classmethod
    def from_json(
        cls, raw: str | Mapping[str, Any], *, tz: ZoneInfo
    ) -> Observation:
        data: Mapping[str, Any]
        if isinstance(raw, str):
            try:
                loaded = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise PatrolConfigError(
                    "observation is not valid JSON",
                    hint="field: observation",
                ) from exc
            if not isinstance(loaded, dict):
                raise PatrolConfigError(
                    "observation root must be an object",
                    hint="field: observation",
                )
            data = loaded
        else:
            data = raw

        if "error" in data:
            err_val = data["error"]
            if not isinstance(err_val, str):
                raise PatrolConfigError(
                    "error must be a string",
                    hint="field: observation.error",
                )
            err_stripped = err_val.strip()
            if not err_stripped:
                raise PatrolConfigError(
                    "error must be a non-empty string",
                    hint="field: observation.error",
                )
            return cls(
                busy=False,
                last_user_at=None,
                candidates=(),
                context={},
                error=err_stripped,
            )

        if "busy" not in data or not isinstance(data["busy"], bool):
            raise PatrolConfigError(
                "busy must be a bool",
                hint="field: observation.busy",
            )
        if "candidates" not in data or not isinstance(data["candidates"], list):
            raise PatrolConfigError(
                "candidates must be a list",
                hint="field: observation.candidates",
            )
        context = data.get("context", {})
        if not isinstance(context, dict):
            raise PatrolConfigError(
                "context must be an object",
                hint="field: observation.context",
            )

        last_user_at: datetime | None = None
        if "last_user_at" in data and data["last_user_at"] is not None:
            if not isinstance(data["last_user_at"], str):
                raise PatrolConfigError(
                    "last_user_at must be a string or null",
                    hint="field: observation.last_user_at",
                )
            try:
                dt = datetime.fromisoformat(data["last_user_at"])
            except ValueError as exc:
                raise PatrolConfigError(
                    "last_user_at must be ISO 8601",
                    hint="field: observation.last_user_at; expected ISO 8601 with offset, e.g. 2026-01-01T09:00:00+09:00",
                ) from exc
            if dt.tzinfo is None:
                raise PatrolConfigError(
                    "last_user_at must include timezone",
                    hint="field: observation.last_user_at; expected ISO 8601 with offset, e.g. 2026-01-01T09:00:00+09:00",
                )
            last_user_at = dt.astimezone(tz)

        candidates: list[Candidate] = []
        seen: set[str] = set()
        for item in data["candidates"]:
            if not isinstance(item, dict):
                raise PatrolConfigError(
                    "candidate must be an object",
                    hint="field: observation.candidates[]",
                )
            cid = item.get("id")
            sig = item.get("signature")
            urgent = item.get("urgent")
            if not isinstance(cid, str) or not cid.strip():
                raise PatrolConfigError(
                    "candidate id must be a non-empty string",
                    hint="field: observation.candidates[].id",
                )
            if not isinstance(sig, str) or not sig.strip():
                raise PatrolConfigError(
                    "candidate signature must be a non-empty string",
                    hint="field: observation.candidates[].signature",
                )
            if not isinstance(urgent, bool):
                raise PatrolConfigError(
                    "candidate urgent must be a bool",
                    hint="field: observation.candidates[].urgent",
                )
            if cid in seen:
                raise PatrolConfigError(
                    "duplicate candidate id",
                    hint="field: observation.candidates[].id",
                )
            seen.add(cid)
            title = item.get("title", "")
            if not isinstance(title, str):
                raise PatrolConfigError(
                    "candidate title must be a string",
                    hint="field: observation.candidates[].title",
                )
            detail = item.get("detail", {})
            if not isinstance(detail, dict):
                raise PatrolConfigError(
                    "candidate detail must be an object",
                    hint="field: observation.candidates[].detail",
                )
            candidates.append(
                Candidate(
                    id=cid,
                    title=title,
                    urgent=urgent,
                    signature=sig,
                    detail=detail,
                )
            )

        return cls(
            busy=data["busy"],
            last_user_at=last_user_at,
            candidates=tuple(candidates),
            context=context,
        )


@dataclass(frozen=True)
class PostTargetSnapshot:
    id: str
    signature: str


@dataclass(frozen=True)
class PatrolPost:
    space: str
    post_id: str
    thread_id: str
    posted_at: datetime
    ack_until: datetime
    urgent_only: bool
    targets: tuple[PostTargetSnapshot, ...]


@dataclass(frozen=True)
class PatrolAck:
    target_id: str
    until: datetime


@dataclass(frozen=True)
class PatrolPosts:
    posts: tuple[PatrolPost, ...]


@dataclass(frozen=True)
class PatrolAcks:
    acks: tuple[PatrolAck, ...]


@dataclass(frozen=True)
class PatrolApproval:
    approval_id: str
    post_id: str
    thread_id: str
    space: str
    skill: str
    declaration: str
    payload: object
    targets: tuple[PostTargetSnapshot, ...]
    created_at: datetime
    expires_at: datetime
    status: str
    approvers: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str
    eligible_ids: tuple[str, ...]


def _parse_hhmm(hhmm: str) -> tuple[int, int]:
    parts = hhmm.split(":")
    if len(parts) != 2:
        raise PatrolConfigError(
            "speak_windows entries must be HH:MM",
            hint="field: quiet.speak_windows; expected HH:MM such as \"13:00\"",
        )
    try:
        hour = int(parts[0])
        minute = int(parts[1])
    except ValueError as exc:
        raise PatrolConfigError(
            "speak_windows entries must be HH:MM",
            hint="field: quiet.speak_windows; expected HH:MM such as \"13:00\"",
        ) from exc
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise PatrolConfigError(
            "speak_windows entries must be HH:MM",
            hint="field: quiet.speak_windows; expected HH:MM such as \"13:00\"",
        )
    return hour, minute


def _within_active_hours(now: datetime, config: QuietConfig) -> bool:
    local = now
    start, end = config.active_hours
    return start <= local.hour < end


def _within_active_weekday(now: datetime, config: QuietConfig) -> bool:
    return now.isoweekday() in config.active_weekdays


def _within_speak_window(now: datetime, config: QuietConfig) -> bool:
    minutes_now = now.hour * 60 + now.minute
    for w in config.speak_windows:
        wh, wm = _parse_hhmm(w)
        start = wh * 60 + wm
        end = start + config.speak_window_minutes
        if start <= minutes_now < end:
            return True
    return False


def _minutes_since(earlier: datetime, later: datetime) -> float:
    return (later - earlier).total_seconds() / 60.0


def _ack_active(target_id: str, acks: PatrolAcks, now: datetime) -> bool:
    return any(
        ack.target_id == target_id and ack.until > now for ack in acks.acks
    )


def _target_mention_count(target_id: str, posts: PatrolPosts) -> int:
    count = 0
    for post in posts.posts:
        if any(t.id == target_id for t in post.targets):
            count += 1
    return count


def _last_post_signature(target_id: str, posts: PatrolPosts) -> str | None:
    last: PatrolPost | None = None
    for post in posts.posts:
        if any(t.id == target_id for t in post.targets) and (
            last is None or post.posted_at > last.posted_at
        ):
            last = post
    if last is None:
        return None
    for t in last.targets:
        if t.id == target_id:
            return t.signature
    return None


def _chargeable_posts(posts: PatrolPosts) -> tuple[PatrolPost, ...]:
    return tuple(p for p in posts.posts if not p.urgent_only)


def _last_chargeable_post_time(posts: PatrolPosts) -> datetime | None:
    chargeable = _chargeable_posts(posts)
    if not chargeable:
        return None
    return max(p.posted_at for p in chargeable)


def _approval_holds(
    candidate: Candidate, approvals: tuple[PatrolApproval, ...]
) -> bool:
    for appr in approvals:
        if appr.status == "pending" and any(
            t.id == candidate.id for t in appr.targets
        ):
            return True
        if appr.status == "rejected":
            for t in appr.targets:
                if t.id == candidate.id and t.signature == candidate.signature:
                    return True
    return False


def _excluded_by_reason(
    candidate: Candidate,
    reason: str,
    *,
    observation: Observation,
    config: QuietConfig,
    posts: PatrolPosts,
    acks: PatrolAcks,
    approvals: tuple[PatrolApproval, ...],
    now: datetime,
) -> bool:
    if reason == "acked":
        return _ack_active(candidate.id, acks, now)
    if reason == "approval_held":
        return _approval_holds(candidate, approvals)
    if reason == "per_target_daily_cap_reached":
        return (
            _target_mention_count(candidate.id, posts)
            >= config.per_target_daily_cap
        )
    if candidate.urgent:
        return False
    if reason == "busy":
        return observation.busy
    if reason == "user_active_recently":
        if observation.last_user_at is None:
            return False
        return (
            _minutes_since(observation.last_user_at, now) < config.after_user_min
        )
    if reason == "recent_post":
        last = _last_chargeable_post_time(posts)
        if last is None:
            return False
        return _minutes_since(last, now) < config.between_posts_min
    if reason == "daily_cap_reached":
        return len(_chargeable_posts(posts)) >= config.daily_cap
    if reason == "not_in_speak_window":
        if _within_speak_window(now, config):
            return False
        mentioned = _target_mention_count(candidate.id, posts) > 0
        prev_sig = _last_post_signature(candidate.id, posts)
        if not mentioned:
            return False
        if prev_sig is None:
            return True
        return prev_sig == candidate.signature
    return False


def _candidate_eligible(
    candidate: Candidate,
    *,
    observation: Observation,
    config: QuietConfig,
    posts: PatrolPosts,
    acks: PatrolAcks,
    approvals: tuple[PatrolApproval, ...],
    now: datetime,
) -> bool:
    for reason in _UNIVERSAL_SILENCE_REASONS:
        if _excluded_by_reason(
            candidate,
            reason,
            observation=observation,
            config=config,
            posts=posts,
            acks=acks,
            approvals=approvals,
            now=now,
        ):
            return False
    return True


def compute_ack_until(now: datetime, config: QuietConfig) -> datetime:
    tz = now.tzinfo
    if tz is None:
        raise ValueError("now must be timezone-aware")
    end_hour = config.active_hours[1]
    local_day = now.date()
    if end_hour >= 24:
        # Keep the ack on the same local day so the next-day reset drops it.
        return datetime.combine(local_day, time.max, tzinfo=tz)
    return datetime.combine(local_day, time(end_hour, 0), tzinfo=tz)


def is_active_time(now: datetime, config: QuietConfig) -> bool:
    return _within_active_hours(now, config) and _within_active_weekday(now, config)


def decide(
    observation: Observation,
    config: QuietConfig,
    posts: PatrolPosts,
    acks: PatrolAcks,
    now: datetime,
    approvals: tuple[PatrolApproval, ...] = (),
) -> Decision:
    if not (_within_active_hours(now, config) and _within_active_weekday(now, config)):
        return Decision(False, "outside_active_hours", ())

    if not observation.candidates:
        return Decision(False, "no_candidates", ())

    eligible = [
        c.id
        for c in observation.candidates
        if _candidate_eligible(
            c,
            observation=observation,
            config=config,
            posts=posts,
            acks=acks,
            approvals=approvals,
            now=now,
        )
    ]
    if eligible:
        return Decision(True, "ok", tuple(eligible))

    for reason in _UNIVERSAL_SILENCE_REASONS:
        if all(
            _excluded_by_reason(
                c,
                reason,
                observation=observation,
                config=config,
                posts=posts,
                acks=acks,
                approvals=approvals,
                now=now,
            )
            for c in observation.candidates
        ):
            return Decision(False, reason, ())

    return Decision(False, "not_in_speak_window", ())

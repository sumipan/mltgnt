from __future__ import annotations

import difflib
import zoneinfo
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from mltgnt.exceptions import ScheduleConfigError
from mltgnt.skill.signals import format_status_line

if TYPE_CHECKING:
    from mltgnt.skill.outcome import Outcome


_CHAIN_FAILURE_VALUES = ("abort_notify", "silent")
_FUZZY_METHODS = ("hash", "random")
_WINDOW_MISSED_VALUES = ("notify", "silent", "mark_done")
_NOTIFY_VALUES = ("silent", "post")
SCHEDULE_ACTIONS: tuple[str, ...] = (
    "noop",
    "skill",
    "turn",
    "patrol",
    "memory_dream",
    "memory_reflect",
)

DAY_NAMES = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

_SCHEDULE_TOP_KEYS: frozenset[str] = frozenset({"jobs"})

_JOB_KEYS: frozenset[str] = frozenset({
    "id",
    "mode",
    "action",
    "notify",
    "notify_silent",
    "daily_thread",
    "timezone",
    "enabled",
    "action_args",
    "every_day_at",
    "interval_minutes",
    "window_start",
    "window_end",
    "fuzzy_method",
    "on_window_missed",
    "space",
    "timeout_seconds",
    "memory",
    "persona",
    "depends_on",
    "on_chain_failure",
    "every_week_on",
    "chain_every_run",
})


_REQUIRED_EXAMPLES = {"id": "morning", "mode": "scheduled", "action": "noop"}

# key -> (kind, example). Kinds: str, bool, int, mapping, str_list, day_or_days.
_JOB_KEY_TYPES: dict[str, tuple[str, str]] = {
    "id": ("str", "morning"),
    "mode": ("str", "scheduled"),
    "action": ("str", "noop"),
    "notify": ("str", "post"),
    "notify_silent": ("bool", "true"),
    "daily_thread": ("str", "news"),
    "timezone": ("str", "UTC"),
    "enabled": ("bool", "true"),
    "action_args": ("mapping", "{key: value}"),
    "every_day_at": ("str", '"09:00"'),
    "interval_minutes": ("int", "30"),
    "window_start": ("str", '"09:00"'),
    "window_end": ("str", '"11:00"'),
    "fuzzy_method": ("str", "hash"),
    "on_window_missed": ("str", "notify"),
    "space": ("str", "general"),
    "timeout_seconds": ("int", "600"),
    "memory": ("bool", "true"),
    "persona": ("str", "guide"),
    "depends_on": ("str_list", "[morning]"),
    "on_chain_failure": ("str", "abort_notify"),
    "every_week_on": ("day_or_days", "[monday, friday]"),
    "chain_every_run": ("bool", "true"),
}

_KIND_WORDS = {
    "str": "a string",
    "bool": "a bool",
    "int": "an integer",
    "mapping": "a mapping",
    "str_list": "a list of strings",
    "day_or_days": "a string or a list of strings",
}


def _is_job_int(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, str):
        try:
            int(value)
        except ValueError:
            return False
        return True
    return False


def _kind_matches(kind: str, value: Any) -> bool:
    if kind == "str":
        return isinstance(value, str)
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "int":
        return _is_job_int(value)
    if kind == "mapping":
        return isinstance(value, dict)
    if kind == "str_list":
        return isinstance(value, list) and all(isinstance(x, str) for x in value)
    return isinstance(value, str) or (
        isinstance(value, list) and all(isinstance(x, str) for x in value)
    )


def _check_job_types(jid: str, raw: dict[str, Any]) -> None:
    """Reject values whose type differs from the schedule schema (None included)."""
    keys = ["id"] + [k for k in raw if k != "id"]
    for key in keys:
        if key not in raw or key not in _JOB_KEY_TYPES:
            continue
        kind, example = _JOB_KEY_TYPES[key]
        value = raw[key]
        if value is None:
            raise ScheduleConfigError(
                f"job {jid}: {key} must not be null",
                hint=f"use {key}: {example} or remove the key to use the default",
            )
        if _kind_matches(kind, value):
            continue
        path = key
        expected = _KIND_WORDS[kind]
        shown = value
        if kind in ("str_list", "day_or_days") and isinstance(value, list):
            for i, item in enumerate(value):
                if not isinstance(item, str):
                    path, expected, shown = f"{key}[{i}]", "a string", item
                    break
        raise ScheduleConfigError(
            f"job {jid}: {path} must be {expected}, got {shown!r}",
            hint=f"use {key}: {example}",
        )


def check_patrol_approvers(
    job_id: str, action_args: Mapping[str, Any]
) -> tuple[str, ...] | None:
    """Validate ``action_args.approvers`` of a patrol job; ``None`` when absent."""
    if "approvers" not in action_args:
        return None
    value = action_args["approvers"]
    hint = (
        "use action_args.approvers: [<author id>, ...] "
        "(for Slack, user ids such as U012ABCDEF), or remove the key"
    )
    if not isinstance(value, list) or not value:
        raise ScheduleConfigError(
            f"job {job_id}: action_args.approvers must be a non-empty list "
            f"of author ids, got {value!r}",
            hint=hint,
        )
    for i, item in enumerate(value):
        if not isinstance(item, str) or item.strip() == "":
            raise ScheduleConfigError(
                f"job {job_id}: action_args.approvers[{i}] must be a non-empty "
                f"list item of author ids (non-blank string), got {item!r}",
                hint=hint,
            )
    return tuple(value)


def _unknown_keys_message(prefix: str, unknown: list[Any], allowed: frozenset[str]) -> str:
    parts: list[str] = []
    allowed_list = sorted(allowed)
    for raw_key in sorted(unknown, key=str):
        key = str(raw_key)
        part = key
        matches = difflib.get_close_matches(key, allowed_list, n=1)
        if matches:
            part = f"{key} (did you mean '{matches[0]}'?)"
        parts.append(part)
    return f"{prefix}: unknown keys: {', '.join(parts)}"


def _unknown_keys_error(
    prefix: str, unknown: list[Any], allowed: frozenset[str]
) -> ScheduleConfigError:
    return ScheduleConfigError(
        _unknown_keys_message(prefix, unknown, allowed),
        code="SCHEDULE_UNKNOWN_KEY",
        hint="Allowed: " + ", ".join(sorted(allowed)),
    )


def _reject_unknown_schedule_top_keys(data: dict[str, Any]) -> None:
    """Reject unknown top-level schedule YAML keys."""
    unknown = sorted((k for k in data if k not in _SCHEDULE_TOP_KEYS), key=str)
    if unknown:
        raise _unknown_keys_error("schedule.yaml", unknown, _SCHEDULE_TOP_KEYS)




def _parse_hhmm(s: str) -> tuple[int, int]:
    parts = s.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Not HH:MM format: {s!r}")
    h, m = int(parts[0]), int(parts[1])
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Time out of range: {s!r}")
    return h, m


def _parse_job_hhmm(jid: str, field_name: str, value: Any) -> tuple[int, int]:
    try:
        return _parse_hhmm(value)
    except ValueError as e:
        raise ScheduleConfigError(
            f"job {jid}: {field_name}: {e}",
            hint=f'use {field_name}: "09:00" (HH:MM, 00:00-23:59)',
        ) from e


def _parse_job_int(jid: str, key: str, value: Any, example: str) -> int:
    if not _is_job_int(value):
        raise ScheduleConfigError(
            f"job {jid}: {key} must be an integer, got {value!r}",
            hint=f"use {key}: {example}",
        )
    return int(value)


def _to_minutes_since_midnight(h: int, m: int) -> int:
    return h * 60 + m


def _week_hint() -> str:
    return (
        "use every_week_on: monday or every_week_on: [monday, friday]; "
        f"days: {', '.join(DAY_NAMES)}"
    )


def _parse_every_week_on(jid: str, raw_value: Any) -> Optional[tuple[str, ...]]:
    if raw_value is None:
        return None
    if isinstance(raw_value, str):
        day = raw_value.strip().lower()
        if day not in DAY_NAMES:
            raise ScheduleConfigError(
                f"job {jid}: every_week_on must be one of {DAY_NAMES}: {day!r}",
                hint=_week_hint(),
            )
        return (day,)
    if isinstance(raw_value, list):
        if not raw_value:
            raise ScheduleConfigError(
                f"job {jid}: every_week_on must not be empty", hint=_week_hint()
            )
        seen: set[str] = set()
        days: list[str] = []
        for elem in raw_value:
            day = str(elem).strip().lower()
            if day not in DAY_NAMES:
                raise ScheduleConfigError(
                    f"job {jid}: every_week_on must be one of {DAY_NAMES}: {day!r}",
                    hint=_week_hint(),
                )
            if day in seen:
                raise ScheduleConfigError(
                    f"job {jid}: every_week_on must not contain duplicate days",
                    hint=_week_hint(),
                )
            seen.add(day)
            days.append(day)
        return tuple(sorted(days, key=DAY_NAMES.index))
    raise ScheduleConfigError(
        f"job {jid}: every_week_on must be a string or list of day names",
        hint=_week_hint(),
    )


def _check_timezone(jid: str, name: str) -> str:
    try:
        if not name:
            raise ValueError("empty time zone")
        zoneinfo.ZoneInfo(name)
    except (ValueError, KeyError) as exc:
        raise ScheduleConfigError(
            f"job {jid}: timezone {name!r} is not a valid IANA time zone",
            hint="use an IANA time zone name, for example timezone: UTC or timezone: Europe/Paris",
        ) from exc
    return name


@dataclass
class ScheduleJob:
    id: str
    mode: str  # scheduled | fuzzy_window | interval | chained
    action: str
    notify: str
    notify_silent: bool = False
    timezone: str = field(kw_only=True)
    enabled: bool = True
    action_args: dict[str, Any] = field(default_factory=dict)
    every_day_at: Optional[str] = None
    interval_minutes: Optional[int] = None  # for interval mode (minutes)
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    fuzzy_method: str = "hash"  # hash | random
    on_window_missed: str = "notify"  # notify | silent | mark_done
    space: Optional[str] = None
    timeout_seconds: int = 600
    memory: bool = False
    persona: Optional[str] = None
    depends_on: list[str] = field(default_factory=list)
    on_chain_failure: str = "abort_notify"  # abort_notify | silent
    every_week_on: Optional[tuple[str, ...]] = None  # weekdays to run (None = daily)
    # chained + chain_every_run: fire right after every successful run of a
    # depends_on job (not once per day). The upstream job's output text is
    # handed over via ``upstream_output`` (LLM skill: fills ``$ARGUMENTS``; when
    # the body has none, an ``## Upstream output`` section is appended;
    # script-only skill: UTF-8 file; path in env ``MLTGNT_UPSTREAM_FILE``).
    chain_every_run: bool = False
    daily_thread: Optional[str] = None
    upstream_output: Optional[str] = None  # runtime only; never parsed from YAML

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, default_timezone: str) -> "ScheduleJob":
        if not isinstance(raw, dict):
            raise ScheduleConfigError(
                f"job entry must be a dict, got {type(raw).__name__}",
                hint="write each job as a mapping with id, mode and action",
            )
        if "id" in raw and raw["id"] is None:
            raise ScheduleConfigError(
                "job <unknown>: id must not be null",
                hint="set id to a job name, for example id: morning",
            )
        if "on_exit" in raw:
            jid_for_msg = raw.get("id", "<unknown>")
            raise ScheduleConfigError(
                f"job {jid_for_msg}: on_exit was removed. Remove the key; "
                f'when there is nothing to do, print "{format_status_line("SKIPPED")}" '
                "and exit 0.",
                hint=(
                    "remove the on_exit key; when there is nothing to do, print "
                    f'"{format_status_line("SKIPPED")}" and exit 0'
                ),
            )
        removed_notify = raw.get("notify")
        if removed_notify in ("slack_secretary", "slack_custom") or "slack_channel" in raw:
            jid_removed = raw.get("id", "<unknown>")
            old_channel = raw.get("slack_channel")
            old_channel = str(old_channel).strip() if old_channel else ""
            channel_hint = old_channel or "<channel>"
            if removed_notify == "slack_secretary":
                raise ScheduleConfigError(
                    f"job {jid_removed}: notify: slack_secretary was removed",
                    hint="use notify: post",
                )
            if removed_notify == "slack_custom":
                raise ScheduleConfigError(
                    f"job {jid_removed}: notify: slack_custom was removed",
                    hint=f"use notify: post with space: {channel_hint}",
                )
            raise ScheduleConfigError(
                f"job {jid_removed}: slack_channel was removed",
                hint=f"use notify: post with space: {channel_hint}",
            )
        unknown_job = sorted((k for k in raw if k not in _JOB_KEYS), key=str)
        if unknown_job:
            prefix = f"job {raw['id']}" if "id" in raw else "job <unknown>"
            raise _unknown_keys_error(prefix, unknown_job, _JOB_KEYS)
        for required in ("id", "mode", "action"):
            if required not in raw:
                prefix = f"job {raw['id']}" if "id" in raw else "job <unknown>"
                raise ScheduleConfigError(
                    f"{prefix}: missing required key '{required}'",
                    hint=f"add {required}: {_REQUIRED_EXAMPLES[required]}",
                )

        if not isinstance(raw["id"], str):
            raise ScheduleConfigError(
                f"job <unknown>: id must be a string, got {raw['id']!r}",
                hint="use id: morning",
            )
        jid = raw["id"]
        _check_job_types(jid, raw)
        mode = raw["mode"]
        action = raw["action"]
        if action not in SCHEDULE_ACTIONS:
            raise ScheduleConfigError(
                f"job {jid}: unknown action {action!r}",
                hint=(
                    f"use one of: {', '.join(SCHEDULE_ACTIONS)}; "
                    "for application work, write a script-only skill and run it with `action: skill`"
                ),
            )
        notify = raw.get("notify", "silent")
        tz = _check_timezone(jid, raw.get("timezone", default_timezone))
        enabled_raw = raw.get("enabled", True)
        if not isinstance(enabled_raw, bool):
            raise ScheduleConfigError(
                f"job {jid}: enabled must be a bool, got {enabled_raw!r}",
                hint="use enabled: true or enabled: false",
            )
        enabled = enabled_raw
        args = raw.get("action_args", {})
        if not isinstance(args, dict):
            raise ScheduleConfigError(
                f"job {jid}: action_args must be a dict",
                hint="use action_args: {key: value} or omit the key",
            )
        if action == "patrol":
            check_patrol_approvers(jid, args)
        if "enable_pipeline" in args:
            raise ScheduleConfigError(
                f"job {jid}: action_args.enable_pipeline was removed. "
                "Chain skills with a separate job using mode: chained and "
                "chain_every_run: true.",
                hint=(
                    "chain skills with a separate job using mode: chained "
                    "and chain_every_run: true"
                ),
            )
        timeout = _parse_job_int(
            jid,
            "timeout_seconds",
            args.get("timeout_seconds", raw.get("timeout_seconds", 600)),
            "600",
        )

        every = raw.get("every_day_at")
        interval_min = raw.get("interval_minutes")
        ws = raw.get("window_start")
        we = raw.get("window_end")
        fuzzy_method = raw.get("fuzzy_method", "hash")
        on_missed = raw.get("on_window_missed", "notify")
        space = raw.get("space")
        space = space.strip() if space else None

        depends_on: list[str] = list(raw.get("depends_on", []))
        chain_failure_raw = raw.get("on_chain_failure", "abort_notify")
        if (
            not isinstance(chain_failure_raw, str)
            or chain_failure_raw not in _CHAIN_FAILURE_VALUES
        ):
            raise ScheduleConfigError(
                f"job {jid}: on_chain_failure must be one of "
                f"{', '.join(_CHAIN_FAILURE_VALUES)}, got {chain_failure_raw!r}",
                hint="use " + " or ".join(f"on_chain_failure: {v}" for v in _CHAIN_FAILURE_VALUES),
            )
        on_chain_failure = chain_failure_raw
        chain_every_run = raw.get("chain_every_run", False)
        if chain_every_run:
            if mode != "chained":
                raise ScheduleConfigError(
                    f"job {jid}: chain_every_run requires mode: chained",
                    hint="set mode: chained",
                )
            if not depends_on:
                raise ScheduleConfigError(
                    f"job {jid}: chain_every_run requires depends_on",
                    hint="add depends_on: [<job id>]",
                )

        if mode == "scheduled":
            if not every:
                raise ScheduleConfigError(
                    f"job {jid}: scheduled requires every_day_at",
                    hint='add every_day_at: "09:00"',
                )
            _parse_job_hhmm(jid, "every_day_at", every)
        elif mode == "interval":
            if not interval_min or _parse_job_int(jid, "interval_minutes", interval_min, "30") <= 0:
                raise ScheduleConfigError(
                    f"job {jid}: interval requires interval_minutes > 0",
                    hint="use interval_minutes: 30",
                )
        elif mode == "fuzzy_window":
            if not ws or not we:
                raise ScheduleConfigError(
                    f"job {jid}: fuzzy_window requires window_start and window_end",
                    hint='add window_start: "09:00" and window_end: "11:00"',
                )
            sh, sm = _parse_job_hhmm(jid, "window_start", ws)
            eh, em = _parse_job_hhmm(jid, "window_end", we)
            s_min = _to_minutes_since_midnight(sh, sm)
            e_min = _to_minutes_since_midnight(eh, em)
            if s_min > e_min:
                raise ScheduleConfigError(
                    f"job {jid}: overnight windows are forbidden (window_start > window_end)",
                    hint=(
                        "make window_start earlier than window_end, "
                        "or split the window into two jobs"
                    ),
                )
        elif mode == "chained":
            # chained: trigger when all depends_on complete. every_day_at is optional fallback
            if every:
                _parse_job_hhmm(jid, "every_day_at", every)
        else:
            raise ScheduleConfigError(
                f"job {jid}: unknown mode: {mode}",
                hint="use one of: scheduled, fuzzy_window, interval, chained",
            )

        if fuzzy_method not in _FUZZY_METHODS:
            raise ScheduleConfigError(
                f"job {jid}: fuzzy_method must be hash or random",
                hint=f"use one of: {', '.join(_FUZZY_METHODS)}",
            )
        if on_missed not in _WINDOW_MISSED_VALUES:
            raise ScheduleConfigError(
                f"job {jid}: on_window_missed is invalid",
                hint=f"use one of: {', '.join(_WINDOW_MISSED_VALUES)}",
            )
        if notify not in _NOTIFY_VALUES:
            raise ScheduleConfigError(
                f"job {jid}: notify is invalid",
                hint=f"use one of: {', '.join(_NOTIFY_VALUES)}",
            )
        if space and notify != "post":
            raise ScheduleConfigError(
                f"job {jid}: space requires notify: post",
                hint="add notify: post or remove space",
            )
        daily_thread: Optional[str] = None
        if "daily_thread" in raw:
            dt_raw = raw["daily_thread"]
            if not isinstance(dt_raw, str) or not dt_raw.strip():
                raise ScheduleConfigError(
                    f"job {jid}: daily_thread must be a non-empty string, got {dt_raw!r}",
                    hint="use daily_thread: <group name>, for example daily_thread: news",
                )
            if notify != "post":
                raise ScheduleConfigError(
                    f"job {jid}: daily_thread requires notify: post",
                    hint="add notify: post or remove daily_thread",
                )
            daily_thread = dt_raw.strip()

        notify_silent_raw = raw.get("notify_silent", False)
        if not isinstance(notify_silent_raw, bool):
            raise ScheduleConfigError(
                f"job {jid}: notify_silent must be a bool",
                hint="use notify_silent: true or notify_silent: false",
            )
        notify_silent = notify_silent_raw

        memory = raw.get("memory", False)
        persona = raw.get("persona")
        persona = persona.strip() if persona else None

        every_week_on = _parse_every_week_on(jid, raw.get("every_week_on"))
        if every_week_on is not None and mode in ("interval", "chained"):
            raise ScheduleConfigError(
                f"job {jid}: every_week_on is only valid for mode scheduled or fuzzy_window",
                hint="remove every_week_on or use mode: scheduled or fuzzy_window",
            )

        return cls(
            id=jid,
            mode=mode,
            action=action,
            notify=notify,
            notify_silent=notify_silent,
            daily_thread=daily_thread,
            timezone=tz,
            enabled=enabled,
            action_args=args,
            every_day_at=every if every else None,
            interval_minutes=(
                _parse_job_int(jid, "interval_minutes", interval_min, "30") if interval_min else None
            ),
            window_start=ws if ws else None,
            window_end=we if we else None,
            fuzzy_method=fuzzy_method,
            on_window_missed=on_missed,
            space=space,
            timeout_seconds=timeout,
            memory=memory,
            persona=persona,
            depends_on=depends_on,
            on_chain_failure=on_chain_failure,
            every_week_on=every_week_on,
            chain_every_run=chain_every_run,
        )

    def target_hhmm_scheduled(self) -> tuple[int, int]:
        assert self.every_day_at
        return _parse_hhmm(self.every_day_at)

    def window_minutes(self) -> tuple[int, int, int]:
        """Returns: (start_min, end_min, span_minutes closed interval)."""
        assert self.window_start and self.window_end
        sh, sm = _parse_hhmm(self.window_start)
        eh, em = _parse_hhmm(self.window_end)
        s_min = _to_minutes_since_midnight(sh, sm)
        e_min = _to_minutes_since_midnight(eh, em)
        span = e_min - s_min + 1
        return s_min, e_min, span


ActionFn = Callable[["ScheduleJob"], "Outcome"]

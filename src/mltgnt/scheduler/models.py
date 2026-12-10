from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

from mltgnt.exceptions import ConfigError


DAY_NAMES = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

_SCHEDULE_TOP_KEYS: frozenset[str] = frozenset({"jobs"})

_JOB_KEYS: frozenset[str] = frozenset({
    "id",
    "mode",
    "action",
    "notify",
    "notify_silent",
    "timezone",
    "enabled",
    "action_args",
    "every_day_at",
    "interval_minutes",
    "window_start",
    "window_end",
    "fuzzy_method",
    "on_window_missed",
    "slack_channel",
    "timeout_seconds",
    "memory",
    "persona",
    "depends_on",
    "on_chain_failure",
    "every_week_on",
    "on_exit",
    "chain_every_run",
})

_ON_EXIT_KEYS: frozenset[str] = frozenset({"nonzero"})


def _schedule_unknown_key_error(where: str, unknown: list[str], allowed: frozenset[str]) -> ConfigError:
    paths = ", ".join(sorted(unknown))
    allowed_hint = ", ".join(sorted(allowed))
    return ConfigError(
        f"{where}: unknown key(s): {paths}",
        code="SCHEDULE_UNKNOWN_KEY",
        hint=f"Allowed: {allowed_hint}",
    )


def reject_unknown_schedule_top_keys(data: dict[str, Any]) -> None:
    """Reject unknown top-level schedule YAML keys (Issue #9173)."""
    unknown = sorted(k for k in data if k not in _SCHEDULE_TOP_KEYS)
    if unknown:
        raise _schedule_unknown_key_error("schedule.yaml", unknown, _SCHEDULE_TOP_KEYS)
    if "jobs" not in data:
        raise _schedule_unknown_key_error(
            "schedule.yaml",
            ["<missing jobs>"],
            _SCHEDULE_TOP_KEYS,
        )


@dataclass
class OnExitPolicy:
    nonzero: Literal["fail", "skip"] = "fail"
_DEFAULT_TIMEZONE = "Asia/Tokyo"


def _parse_hhmm(s: str) -> tuple[int, int]:
    parts = s.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Not HH:MM format: {s!r}")
    h, m = int(parts[0]), int(parts[1])
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Time out of range: {s!r}")
    return h, m


def _to_minutes_since_midnight(h: int, m: int) -> int:
    return h * 60 + m


@dataclass
class ScheduleJob:
    id: str
    mode: str  # scheduled | fuzzy_window | interval | chained
    action: str
    notify: str
    notify_silent: bool = False
    timezone: str = _DEFAULT_TIMEZONE
    enabled: bool = True
    action_args: dict[str, Any] = field(default_factory=dict)
    every_day_at: Optional[str] = None
    interval_minutes: Optional[int] = None  # for interval mode (minutes)
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    fuzzy_method: str = "hash"  # hash | random
    on_window_missed: str = "notify"  # notify | silent | mark_done
    slack_channel: Optional[str] = None
    timeout_seconds: int = 600
    memory: bool = False
    persona: Optional[str] = None
    depends_on: list[str] = field(default_factory=list)
    on_chain_failure: str = "abort_notify"  # abort_notify | silent
    every_week_on: Optional[str] = None  # "monday" | ... | "sunday" (None = daily)
    on_exit: Optional[OnExitPolicy] = None
    # chained + chain_every_run: fire right after every successful run of a
    # depends_on job (not once per day). The upstream job's output text is
    # handed over via ``upstream_output``.
    chain_every_run: bool = False
    upstream_output: Optional[str] = None  # runtime only; never parsed from YAML

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, default_timezone: str = _DEFAULT_TIMEZONE) -> "ScheduleJob":
        if not isinstance(raw, dict):
            raise ValueError(f"job entry must be a dict, got {type(raw).__name__}")
        unknown_job = sorted(k for k in raw if k not in _JOB_KEYS)
        if unknown_job:
            jid_hint = str(raw.get("id", "?"))
            raise _schedule_unknown_key_error(f"job {jid_hint}", unknown_job, _JOB_KEYS)

        jid = str(raw["id"])
        mode = str(raw["mode"])
        action = str(raw["action"])
        notify = str(raw.get("notify", "silent"))
        tz = str(raw.get("timezone", default_timezone))
        enabled = bool(raw.get("enabled", True))
        args = raw.get("action_args") or {}
        if not isinstance(args, dict):
            raise ValueError(f"job {jid}: action_args must be a dict")
        timeout = int(args.get("timeout_seconds", raw.get("timeout_seconds", 600)))

        every = raw.get("every_day_at")
        interval_min = raw.get("interval_minutes")
        ws = raw.get("window_start")
        we = raw.get("window_end")
        fuzzy_method = str(raw.get("fuzzy_method", "hash"))
        on_missed = str(raw.get("on_window_missed", "notify"))
        slack_ch = raw.get("slack_channel")
        slack_ch = str(slack_ch).strip() if slack_ch else None

        depends_on_raw = raw.get("depends_on") or []
        if isinstance(depends_on_raw, list):
            depends_on = [str(x) for x in depends_on_raw]
        else:
            depends_on = []
        on_chain_failure = str(raw.get("on_chain_failure", "abort_notify"))
        chain_every_run = bool(raw.get("chain_every_run", False))
        if chain_every_run:
            if mode != "chained":
                raise ValueError(f"job {jid}: chain_every_run requires mode: chained")
            if not depends_on:
                raise ValueError(f"job {jid}: chain_every_run requires depends_on")

        if mode == "scheduled":
            if not every:
                raise ValueError(f"job {jid}: scheduled requires every_day_at")
            _parse_hhmm(str(every))
        elif mode == "interval":
            if not interval_min or int(interval_min) <= 0:
                raise ValueError(f"job {jid}: interval requires interval_minutes > 0")
        elif mode == "fuzzy_window":
            if not ws or not we:
                raise ValueError(f"job {jid}: fuzzy_window requires window_start/end")
            sh, sm = _parse_hhmm(str(ws))
            eh, em = _parse_hhmm(str(we))
            s_min = _to_minutes_since_midnight(sh, sm)
            e_min = _to_minutes_since_midnight(eh, em)
            if s_min > e_min:
                raise ValueError(
                    f"job {jid}: overnight windows are forbidden (window_start > window_end)"
                )
        elif mode == "chained":
            # chained: trigger when all depends_on complete. every_day_at is optional fallback
            if every:
                _parse_hhmm(str(every))
        else:
            raise ValueError(f"job {jid}: unknown mode: {mode}")

        if fuzzy_method not in ("hash", "random"):
            raise ValueError(f"job {jid}: fuzzy_method must be hash or random")
        if on_missed not in ("notify", "silent", "mark_done"):
            raise ValueError(f"job {jid}: on_window_missed is invalid")
        if notify not in ("silent", "slack_secretary", "slack_custom"):
            raise ValueError(f"job {jid}: notify is invalid")
        if notify == "slack_custom" and not slack_ch:
            raise ValueError(f"job {jid}: slack_custom requires slack_channel")

        notify_silent_raw = raw.get("notify_silent", False)
        if not isinstance(notify_silent_raw, bool):
            raise ValueError(f"job {jid}: notify_silent must be a bool")
        notify_silent = notify_silent_raw

        memory = bool(raw.get("memory", False))
        persona = raw.get("persona")
        persona = str(persona).strip() if persona else None

        every_week_on_raw = raw.get("every_week_on")
        every_week_on = str(every_week_on_raw).strip().lower() if every_week_on_raw else None
        if every_week_on and every_week_on not in DAY_NAMES:
            raise ValueError(
                f"job {jid}: every_week_on must be one of {DAY_NAMES}: {every_week_on!r}"
            )

        raw_on_exit = raw.get("on_exit")
        if raw_on_exit is not None:
            if not isinstance(raw_on_exit, dict):
                raise ValueError(f"on_exit must be a dict, got {type(raw_on_exit).__name__}")
            unknown_on_exit = sorted(k for k in raw_on_exit if k not in _ON_EXIT_KEYS)
            if unknown_on_exit:
                paths = [f"on_exit.{k}" for k in unknown_on_exit]
                raise _schedule_unknown_key_error(f"job {jid}", paths, _ON_EXIT_KEYS)
            nonzero = raw_on_exit.get("nonzero")
            if nonzero is None:
                raise ValueError("on_exit.nonzero is required")
            if nonzero not in ("fail", "skip"):
                raise ValueError(
                    f"on_exit.nonzero must be 'fail' or 'skip', got '{nonzero}'"
                )
            on_exit: Optional[OnExitPolicy] = OnExitPolicy(nonzero=nonzero)
        else:
            on_exit = None

        return cls(
            id=jid,
            mode=mode,
            action=action,
            notify=notify,
            notify_silent=notify_silent,
            timezone=tz,
            enabled=enabled,
            action_args=args,
            every_day_at=str(every) if every else None,
            interval_minutes=int(interval_min) if interval_min else None,
            window_start=str(ws) if ws else None,
            window_end=str(we) if we else None,
            fuzzy_method=fuzzy_method,
            on_window_missed=on_missed,
            slack_channel=slack_ch,
            timeout_seconds=timeout,
            memory=memory,
            persona=persona,
            depends_on=depends_on,
            on_chain_failure=on_chain_failure,
            every_week_on=every_week_on,
            on_exit=on_exit,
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


ActionFn = Callable[["ScheduleJob"], tuple[bool, str]]

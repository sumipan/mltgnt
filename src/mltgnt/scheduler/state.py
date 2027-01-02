from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.parse
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

from mltgnt._atomic_write import atomic_write_text as _atomic_write_text


_log = logging.getLogger(__name__)

# One token per process: a restarted scheduler may get the same pid as the
# process that left a marker behind, but never the same token.
_PROCESS_TOKEN = uuid.uuid4().hex

_MARKER_VERSION = 2
_KNOWN_VERSION = 1


@dataclass(frozen=True)
class RunningMarker:
    """Contents of ``<state_dir>/running/<job_id>.json``."""

    job_id: str
    pid: int
    started_at: datetime
    token: str = ""
    run_date: date | None = None
    daily: bool | None = None


@dataclass(frozen=True)
class KnownJob:
    """Contents of ``<state_dir>/known/<job_id>.json``."""

    every_day_at: str | None
    timezone: str
    since: datetime
    job_id: str = field(default="", compare=False)


@dataclass(frozen=True)
class DailyMark:
    """A ``done`` / ``failed`` / ``skipped`` mark and the instant it was written."""

    status: Literal["done", "failed", "skipped"]
    settled_at: datetime


def pid_alive(pid: int) -> bool:
    """Return True when a process with ``pid`` exists."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def marker_is_live(marker: RunningMarker) -> bool:
    """Return True when the process that wrote ``marker`` is still running.

    A marker with this process's pid is live only when it carries this
    process's token; otherwise it was left by an earlier process that had the
    same pid.
    """
    if marker.pid == os.getpid():
        return marker.token == _PROCESS_TOKEN
    return pid_alive(marker.pid)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(path, text)


def _hash_offset(job_id: str, local_date: str, salt: str, span: int) -> int:
    if span <= 0:
        return 0
    payload = f"{job_id}|{local_date}|{salt}".encode("utf-8")
    h = hashlib.sha256(payload).hexdigest()
    return int(h[:12], 16) % span


def _encode_group(group: str) -> str:
    enc = urllib.parse.quote(group, safe="")
    if enc.startswith("."):
        enc = "%2E" + enc[1:]
    return enc


class SchedulePaths:
    def __init__(self, state_dir: Path):
        self.state_dir = state_dir
        self.done_dir = state_dir / "done"
        self.planned_dir = state_dir / "planned"
        self.missed_dir = state_dir / "missed"
        self.failed_dir = state_dir / "failed"
        self.skipped_dir = state_dir / "skipped"
        self.daily_thread_dir = state_dir / "daily_thread"
        self.interval_dir = state_dir / "interval"
        self.running_dir = state_dir / "running"
        self.unsent_dir = state_dir / "unsent"
        self.known_dir = state_dir / "known"

    def running_path(self, job_id: str) -> Path:
        return self.running_dir / f"{job_id}.json"

    def read_running(self, job_id: str) -> RunningMarker | None:
        """Return the marker for ``job_id``; ``None`` when missing or unreadable."""
        path = self.running_path(job_id)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            pid = data["pid"]
            if isinstance(pid, bool) or not isinstance(pid, int):
                return None
            token = data.get("token", "")
            daily = data.get("daily")
            run_date_raw = data.get("run_date")
            if not isinstance(token, str):
                return None
            if daily is not None and not isinstance(daily, bool):
                return None
            run_date = (
                date.fromisoformat(run_date_raw) if run_date_raw is not None else None
            )
            return RunningMarker(
                job_id=str(data["job_id"]),
                pid=pid,
                started_at=datetime.fromisoformat(str(data["started_at"])),
                token=token,
                run_date=run_date,
                daily=daily,
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def claim_running(self, marker: RunningMarker) -> RunningMarker | None:
        """Create the marker exclusively.

        Returns ``None`` on success, or the holder when a live process owns it.
        Markers of dead processes and unreadable markers are replaced.
        """
        path = self.running_path(marker.job_id)
        self.running_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "version": _MARKER_VERSION,
                "job_id": marker.job_id,
                "started_at": marker.started_at.isoformat(timespec="seconds"),
                "pid": marker.pid,
                "token": marker.token,
                "run_date": (
                    marker.run_date.isoformat() if marker.run_date is not None else None
                ),
                "daily": marker.daily,
            }
        )
        tmp = self.running_dir / f".{marker.job_id}.{uuid.uuid4().hex}.tmp"
        try:
            atomic_write_text(tmp, payload)
            for attempt in range(2):
                try:
                    os.link(tmp, path)
                    return None
                except FileExistsError:
                    pass
                holder = self.read_running(marker.job_id)
                if holder is not None and marker_is_live(holder):
                    return holder
                if attempt == 1:
                    break
                reason = (
                    "unreadable marker"
                    if holder is None
                    else f"process {holder.pid} is not running (or was replaced)"
                )
                _log.warning(
                    "removing stale running file %s: %s", path, reason
                )
                path.unlink(missing_ok=True)
            holder = self.read_running(marker.job_id)
            if holder is not None:
                return holder
            return RunningMarker(marker.job_id, 0, marker.started_at)
        finally:
            tmp.unlink(missing_ok=True)

    def release_running(
        self, job_id: str, pid: int, token: str = _PROCESS_TOKEN
    ) -> None:
        """Remove the marker only when it names ``pid`` and ``token``."""
        holder = self.read_running(job_id)
        if holder is None or holder.pid != pid or holder.token != token:
            return
        self.running_path(job_id).unlink(missing_ok=True)

    def known_path(self, job_id: str) -> Path:
        return self.known_dir / f"{job_id}.json"

    def read_known(self, job_id: str) -> KnownJob | None:
        """Return the known-job record; ``None`` when missing or unreadable."""
        path = self.known_path(job_id)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            _log.warning(
                "cannot read known-job record %s: %s; it is replaced, "
                "check state directory permissions",
                path,
                exc,
            )
            return None
        try:
            data = json.loads(text)
            if not isinstance(data, dict) or data.get("version") != _KNOWN_VERSION:
                raise ValueError("not a version 1 record")
            every = data["every_day_at"]
            tz = data["timezone"]
            if (every is not None and not isinstance(every, str)) or not isinstance(
                tz, str
            ):
                raise ValueError("bad field type")
            since = datetime.fromisoformat(str(data["since"]))
            if since.tzinfo is None:
                raise ValueError("since has no time zone")
        except (ValueError, KeyError, TypeError) as exc:
            _log.warning(
                "known-job record %s is unreadable (%s); it is replaced and "
                "missed runs before now are not reported",
                path,
                exc,
            )
            return None
        return KnownJob(every_day_at=every, timezone=tz, since=since, job_id=job_id)

    def write_known(self, known: KnownJob, job_id: str | None = None) -> None:
        """Write the record; the job id is ``job_id`` or ``known.job_id``."""
        target = job_id if job_id is not None else known.job_id
        if not target:
            raise ValueError("write_known needs a job id (KnownJob.job_id or job_id=)")
        payload = json.dumps(
            {
                "version": _KNOWN_VERSION,
                "every_day_at": known.every_day_at,
                "timezone": known.timezone,
                "since": known.since.isoformat(),
            }
        )
        atomic_write_text(self.known_path(target), payload)

    def read_mark(self, job_id: str, d: date) -> DailyMark | None:
        """Return the daily mark of ``job_id`` under ``d``.

        When several marks exist, ``failed`` wins over ``skipped`` over ``done``.
        """
        for status, path in (
            ("failed", self.failed_path(job_id, d)),
            ("skipped", self.skipped_path(job_id, d)),
            ("done", self.done_path(job_id, d)),
        ):
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if not path.is_file():
                continue
            return DailyMark(
                status=status,  # type: ignore[arg-type]
                settled_at=datetime.fromtimestamp(mtime, tz=UTC),
            )
        return None

    def done_path(self, job_id: str, d: date) -> Path:
        return self.done_dir / f"{job_id}_{d.isoformat()}.done"

    def planned_path(self, job_id: str, d: date) -> Path:
        return self.planned_dir / f"{job_id}_{d.isoformat()}.json"

    def missed_path(self, job_id: str, d: date) -> Path:
        return self.missed_dir / f"{job_id}_{d.isoformat()}.flag"

    def failed_path(self, job_id: str, d: date) -> Path:
        return self.failed_dir / f"{job_id}_{d.isoformat()}.failed"

    def skipped_path(self, job_id: str, d: date) -> Path:
        return self.skipped_dir / f"{job_id}_{d.isoformat()}.skipped"

    def daily_thread_path(self, group: str, d: date) -> Path:
        return self.daily_thread_dir / f"{_encode_group(group)}_{d.isoformat()}.json"

    def load_daily_thread(self, group: str, d: date) -> dict[str, str]:
        p = self.daily_thread_path(group, d)
        if not p.exists():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except OSError as e:
            raise ValueError(f"cannot read daily thread file {p}: {e}") from e
        except ValueError as e:
            raise ValueError(f"invalid JSON in daily thread file {p}: {e}") from e
        if not isinstance(data, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in data.items()
        ):
            raise ValueError(f"daily thread file {p} must be an object of string to string")
        return data

    def save_daily_thread(self, group: str, d: date, parents: dict[str, str]) -> None:
        atomic_write_text(
            self.daily_thread_path(group, d), json.dumps(parents, sort_keys=True)
        )

    def interval_last_fired_path(self, job_id: str) -> Path:
        return self.interval_dir / f"{job_id}.last"

    def write_interval_last_fired(self, job_id: str, dt: datetime) -> None:
        atomic_write_text(self.interval_last_fired_path(job_id), dt.isoformat())

    def load_all_interval_last_fired(self) -> dict[str, datetime]:
        result: dict[str, datetime] = {}
        if not self.interval_dir.exists():
            return result
        for p in self.interval_dir.glob("*.last"):
            job_id = p.stem
            try:
                result[job_id] = datetime.fromisoformat(
                    p.read_text(encoding="utf-8").strip()
                )
            except (ValueError, OSError):
                continue
        return result

    def save_unsent(self, job_id: str, d: date, text: str) -> Path:
        """Keep a report text that could not be posted; return the file path."""
        path = self.unsent_dir / f"{job_id}_{uuid.uuid4().hex[:12]}_{d.isoformat()}.txt"
        atomic_write_text(path, text)
        return path

    def prune(self, today: date, keep_days: int = 30) -> int:
        """Delete dated state files older than ``today - keep_days``.

        Covers the done / planned / missed / failed / skipped / daily_thread / unsent directories
        (``<job_id>_<YYYY-MM-DD>.<ext>``). Files whose date cannot be parsed
        are kept; ``interval_dir`` is never touched. Returns the number of
        files deleted.
        """
        if keep_days < 1:
            raise ValueError(f"keep_days must be >= 1, got {keep_days}")
        cutoff = today - timedelta(days=keep_days)
        removed = 0
        for d in (
            self.done_dir,
            self.planned_dir,
            self.missed_dir,
            self.failed_dir,
            self.skipped_dir,
            self.daily_thread_dir,
            self.unsent_dir,
        ):
            if not d.is_dir():
                continue
            for p in d.iterdir():
                _, sep, date_part = p.stem.rpartition("_")
                if not sep:
                    continue
                try:
                    file_date = date.fromisoformat(date_part)
                except ValueError:
                    continue
                if file_date >= cutoff:
                    continue
                try:
                    if not p.is_file():
                        continue
                    p.unlink(missing_ok=True)
                except OSError:
                    continue
                removed += 1
        return removed

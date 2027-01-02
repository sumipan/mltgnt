"""mltgnt.memory.migrate — move a memory store to format version 2 and remove legacy tool-trace paragraphs.

This is the only place that reads the old (version 1) forms:

- timestamps ``YYYY-MM-DD HH:MM``, naive ISO (taken in ``tz``) and aware ISO
  (``Z`` included; the same instant is kept, written in ``tz``)
- ``source_tag`` with brackets (``[slack]`` -> ``slack``)
- ``dedupe_key`` (kept as ``key``); ``slack-direct:<space>:<thread>:<message>:<role>``
  keys also give ``ref``
- ``layer`` is dropped

Targets per persona: episodes (``<name>.jsonl``, ``<name>/episodes.jsonl``,
``<name>/episodes/YYYY-MM.jsonl``), semantic memory (``<name>/semantic.jsonl``)
and the reflection state (``.reflect-state.json`` at the store or persona
level). Every other file is left alone and reported as ignored.

Episodes whose content starts with ``[tool: `` / ``[result: `` paragraphs lose
those paragraphs (``preferences`` entries are left as they are). On a version 2
store only episode files are read, and the command does nothing when no record
needs it.
"""
from __future__ import annotations

import json
import re
import dataclasses
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from mltgnt._atomic_write import atomic_write_text
from mltgnt._jsonl_lines import numbered_jsonl_lines
from mltgnt.memory._format import (
    CODE_RECORD_INVALID,
    STORE_VERSION,
    MemoryEntry,
    MemoryFormatError,
    MemoryRef,
    entry_from_json,
    entry_to_json,
    format_timestamp,
    read_store_version,
    strip_legacy_tool_trace_paragraphs,
    write_store_marker,
)
from mltgnt.memory.semantic import SemanticEntry

__all__ = ["FileReport", "MigrateReport", "migrate_store"]

_REFLECT_STATE_NAME = ".reflect-state.json"
_UNREADABLE_SUFFIX = ".unreadable.jsonl"
_MONTH_FILE_RE = re.compile(r"^\d{4}-\d{2}\.jsonl$")
_BRACKET_SOURCE_RE = re.compile(r"^\[([a-z0-9-]+)\]$")
_BARE_SOURCE_RE = re.compile(r"^[a-z0-9-]+$")
_LEGACY_DIRECT_KEY_PREFIX = "slack-direct:"
_V1_EPISODE_FIELDS = frozenset(
    {"timestamp", "role", "content", "source_tag", "layer", "dedupe_key", "peer", "tool_trace"}
)

EPISODES = "episodes"
SEMANTIC = "semantic"
REFLECT_STATE = "reflect-state"


@dataclass
class FileReport:
    """One target file: lines to migrate and lines that cannot be migrated."""

    path: Path
    kind: str
    migrated: int = 0
    trace_stripped: int = 0
    unreadable: list[tuple[int, str]] = field(default_factory=list)  # (line number, reason)


@dataclass
class MigrateReport:
    chat_dir: Path
    files: list[FileReport] = field(default_factory=list)
    ignored: list[Path] = field(default_factory=list)
    already_current: bool = False
    dry_run: bool = False
    stopped: bool = False
    backup_dir: Path | None = None
    cleanup_only: bool = False

    @property
    def unreadable_count(self) -> int:
        return sum(len(f.unreadable) for f in self.files)

    @property
    def trace_stripped_count(self) -> int:
        return sum(f.trace_stripped for f in self.files)

    def render(self) -> str:
        """Human-readable summary (one line per file)."""
        if self.already_current:
            return f"{self.chat_dir}: already format version {STORE_VERSION}; nothing to do"
        lines: list[str] = []
        for f in self.files:
            rel = f.path.relative_to(self.chat_dir)
            if self.cleanup_only:
                lines.append(
                    f"{rel} [{f.kind}]: tool trace removed {f.trace_stripped}, "
                    f"unreadable {len(f.unreadable)}"
                )
            else:
                lines.append(
                    f"{rel} [{f.kind}]: migrate {f.migrated}, "
                    f"tool trace removed {f.trace_stripped}, unreadable {len(f.unreadable)}"
                )
            lines.extend(f"  line {n}: {reason}" for n, reason in f.unreadable)
        lines.extend(f"{p.relative_to(self.chat_dir)}: ignored" for p in self.ignored)
        if self.dry_run:
            lines.append(
                f"dry run: nothing written ({self.trace_stripped_count} record(s) with tool trace, "
                f"{self.unreadable_count} unreadable line(s))"
            )
        elif self.stopped:
            lines.append(
                f"stopped: {self.unreadable_count} unreadable line(s); nothing written "
                "(use --skip-unreadable to move them aside)"
            )
        elif self.cleanup_only:
            lines.append(
                f"removed legacy tool-trace paragraphs from {self.trace_stripped_count} record(s); "
                f"format version {STORE_VERSION} unchanged; backup: {self.backup_dir}"
            )
        else:
            lines.append(f"migrated to format version {STORE_VERSION}; backup: {self.backup_dir}")
        return "\n".join(lines)


def _unreadable(reason: str) -> MemoryFormatError:
    return MemoryFormatError(reason, code=CODE_RECORD_INVALID)


# -- old forms ---------------------------------------------------------------


def _legacy_datetime(raw: Any, tz: ZoneInfo) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise _unreadable(f"missing timestamp: {raw!r}")
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise _unreadable(f"unreadable timestamp: {raw!r}") from None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=tz)
    return parsed.astimezone(tz)


def _legacy_timestamp(raw: Any, tz: ZoneInfo) -> str:
    return format_timestamp(_legacy_datetime(raw, tz))


def _legacy_source(raw: Any) -> str:
    if isinstance(raw, str):
        m = _BRACKET_SOURCE_RE.match(raw)
        if m:
            return m.group(1)
        if _BARE_SOURCE_RE.match(raw):
            return raw
    raise _unreadable(f"unreadable source_tag: {raw!r}")


def _legacy_ref(key: str | None) -> MemoryRef | None:
    if key is None or not key.startswith(_LEGACY_DIRECT_KEY_PREFIX):
        return None
    parts = key[len(_LEGACY_DIRECT_KEY_PREFIX):].split(":")
    if len(parts) != 4:
        return None
    space, thread, message, _role = parts
    return MemoryRef(space=space, thread=thread, message=message)


def _optional_str(data: dict[str, Any], name: str) -> str | None:
    value = data.get(name)
    if value is not None and not isinstance(value, str):
        raise _unreadable(f"{name} must be a string")
    return value


def _strip_trace(entry: MemoryEntry) -> tuple[MemoryEntry, bool]:
    """Return ``entry`` with legacy tool-trace paragraphs removed from content.

    ``preferences`` entries are returned as they are, because display shows
    their content without stripping.
    """
    if entry.source == "preferences":
        return entry, False
    new = strip_legacy_tool_trace_paragraphs(entry.content)
    if new == entry.content:
        return entry, False
    return dataclasses.replace(entry, content=new), True


def _clean_episode_line(line: str, tz: ZoneInfo) -> tuple[str, bool]:
    """Strip the tool trace of a line that must already be version 2."""
    entry, stripped = _strip_trace(entry_from_json(line))
    return (entry_to_json(entry), True) if stripped else (line, False)


def _migrate_episode_line(line: str, tz: ZoneInfo) -> tuple[str, bool]:
    try:
        current = entry_from_json(line)
    except MemoryFormatError:
        pass
    else:
        entry, stripped = _strip_trace(current)
        return (entry_to_json(entry), True) if stripped else (line, False)
    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        raise _unreadable(f"invalid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise _unreadable("record must be a JSON object")
    unknown = sorted(set(data) - _V1_EPISODE_FIELDS)
    if unknown:
        raise _unreadable(f"unknown fields: {unknown}")
    role, content = data.get("role"), data.get("content")
    if not isinstance(role, str) or not isinstance(content, str):
        raise _unreadable("role and content must be strings")
    key = _optional_str(data, "dedupe_key")
    entry = MemoryEntry(
        ts=_legacy_datetime(data.get("timestamp"), tz),
        role=role,
        content=content,
        source=_legacy_source(data.get("source_tag")),
        key=key,
        ref=_legacy_ref(key),
        peer=_optional_str(data, "peer"),
        tool_trace=_optional_str(data, "tool_trace"),
    )
    entry, stripped = _strip_trace(entry)
    return entry_to_json(entry), stripped


def _migrate_semantic_line(line: str, tz: ZoneInfo) -> tuple[str, bool]:
    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        raise _unreadable(f"invalid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise _unreadable("record must be a JSON object")
    data = {**data, "ts": _legacy_timestamp(data.get("ts"), tz)}
    try:
        entry = SemanticEntry.from_dict(data)
    except MemoryFormatError as exc:
        raise _unreadable(str(exc)) from None
    return json.dumps(entry.to_dict(), ensure_ascii=False), False


# -- files -------------------------------------------------------------------


@dataclass
class _Plan:
    report: FileReport
    out_lines: list[str] = field(default_factory=list)
    unreadable_lines: list[str] = field(default_factory=list)
    changed: bool = False


def _plan_jsonl(path: Path, kind: str, tz: ZoneInfo, *, current: bool = False) -> _Plan:
    plan = _Plan(FileReport(path=path, kind=kind))
    if kind != EPISODES:
        convert = _migrate_semantic_line
    elif current:
        convert = _clean_episode_line
    else:
        convert = _migrate_episode_line
    for lineno, line in numbered_jsonl_lines(path.read_text(encoding="utf-8")):
        if not line.strip():
            continue
        try:
            out, stripped = convert(line, tz)
        except MemoryFormatError as exc:
            plan.report.unreadable.append((lineno, str(exc)))
            plan.unreadable_lines.append(line)
            plan.changed = True
            continue
        plan.report.migrated += 1
        if stripped:
            plan.report.trace_stripped += 1
        plan.changed = plan.changed or out != line
        plan.out_lines.append(out)
    return plan


def _plan_reflect_state(path: Path, tz: ZoneInfo) -> _Plan:
    plan = _Plan(FileReport(path=path, kind=REFLECT_STATE))
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        plan.report.unreadable.append((1, f"invalid JSON: {exc}"))
        return plan
    if not isinstance(state, dict):
        plan.report.unreadable.append((1, "reflect state must be a JSON object"))
        return plan
    out: dict[str, Any] = {}
    for n, (persona, row) in enumerate(state.items(), start=1):
        try:
            if not isinstance(row, dict):
                raise _unreadable(f"{persona}: state must be an object")
            last_ts = row.get("last_ts")
            if last_ts is not None:
                try:
                    new_ts = _legacy_timestamp(last_ts, tz)
                except MemoryFormatError as exc:
                    raise _unreadable(f"{persona}: {exc}") from None
                row = {**row, "last_ts": new_ts}
        except MemoryFormatError as exc:
            plan.report.unreadable.append((n, str(exc)))
            plan.unreadable_lines.append(json.dumps({persona: state[persona]}, ensure_ascii=False))
            continue
        out[persona] = row
        plan.report.migrated += 1
    text = json.dumps(out, ensure_ascii=False, indent=2)
    plan.changed = out != state
    plan.out_lines = [text]
    return plan


def _classify(chat_dir: Path) -> tuple[list[tuple[Path, str]], list[Path]]:
    targets: list[tuple[Path, str]] = []
    ignored: list[Path] = []
    for path in sorted(p for p in chat_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(chat_dir).parts
        name = path.name
        kind: str | None = None
        if name == _REFLECT_STATE_NAME and len(rel) <= 2:
            kind = REFLECT_STATE
        elif name.endswith(_UNREADABLE_SUFFIX):
            kind = None
        elif len(rel) == 1 and name.endswith(".jsonl") or len(rel) == 2 and name == "episodes.jsonl":
            kind = EPISODES
        elif len(rel) == 2 and name == "semantic.jsonl":
            kind = SEMANTIC
        elif len(rel) == 3 and rel[1] == "episodes" and _MONTH_FILE_RE.match(name):
            kind = EPISODES
        if kind is None:
            ignored.append(path)
        else:
            targets.append((path, kind))
    return targets, ignored


def _replace_text(path: Path, text: str) -> None:
    atomic_write_text(path, text, encoding="utf-8")


def _write_plan(plan: _Plan) -> None:
    path = plan.report.path
    if plan.unreadable_lines:
        aside = path.with_name(path.name + _UNREADABLE_SUFFIX)
        with aside.open("a", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in plan.unreadable_lines))
    if plan.report.kind == REFLECT_STATE:
        _replace_text(path, plan.out_lines[0])
    else:
        _replace_text(path, "".join(line + "\n" for line in plan.out_lines))


def _backup(chat_dir: Path, tz: ZoneInfo) -> Path:
    stamp = datetime.now(tz).strftime("%Y%m%d%H%M%S")
    backup = chat_dir.with_name(f"{chat_dir.name}.bak-v1-{stamp}")
    shutil.copytree(chat_dir, backup)
    return backup


def _clean_current(
    chat_dir: Path, tz: ZoneInfo, report: MigrateReport, *, skip_unreadable: bool
) -> MigrateReport:
    targets, report.ignored = _classify(chat_dir)
    plans = [
        _plan_jsonl(path, kind, tz, current=True) for path, kind in targets if kind == EPISODES
    ]
    if not sum(p.report.trace_stripped for p in plans):
        report.already_current = True
        report.ignored = []
        return report
    report.cleanup_only = True
    report.files = [p.report for p in plans]
    if report.unreadable_count and not skip_unreadable:
        report.stopped = True
        return report
    if report.dry_run:
        return report
    report.backup_dir = _backup(chat_dir, tz)
    for plan in plans:
        if plan.changed:
            _write_plan(plan)
    return report


def migrate_store(
    chat_dir: Path,
    tz: ZoneInfo,
    *,
    dry_run: bool,
    skip_unreadable: bool,
) -> MigrateReport:
    """Migrate the memory store ``chat_dir`` to format version 2.

    - a version 2 store: only episode files are read; semantic memory and
      reflection state are left alone. When no record has legacy tool-trace
      paragraphs, nothing is done (``already_current``). Otherwise
      ``cleanup_only`` is set, unreadable lines without ``skip_unreadable``
      stop the run, ``dry_run`` writes nothing, and a real run backs up the
      store, rewrites the changed episode files and keeps the version marker
    - any unreadable line without ``skip_unreadable``: nothing is written (``stopped``)
    - ``dry_run``: nothing is written; the report has the per-file counts
    - a version 1 store also loses the tool-trace paragraphs of episodes
    - otherwise the store is copied to ``<chat_dir>.bak-v1-<YYYYmmddHHMMSS>``,
      every file is replaced through a tmp file, unreadable lines (only with
      ``skip_unreadable``) go to ``<file>.unreadable.jsonl``, and the version
      marker is written last
    """
    chat_dir = Path(chat_dir)
    if not chat_dir.is_dir():
        raise FileNotFoundError(f"memory store not found: {chat_dir}")
    report = MigrateReport(chat_dir=chat_dir, dry_run=dry_run)
    if read_store_version(chat_dir) == STORE_VERSION:
        return _clean_current(chat_dir, tz, report, skip_unreadable=skip_unreadable)
    targets, report.ignored = _classify(chat_dir)
    plans = [
        _plan_reflect_state(path, tz) if kind == REFLECT_STATE else _plan_jsonl(path, kind, tz)
        for path, kind in targets
    ]
    report.files = [p.report for p in plans]
    if report.unreadable_count and not skip_unreadable:
        report.stopped = True
        return report
    if dry_run:
        return report
    report.backup_dir = _backup(chat_dir, tz)
    for plan in plans:
        if plan.changed:
            _write_plan(plan)
    write_store_marker(chat_dir)
    return report

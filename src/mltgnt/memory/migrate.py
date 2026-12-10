"""mltgnt.memory.migrate — upgrade episodic stores to format version 2."""
from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from mltgnt.memory._format import (
    MEMORY_FORMAT_MARKER,
    STORE_VERSION,
    MemoryRef,
    entry_to_json,
    format_timestamp,
    store_has_memory_files,
    write_store_version_marker,
)

__all__ = ["MigrateReport", "migrate_store"]

_LEGACY_SOURCE_IN_BRACKETS = re.compile(r"^\[([a-z0-9-]+)\]$")
_LEGACY_MINUTE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")


@dataclass
class UnreadableLine:
    line_no: int
    reason: str


@dataclass
class FileMigrateReport:
    path: str
    migrated_lines: int = 0
    unreadable: list[UnreadableLine] = field(default_factory=list)
    skipped: bool = False
    note: str | None = None


@dataclass
class MigrateReport:
    files: list[FileMigrateReport] = field(default_factory=list)
    backup_path: str | None = None

    @property
    def has_unreadable(self) -> bool:
        return any(f.unreadable for f in self.files)


def _parse_legacy_timestamp(raw: str, tz: ZoneInfo) -> datetime | None:
    text = raw.strip()
    if not text:
        return None
    if _LEGACY_MINUTE.match(text):
        try:
            naive = datetime.strptime(text, "%Y-%m-%d %H:%M")
        except ValueError:
            return None
        return naive.replace(tzinfo=tz)
    normalized = text.replace("Z", "+00:00") if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=tz)
    return parsed


def _normalize_source(raw: str) -> str | None:
    if _LEGACY_SOURCE_IN_BRACKETS.match(raw):
        return _LEGACY_SOURCE_IN_BRACKETS.match(raw).group(1)  # type: ignore[union-attr]
    if re.match(r"^[a-z0-9-]+$", raw):
        return raw
    return None


def _legacy_ref_from_key(key: str | None) -> MemoryRef | None:
    if not key or not key.startswith("slack-direct:"):
        return None
    rest = key[len("slack-direct:") :]
    parts = rest.split(":")
    if len(parts) != 4:
        return None
    return MemoryRef(space=parts[0], thread=parts[1], message=parts[2])


def _migrate_episode_line(line: str, line_no: int, tz: ZoneInfo) -> tuple[str | None, str | None]:
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return None, "invalid JSON"
    if not isinstance(data, dict):
        return None, "line must be a JSON object"
    if "ts" in data and "source" in data:
        return line.strip(), None
    raw_ts = data.get("timestamp") or data.get("ts")
    if not isinstance(raw_ts, str):
        return None, "missing timestamp"
    parsed_ts = _parse_legacy_timestamp(raw_ts, tz)
    if parsed_ts is None:
        return None, "unparseable timestamp"
    parsed_ts = parsed_ts.astimezone(tz)
    raw_source = data.get("source_tag") or data.get("source")
    if not isinstance(raw_source, str):
        return None, "missing source_tag"
    source = _normalize_source(raw_source)
    if source is None:
        return None, f"invalid source_tag {raw_source!r}"
    role = data.get("role")
    content = data.get("content")
    if not isinstance(role, str) or not isinstance(content, str):
        return None, "missing role or content"
    key = data.get("dedupe_key") or data.get("key")
    if key is not None and not isinstance(key, str):
        return None, "invalid dedupe_key"
    ref = _legacy_ref_from_key(key)
    from mltgnt.memory._format import MemoryEntry

    entry = MemoryEntry(
        ts=parsed_ts,
        role=role,
        content=content,
        source=source,
        key=key,
        ref=ref,
        peer=data.get("peer") if isinstance(data.get("peer"), str) else None,
        tool_trace=data.get("tool_trace") if isinstance(data.get("tool_trace"), str) else None,
    )
    return entry_to_json(entry), None


def _migrate_semantic_line(line: str, line_no: int, tz: ZoneInfo) -> tuple[str | None, str | None]:
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return None, "invalid JSON"
    if not isinstance(data, dict):
        return None, "line must be a JSON object"
    raw_ts = data.get("ts")
    if not isinstance(raw_ts, str):
        return None, "missing ts"
    if _LEGACY_MINUTE.match(raw_ts.strip()) or (
        "T" in raw_ts and raw_ts.endswith(("+00:00", "Z")) is False and "+" not in raw_ts and "Z" not in raw_ts
    ):
        parsed = _parse_legacy_timestamp(raw_ts, tz)
        if parsed is None:
            return None, "unparseable semantic ts"
        data = dict(data)
        data["ts"] = format_timestamp(parsed)
    elif _V2_OK(raw_ts):
        pass
    else:
        parsed = _parse_legacy_timestamp(raw_ts, tz)
        if parsed is None:
            return None, "unparseable semantic ts"
        data = dict(data)
        data["ts"] = format_timestamp(parsed)
    return json.dumps(data, ensure_ascii=False), None


def _V2_OK(ts: str) -> bool:
    try:
        from mltgnt.memory._format import parse_timestamp

        parse_timestamp(ts)
        return True
    except Exception:
        return False


def _migrate_reflect_state(path: Path, tz: ZoneInfo) -> tuple[str | None, list[UnreadableLine]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, [UnreadableLine(0, "unreadable reflect state file")]
    if not isinstance(data, dict):
        return None, [UnreadableLine(0, "reflect state must be object")]
    changed = False
    for persona_state in data.values():
        if not isinstance(persona_state, dict):
            continue
        last_ts = persona_state.get("last_ts")
        if not isinstance(last_ts, str) or not last_ts:
            continue
        parsed = _parse_legacy_timestamp(last_ts, tz)
        if parsed is None:
            continue
        new_ts = format_timestamp(parsed)
        if new_ts != last_ts:
            persona_state["last_ts"] = new_ts
            changed = True
    if not changed:
        return path.read_text(encoding="utf-8"), []
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n", []


def _is_episode_file(path: Path, chat_dir: Path) -> bool:
    rel = path.relative_to(chat_dir)
    parts = rel.parts
    if len(parts) == 1 and parts[0].endswith(".jsonl"):
        return True
    if len(parts) == 2 and parts[1] == "episodes.jsonl":
        return True
    return len(parts) == 3 and parts[1] == "episodes" and parts[2].endswith(".jsonl")


def _is_semantic_file(path: Path, chat_dir: Path) -> bool:
    try:
        rel = path.relative_to(chat_dir)
    except ValueError:
        return False
    return len(rel.parts) == 2 and rel.parts[1] == "semantic.jsonl"


def _is_reflect_state(path: Path, chat_dir: Path) -> bool:
    try:
        rel = path.relative_to(chat_dir)
    except ValueError:
        return False
    return len(rel.parts) == 2 and rel.parts[1] == ".reflect-state.json"


def _collect_targets(chat_dir: Path) -> list[Path]:
    targets: list[Path] = []
    if not chat_dir.is_dir():
        return targets
    for path in sorted(chat_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name == MEMORY_FORMAT_MARKER:
            continue
        if _is_episode_file(path, chat_dir) or _is_semantic_file(path, chat_dir) or _is_reflect_state(
            path, chat_dir
        ):
            targets.append(path)
    return targets


def _already_v2(chat_dir: Path) -> bool:
    marker = chat_dir / MEMORY_FORMAT_MARKER
    if not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and data.get("version") == STORE_VERSION


def migrate_store(
    chat_dir: Path,
    tz: ZoneInfo,
    *,
    dry_run: bool = False,
    skip_unreadable: bool = False,
) -> MigrateReport:
    chat_dir = Path(chat_dir)
    report = MigrateReport()
    if _already_v2(chat_dir) and not store_has_memory_files(chat_dir):
        write_store_version_marker(chat_dir)
        return report
    if _already_v2(chat_dir):
        for path in _collect_targets(chat_dir):
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            if text and _is_episode_file(path, chat_dir):
                for idx, line in enumerate(text.splitlines(), start=1):
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        report.files.append(
                            FileMigrateReport(
                                path=str(path.relative_to(chat_dir)),
                                unreadable=[UnreadableLine(idx, "invalid JSON")],
                            )
                        )
                        return report
                    if not isinstance(data, dict) or "ts" not in data:
                        report.files.append(
                            FileMigrateReport(
                                path=str(path.relative_to(chat_dir)),
                                unreadable=[UnreadableLine(idx, "not version 2")],
                            )
                        )
                        return report
        report.files.append(FileMigrateReport(path=".", note="already version 2"))
        return report

    targets = _collect_targets(chat_dir)
    for path in targets:
        rel = str(path.relative_to(chat_dir))
        if _is_episode_file(path, chat_dir):
            file_report = FileMigrateReport(path=rel)
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                file_report.unreadable.append(UnreadableLine(0, "cannot read file"))
                report.files.append(file_report)
                continue
            out_lines: list[str] = []
            for idx, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                migrated, reason = _migrate_episode_line(line, idx, tz)
                if reason:
                    file_report.unreadable.append(UnreadableLine(idx, reason))
                    if not skip_unreadable:
                        report.files.append(file_report)
                        return report
                    unreadable_path = path.with_suffix(path.suffix + ".unreadable.jsonl")
                    if not dry_run:
                        with unreadable_path.open("a", encoding="utf-8") as f:
                            f.write(line.strip() + "\n")
                    continue
                assert migrated is not None
                out_lines.append(migrated)
            file_report.migrated_lines = len(out_lines)
            report.files.append(file_report)
        elif _is_semantic_file(path, chat_dir):
            file_report = FileMigrateReport(path=rel)
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                file_report.unreadable.append(UnreadableLine(0, "cannot read file"))
                report.files.append(file_report)
                continue
            out_lines = []
            for idx, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                migrated, reason = _migrate_semantic_line(line, idx, tz)
                if reason:
                    file_report.unreadable.append(UnreadableLine(idx, reason))
                    if not skip_unreadable:
                        report.files.append(file_report)
                        return report
                    unreadable_path = path.with_suffix(path.suffix + ".unreadable.jsonl")
                    if not dry_run:
                        with unreadable_path.open("a", encoding="utf-8") as f:
                            f.write(line.strip() + "\n")
                    continue
                assert migrated is not None
                out_lines.append(migrated)
            file_report.migrated_lines = len(out_lines)
            report.files.append(file_report)
        elif _is_reflect_state(path, chat_dir):
            file_report = FileMigrateReport(path=rel)
            new_text, bad = _migrate_reflect_state(path, tz)
            if bad:
                file_report.unreadable.extend(bad)
                report.files.append(file_report)
                if not skip_unreadable:
                    return report
            elif new_text is not None:
                file_report.migrated_lines = 1
            report.files.append(file_report)
        else:
            report.files.append(FileMigrateReport(path=rel, skipped=True, note="out of scope"))

    if report.has_unreadable and not skip_unreadable:
        return report

    if dry_run:
        return report

    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    backup = chat_dir.with_name(f"{chat_dir.name}.bak-v1-{stamp}")
    shutil.copytree(chat_dir, backup)
    report.backup_path = str(backup)

    for path in targets:
        if not _is_episode_file(path, chat_dir) and not _is_semantic_file(path, chat_dir):
            if _is_reflect_state(path, chat_dir):
                new_text, _ = _migrate_reflect_state(path, tz)
                if new_text is not None:
                    tmp = path.with_suffix(path.suffix + ".tmp")
                    tmp.write_text(new_text, encoding="utf-8")
                    os.replace(tmp, path)
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        write_lines: list[str] = []
        for idx, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            if _is_episode_file(path, chat_dir):
                migrated, reason = _migrate_episode_line(line, idx, tz)
            else:
                migrated, reason = _migrate_semantic_line(line, idx, tz)
            if reason and skip_unreadable:
                continue
            if migrated is not None:
                write_lines.append(migrated)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text("".join(line + "\n" for line in write_lines), encoding="utf-8")
        os.replace(tmp, path)

    write_store_version_marker(chat_dir)
    return report

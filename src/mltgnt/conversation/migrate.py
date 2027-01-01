"""Conversation store format version and migration (Issue #9898)."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from mltgnt._atomic_write import atomic_write_text
from mltgnt.exceptions import ConfigError
from mltgnt.interfaces.id_map import (
    conversation_id_from_storage_key,
    storage_key,
    to_conversation_id,
)

__all__ = [
    "CODE_KEY_COLLISION",
    "CODE_KEY_UNREADABLE",
    "MigrateReport",
    "migrate_stores",
    "require_conversation_stores",
]

STORE_VERSION = 2
STORE_MARKER_NAME = ".conversation-format.json"
CODE_OUTDATED = "CONVERSATION_FORMAT_OUTDATED"
CODE_WRITE_FAILED = "CONVERSATION_STORE_WRITE_FAILED"
CODE_READ_FAILED = "CONVERSATION_STORE_READ_FAILED"
CODE_KEY_UNREADABLE = "CONVERSATION_KEY_UNREADABLE"
CODE_KEY_COLLISION = "CONVERSATION_KEY_COLLISION"


@dataclass
class MigrateReport:
    unchanged: int = 0
    renames: list[tuple[str, str, str]] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    collisions: list[tuple[str, str]] = field(default_factory=list)
    backups: list[Path] = field(default_factory=list)


def migrate_hint(
    queue_dir: Path,
    sessions_dir: Path,
    thread_index_dir: Path,
) -> str:
    return (
        "mltgnt conversation migrate "
        f"--queue-dir {queue_dir} --sessions-dir {sessions_dir} "
        f"--thread-index-dir {thread_index_dir}"
    )


def write_store_marker(directory: Path) -> None:
    """Write ``.conversation-format.json`` with the current version."""
    marker = directory / STORE_MARKER_NAME
    try:
        directory.mkdir(parents=True, exist_ok=True)
        atomic_write_text(marker, json.dumps({"version": STORE_VERSION}) + "\n", encoding="utf-8")
    except OSError as exc:
        raise _write_failed(directory, exc) from exc


def read_store_version(directory: Path) -> int | None:
    marker = directory / STORE_MARKER_NAME
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _read_failed(directory, exc) from exc
    except json.JSONDecodeError:
        return -1
    version = data.get("version") if isinstance(data, dict) else None
    return version if isinstance(version, int) else -1


def _queue_has_content(queue_dir: Path) -> bool:
    if not queue_dir.is_dir():
        return False
    for child in queue_dir.iterdir():
        if child.name.startswith("."):
            continue
        if child.is_dir():
            return True
    return False


def _jsonl_has_content(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    for child in directory.iterdir():
        if child.name.startswith("."):
            continue
        if child.is_file() and child.suffix == ".jsonl":
            return True
    return False


def _legacy_key_to_conversation_id(key: str) -> str | None:
    """Read a v1 storage key (first ``-`` splits space and thread)."""
    separator = key.find("-")
    if separator <= 0 or separator >= len(key) - 1:
        return None
    space = key[:separator]
    thread = key[separator + 1 :]
    try:
        return to_conversation_id(space, thread)
    except ValueError:
        return None


def _target_key_for_name(name: str) -> tuple[str | None, str | None, str | None]:
    """Return (unchanged, new_key, conversation_id) or unreadable (None, None, None)."""
    stem = name[:-6] if name.endswith(".jsonl") else name
    try:
        conversation_id_from_storage_key(stem)
    except ValueError:
        pass
    else:
        return stem, None, None
    conversation_id = _legacy_key_to_conversation_id(stem)
    if conversation_id is None:
        return None, None, None
    new_key = storage_key(conversation_id)
    if new_key == stem:
        return stem, None, conversation_id
    return None, new_key, conversation_id


def _plan_queue_dir(queue_dir: Path) -> MigrateReport:
    report = MigrateReport()
    if not queue_dir.is_dir():
        return report
    for child in sorted(queue_dir.iterdir(), key=lambda p: p.name):
        if child.name.startswith(".") or not child.is_dir():
            continue
        unchanged, new_key, conversation_id = _target_key_for_name(child.name)
        if unchanged is not None and new_key is None:
            report.unchanged += 1
            continue
        if new_key is None:
            report.unreadable.append(child.name)
            continue
        dest = queue_dir / new_key
        if dest.exists():
            report.collisions.append((child.name, new_key))
        else:
            report.renames.append((child.name, new_key, conversation_id or ""))
    return report


def _plan_jsonl_dir(directory: Path) -> MigrateReport:
    report = MigrateReport()
    if not directory.is_dir():
        return report
    for child in sorted(directory.iterdir(), key=lambda p: p.name):
        if child.name.startswith(".") or not (child.is_file() and child.suffix == ".jsonl"):
            continue
        unchanged, new_key, conversation_id = _target_key_for_name(child.name)
        if unchanged is not None and new_key is None:
            report.unchanged += 1
            continue
        if new_key is None:
            report.unreadable.append(child.name)
            continue
        dest_name = f"{new_key}.jsonl"
        if (directory / dest_name).exists():
            report.collisions.append((child.name, dest_name))
        else:
            report.renames.append((child.name, dest_name, conversation_id or ""))
    return report


def _merge_reports(*reports: MigrateReport) -> MigrateReport:
    merged = MigrateReport()
    for rep in reports:
        merged.unchanged += rep.unchanged
        merged.renames.extend(rep.renames)
        merged.unreadable.extend(rep.unreadable)
        merged.collisions.extend(rep.collisions)
    return merged


def _store_already_v2(queue_dir: Path, sessions_dir: Path, thread_index_dir: Path) -> bool:
    for directory in (queue_dir, sessions_dir, thread_index_dir):
        if read_store_version(directory) != STORE_VERSION:
            return False
    return True


def _apply_renames(
    directory: Path,
    renames: list[tuple[str, str, str]],
    plan: MigrateReport,
    stamp: str,
) -> None:
    if not renames:
        return
    if directory.is_dir():
        backup = directory.with_name(f"{directory.name}.bak-v1-{stamp}")
        shutil.copytree(directory, backup)
        plan.backups.append(backup)
    directory.mkdir(parents=True, exist_ok=True)
    for old, new_name, _cid in renames:
        src = directory / old
        if src.exists():
            src.rename(directory / new_name)


def migrate_stores(
    queue_dir: Path,
    sessions_dir: Path,
    thread_index_dir: Path,
    *,
    dry_run: bool = False,
) -> MigrateReport:
    queue_dir = Path(queue_dir)
    sessions_dir = Path(sessions_dir)
    thread_index_dir = Path(thread_index_dir)

    if _store_already_v2(queue_dir, sessions_dir, thread_index_dir):
        return MigrateReport()

    def _pending(directory: Path) -> bool:
        return read_store_version(directory) != STORE_VERSION

    def _plan(directory: Path, planner) -> MigrateReport:
        try:
            return planner(directory) if _pending(directory) else MigrateReport()
        except OSError as exc:
            raise _read_failed(directory, exc) from exc

    queue_plan = _plan(queue_dir, _plan_queue_dir)
    sessions_plan = _plan(sessions_dir, _plan_jsonl_dir)
    index_plan = _plan(thread_index_dir, _plan_jsonl_dir)
    plan = _merge_reports(queue_plan, sessions_plan, index_plan)
    if plan.unreadable or plan.collisions:
        return plan

    if dry_run:
        return plan

    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    for directory, renames in (
        (queue_dir, queue_plan.renames),
        (sessions_dir, sessions_plan.renames),
        (thread_index_dir, index_plan.renames),
    ):
        try:
            _apply_renames(directory, renames, plan, stamp)
        except OSError as exc:
            raise _write_failed(directory, exc) from exc

    for directory in (queue_dir, sessions_dir, thread_index_dir):
        if read_store_version(directory) != STORE_VERSION:
            write_store_marker(directory)

    return plan


def _read_failed(directory: Path, exc: OSError) -> ConfigError:
    return ConfigError(
        f"cannot read conversation store {directory}: {exc}",
        code=CODE_READ_FAILED,
        hint=(
            f"pass a readable and writable directory path for {directory} "
            "(not a path under a regular file), then rerun the command"
        ),
    )


def _write_failed(directory: Path, exc: OSError) -> ConfigError:
    return ConfigError(
        f"cannot write conversation store {directory}: {exc}",
        code=CODE_WRITE_FAILED,
        hint=(
            f"pass a writable directory path for {directory}; check that it and its "
            "parent directory exist and are writable, then rerun the command"
        ),
    )


def require_conversation_stores(
    queue_dir: Path,
    sessions_dir: Path,
    thread_index_dir: Path,
) -> None:
    """Ensure conversation stores are format version 2 before use."""
    directories = (
        ("queue_dir", Path(queue_dir)),
        ("sessions_dir", Path(sessions_dir)),
        ("thread_index_dir", Path(thread_index_dir)),
    )
    problems: list[str] = []
    to_seed: list[Path] = []
    for label, directory in directories:
        version = read_store_version(directory)
        if version == STORE_VERSION:
            continue
        has_content = (
            _queue_has_content(directory)
            if label == "queue_dir"
            else _jsonl_has_content(directory)
        )
        if version is None and not has_content:
            to_seed.append(directory)
            continue
        if version is None:
            found = "no format marker"
        else:
            found = f"format version {version}"
        problems.append(f"{label} {directory} has {found}")

    if not problems:
        for directory in to_seed:
            write_store_marker(directory)
        return

    paths = (Path(queue_dir), Path(sessions_dir), Path(thread_index_dir))
    hint = migrate_hint(*paths)
    raise ConfigError(
        f"conversation stores are not format version {STORE_VERSION}: "
        + "; ".join(problems)
        + f"; migrate with: {hint}",
        code=CODE_OUTDATED,
        hint=hint,
    )

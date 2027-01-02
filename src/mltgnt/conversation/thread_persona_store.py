"""JSONL persistence for conversation-bound personas (#3317).

Keyed by conversation ID. In-memory map updates are injected via callback.
Storage and TTL are injected via ConversationConfig.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from ghdag.io import atomic_write_text

from mltgnt._jsonl_lines import numbered_jsonl_lines
from mltgnt.env import env_is_set
from mltgnt.exceptions import ConfigError, NotConfiguredError

if TYPE_CHECKING:
    from mltgnt.config import ConversationConfig

_log = logging.getLogger(__name__)

__all__ = [
    "configure_on_set",
    "load",
    "set_persona",
]

LOCK = threading.Lock()
_active_config: ConversationConfig | None = None
_store_path_override: Path | None = None

_OnSet = Callable[[str, str], None]
_on_set: _OnSet | None = None


def configure(config: ConversationConfig) -> None:
    global _active_config, _store_path_override
    _active_config = config
    _store_path_override = config.thread_persona_path


def configure_on_set(callback: _OnSet | None) -> None:
    """Inject a callback for in-memory map updates."""
    global _on_set
    _on_set = callback


def _not_configured() -> NotConfiguredError:
    return NotConfiguredError(
        "thread_persona_store is not configured; call mltgnt.conversation.configure() first",
        hint="call mltgnt.conversation.configure(ConversationConfig(...)) before using thread_persona_store",
    )


def _store_path() -> Path:
    if _store_path_override is not None:
        return _store_path_override
    if _active_config is not None:
        return _active_config.thread_persona_path
    raise _not_configured()


def ttl_days() -> int:
    if env_is_set("THREAD_PERSONA_TTL_DAYS"):
        raise ConfigError(
            "THREAD_PERSONA_TTL_DAYS is no longer read",
            code="ENV_REMOVED",
            hint=(
                "unset THREAD_PERSONA_TTL_DAYS and set "
                "ConversationConfig.thread_persona_ttl_days via mltgnt.conversation.configure()"
            ),
        )
    if _active_config is None:
        raise _not_configured()
    return int(_active_config.thread_persona_ttl_days)


def _parse_ts(ts: str) -> datetime | None:
    try:
        return datetime.fromisoformat(ts)
    except (TypeError, ValueError):
        return None


def is_expired(ts: str, *, now: datetime | None = None) -> bool:
    """True when ts is unparsable or older than ttl_days() (exactly TTL is kept)."""
    parsed = _parse_ts(ts)
    if parsed is None:
        return True
    if now is None:
        now = datetime.now(UTC)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return now - parsed > timedelta(days=ttl_days())


def compact(entries: dict[str, tuple[str, str]]) -> None:
    """Atomically rewrite the store with the given key -> (persona, ts) entries."""
    path = _store_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps({"key": key, "persona": persona, "ts": ts}, ensure_ascii=False)
            for key, (persona, ts) in entries.items()
        ]
        content = "\n".join(lines)
        if content:
            content += "\n"
        atomic_write_text(path, content)
    except OSError:
        _log.warning(
            "[thread_persona_store] compaction failed for %s; check write access and permissions",
            _store_path(),
            exc_info=True,
        )


def load() -> dict[str, str]:
    path = _store_path()
    if not path.exists():
        return {}

    result: dict[str, str] = {}
    compact_entries: dict[str, tuple[str, str]] = {}

    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        _log.warning(
            "[thread_persona_store] load failed for %s; check read access and permissions",
            _store_path(),
            exc_info=True,
        )
        return {}

    dropped: list[tuple[int, str]] = []
    for line_no, line in numbered_jsonl_lines(text):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            dropped.append((line_no, line))
            continue
        if not isinstance(entry, dict):
            dropped.append((line_no, line))
            continue
        key = entry.get("key")
        persona = entry.get("persona")
        ts = entry.get("ts")
        if not isinstance(key, str) or not isinstance(persona, str) or not isinstance(ts, str):
            dropped.append((line_no, line))
            continue
        if is_expired(ts):
            continue

        result[key] = persona
        compact_entries[key] = (persona, ts)

    if dropped:
        copy_path = path.with_name(path.name + ".unreadable.jsonl")
        try:
            with copy_path.open("a", encoding="utf-8") as f:
                for _no, line in dropped:
                    f.write(line + "\n")
        except OSError:
            _log.warning(
                "[thread_persona_store] could not copy dropped lines to %s; "
                "the store %s is left unchanged; check write access and permissions",
                copy_path,
                path,
                exc_info=True,
            )
            return result
        _log.warning(
            "[thread_persona_store] dropped unreadable line(s) %s from %s; "
            "copied them to %s; repair the lines from the copy",
            [no for no, _line in dropped],
            path,
            copy_path,
        )

    compact(compact_entries)
    return result


def set_persona(conversation_id: str, persona: str) -> None:
    """Bind a persona to a conversation ID and append to JSONL."""
    key = conversation_id
    cb = _on_set
    if cb is not None:
        try:
            cb(key, persona)
        except Exception:
            _log.warning(
                "[thread_persona_store] on_set callback failed; fix the on_set callback",
                exc_info=True,
            )

    ts = datetime.now(UTC).isoformat()
    entry = {"key": key, "persona": persona, "ts": ts}
    path = _store_path()

    with LOCK:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            _log.exception("[thread_persona_store] append failed: key=%s", key)

"""Persistent ask state (file-backed)."""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator, Literal

from ghdag.io import file_lock

from mltgnt.exceptions import MltgntError
from mltgnt.scheduler.state import atomic_write_text

AskStatus = Literal["open", "answered", "expired"]

_RETENTION_DAYS = 7

class AskStoreError(MltgntError, ValueError):
    """Invalid or corrupt ask store data."""

    code = "ASK_STORE_INVALID"


class AskInputError(MltgntError, ValueError):
    """An argument passed to the ask API is invalid."""

    code = "ASK_INPUT_INVALID"


@dataclass(frozen=True)
class AskOption:
    key: str
    label: str


@dataclass(frozen=True)
class Ask:
    message_id: str
    space: str
    thread: str | None
    text: str
    options: tuple[AskOption, ...]
    stamps: tuple[str, ...]
    audience: tuple[str, ...]
    created_at: datetime
    expires_at: datetime
    status: AskStatus = "open"
    answer_key: str | None = None
    answered_by: str | None = None
    closed_at: datetime | None = None
    payload: Any = None


def _invalid(path: Path, detail: str) -> AskStoreError:
    hint = (
        f"Fix or delete {path}; deleting it removes all pending questions."
    )
    return AskStoreError(f"{detail}: {path}", hint=hint)


def _require_aware(name: str, value: datetime) -> None:
    if value.tzinfo is None:
        raise AskInputError(
            f"{name} must be timezone-aware",
            hint=f"pass {name} as an aware datetime, for example datetime.now(timezone.utc)",
        )


def _retain_ask(ask: Ask, now: datetime) -> bool:
    if ask.status == "open":
        return True
    if ask.closed_at is None:
        return True
    cutoff = now - timedelta(days=_RETENTION_DAYS)
    return ask.closed_at >= cutoff


@contextmanager
def _exclusive_lock(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / ".asks.lock"
    with file_lock(lock_path):
        yield


def _dump_option(option: AskOption) -> dict[str, str]:
    return {"key": option.key, "label": option.label}


def _dump_ask(ask: Ask) -> dict[str, Any]:
    out: dict[str, Any] = {
        "message_id": ask.message_id,
        "space": ask.space,
        "thread": ask.thread,
        "text": ask.text,
        "options": [_dump_option(o) for o in ask.options],
        "stamps": list(ask.stamps),
        "audience": list(ask.audience),
        "created_at": ask.created_at.isoformat(),
        "expires_at": ask.expires_at.isoformat(),
        "status": ask.status,
        "answer_key": ask.answer_key,
        "answered_by": ask.answered_by,
        "closed_at": ask.closed_at.isoformat() if ask.closed_at else None,
        "payload": ask.payload,
    }
    return out


def _parse_option(raw: object, *, path: Path) -> AskOption:
    if not isinstance(raw, dict):
        raise _invalid(path, "ask option must be an object")
    key = raw.get("key")
    label = raw.get("label")
    if not isinstance(key, str) or not isinstance(label, str):
        raise _invalid(path, "ask option fields invalid")
    return AskOption(key=key, label=label)


def _parse_ask(raw: dict[str, Any], *, path: Path) -> Ask:
    try:
        created_at = datetime.fromisoformat(str(raw["created_at"]))
        expires_at = datetime.fromisoformat(str(raw["expires_at"]))
    except (KeyError, ValueError) as exc:
        raise _invalid(path, "ask entry missing valid timestamps") from exc
    if created_at.tzinfo is None or expires_at.tzinfo is None:
        raise _invalid(path, "ask timestamps must be timezone-aware")
    closed_raw = raw.get("closed_at")
    closed_at: datetime | None
    if closed_raw is None:
        closed_at = None
    else:
        try:
            closed_at = datetime.fromisoformat(str(closed_raw))
        except ValueError as exc:
            raise _invalid(path, "closed_at invalid") from exc
        if closed_at.tzinfo is None:
            raise _invalid(path, "closed_at must be timezone-aware")
    options_raw = raw.get("options")
    if not isinstance(options_raw, list):
        raise _invalid(path, "ask options must be a list")
    options = tuple(_parse_option(item, path=path) for item in options_raw)
    stamps_raw = raw.get("stamps")
    audience_raw = raw.get("audience")
    if not isinstance(stamps_raw, list) or not isinstance(audience_raw, list):
        raise _invalid(path, "ask stamps and audience must be lists")
    stamps = tuple(str(s) for s in stamps_raw)
    audience = tuple(str(a) for a in audience_raw)
    for field_name in ("message_id", "space", "text", "status"):
        if not isinstance(raw.get(field_name), str):
            raise _invalid(path, f"ask {field_name} invalid")
    thread = raw.get("thread")
    if thread is not None and not isinstance(thread, str):
        raise _invalid(path, "ask thread invalid")
    answer_key = raw.get("answer_key")
    answered_by = raw.get("answered_by")
    if answer_key is not None and not isinstance(answer_key, str):
        raise _invalid(path, "answer_key invalid")
    if answered_by is not None and not isinstance(answered_by, str):
        raise _invalid(path, "answered_by invalid")
    status = raw["status"]
    if status not in ("open", "answered", "expired"):
        raise _invalid(path, "ask status invalid")
    return Ask(
        message_id=raw["message_id"],
        space=raw["space"],
        thread=thread,
        text=raw["text"],
        options=options,
        stamps=stamps,
        audience=audience,
        created_at=created_at,
        expires_at=expires_at,
        status=status,
        answer_key=answer_key,
        answered_by=answered_by,
        closed_at=closed_at,
        payload=raw.get("payload"),
    )


def _read_all(path: Path) -> list[Ask]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _invalid(path, f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise _invalid(path, "asks root must be an object")
    entries = data.get("asks")
    if not isinstance(entries, list):
        raise _invalid(path, "asks must be a list")
    out: list[Ask] = []
    for item in entries:
        if not isinstance(item, dict):
            raise _invalid(path, "ask entry must be an object")
        out.append(_parse_ask(item, path=path))
    return out


def _write_all(path: Path, asks: tuple[Ask, ...]) -> None:
    payload = {"asks": [_dump_ask(a) for a in asks]}
    atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )


class AskStore:
    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._path = directory / "asks.json"

    def add(self, ask: Ask) -> None:
        _require_aware("created_at", ask.created_at)
        _require_aware("expires_at", ask.expires_at)
        with _exclusive_lock(self._directory):
            current = _read_all(self._path)
            if any(a.message_id == ask.message_id for a in current):
                raise AskInputError(
                    f"ask already exists: {ask.message_id}",
                    hint="use a new message_id; the existing ask is returned by AskStore.load()",
                )
            updated = tuple(current) + (ask,)
            _write_all(self._path, updated)

    def load(self, now: datetime) -> tuple[Ask, ...]:
        _require_aware("now", now)
        with _exclusive_lock(self._directory):
            current = _read_all(self._path)
            kept = [a for a in current if _retain_ask(a, now)]
            if len(kept) != len(current):
                _write_all(self._path, tuple(kept))
            return tuple(kept)

    def answer(
        self, message_id: str, stamp: str, author: str, now: datetime
    ) -> Ask | None:
        _require_aware("now", now)
        with _exclusive_lock(self._directory):
            current = _read_all(self._path)
            kept = [a for a in current if _retain_ask(a, now)]
            target: Ask | None = None
            for ask in kept:
                if ask.message_id == message_id:
                    target = ask
                    break
            if target is None:
                _write_all(self._path, tuple(kept))
                return None
            if target.status != "open":
                _write_all(self._path, tuple(kept))
                return None
            if now >= target.expires_at:
                _write_all(self._path, tuple(kept))
                return None
            if stamp not in target.stamps:
                _write_all(self._path, tuple(kept))
                return None
            if target.audience and author not in target.audience:
                _write_all(self._path, tuple(kept))
                return None
            stamp_index = target.stamps.index(stamp)
            answer_key = target.options[stamp_index].key
            answered = replace(
                target,
                status="answered",
                answer_key=answer_key,
                answered_by=author,
                closed_at=now,
            )
            updated = tuple(
                answered if a.message_id == message_id else a for a in kept
            )
            _write_all(self._path, updated)
            return answered

    def expire(self, now: datetime) -> tuple[Ask, ...]:
        _require_aware("now", now)
        with _exclusive_lock(self._directory):
            current = _read_all(self._path)
            kept = [a for a in current if _retain_ask(a, now)]
            expired: list[Ask] = []
            updated: list[Ask] = []
            for ask in kept:
                if ask.status == "open" and now >= ask.expires_at:
                    replaced = replace(
                        ask, status="expired", closed_at=now
                    )
                    expired.append(replaced)
                    updated.append(replaced)
                else:
                    updated.append(ask)
            if expired:
                _write_all(self._path, tuple(updated))
            return tuple(expired)

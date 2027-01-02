"""mltgnt.memory.semantic — semantic memory store (``semantic.jsonl``).

One entry per line::

    {"id": "m_2026-09-26_0042", "ts": "2026-09-26T14:05:00+09:00", "kind": "commitment",
     "content": "...", "subject": "user", "source": "slack:<ch>:<ts>",
     "status": "active", "supersedes": "m_..."}

Appends write a single line; ``supersede`` rewrites the file through a tmp file
and ``os.replace``. Both run under the persona memory lock, and the id
(``m_<date>_<n>``) is numbered from the file as read inside the lock. Nothing is
deleted physically. The store directory (``path.parent.parent``) must be memory
format version 2.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from mltgnt._atomic_write import atomic_write_text
from mltgnt._jsonl_lines import numbered_jsonl_lines
from mltgnt.config import MemoryConfig
from mltgnt.memory._commit import schedule_commit
from mltgnt.memory._format import (
    CODE_RECORD_INVALID,
    MemoryFormatError,
    format_timestamp,
    parse_timestamp,
    require_store_version,
    to_storage_datetime,
)
from mltgnt.memory.api import persona_memory_lock

__all__ = [
    "KINDS",
    "SemanticEntry",
    "SemanticStore",
    "validate_entry",
]

_log = logging.getLogger(__name__)

KINDS: tuple[str, ...] = ("fact", "preference", "commitment", "caveat", "self", "reflection")
STATUSES: tuple[str, ...] = ("active", "superseded")

_SUBJECT_RE = re.compile(r"^(?:user|self|unresolved|(?:person|project|skill):\S.*)$")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class SemanticEntry:
    id: str
    ts: datetime
    kind: str
    content: str
    subject: str
    source: str
    status: str = "active"
    supersedes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "ts": format_timestamp(self.ts),
            "kind": self.kind,
            "content": self.content,
            "subject": self.subject,
            "source": self.source,
            "status": self.status,
        }
        if self.supersedes is not None:
            d["supersedes"] = self.supersedes
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SemanticEntry":
        """Build an entry from a stored dict. Raises ``MemoryFormatError`` on a bad ``ts``."""
        return cls(
            id=str(data.get("id", "")),
            ts=parse_timestamp(data.get("ts")),  # type: ignore[arg-type]
            kind=str(data.get("kind", "")),
            content=str(data.get("content", "")),
            subject=str(data.get("subject", "")),
            source=str(data.get("source", "")),
            status=str(data.get("status", "active")),
            supersedes=data.get("supersedes"),
        )


def normalize_content(content: str) -> str:
    """Collapse whitespace runs to one space and casefold (duplicate key)."""
    return _WS_RE.sub(" ", content).strip().casefold()


def validate_entry(entry: SemanticEntry) -> list[str]:
    """Return violation codes: ``invalid_kind`` / ``invalid_subject`` / ``empty_content``."""
    errors: list[str] = []
    if entry.kind not in KINDS:
        errors.append("invalid_kind")
    if not _SUBJECT_RE.match(entry.subject):
        errors.append("invalid_subject")
    if not entry.content.strip():
        errors.append("empty_content")
    return errors


class SemanticStore:
    """Append-only JSONL store of semantic memories for one persona.

    ``commit_debounce_sec=None`` disables the debounced git commit of the file.
    """

    def __init__(
        self,
        path: Path,
        *,
        persona_stem: str,
        commit_debounce_sec: float | None = None,
    ) -> None:
        self.path = Path(path)
        self.persona_stem = persona_stem
        self.commit_debounce_sec = commit_debounce_sec

    @property
    def store_dir(self) -> Path:
        """The memory store directory holding this persona's directory."""
        return self.path.parent.parent

    def entries(self) -> list[SemanticEntry]:
        """All entries in file order. A line that cannot be read raises ``MemoryFormatError``."""
        require_store_version(self.store_dir)
        return [e for _, e in self._read_lines()]

    def active(self) -> list[SemanticEntry]:
        return [e for e in self.entries() if e.status == "active"]

    def get(self, entry_id: str) -> SemanticEntry | None:
        for entry in self.entries():
            if entry.id == entry_id:
                return entry
        return None

    def find_duplicate(self, content: str, kind: str, subject: str) -> SemanticEntry | None:
        """Active entry with the same kind, subject and normalized content."""
        key = normalize_content(content)
        for entry in self.active():
            if entry.kind == kind and entry.subject == subject and normalize_content(entry.content) == key:
                return entry
        return None

    def append(
        self,
        kind: str,
        content: str,
        subject: str,
        source: str,
        *,
        ts: datetime,
        supersedes: str | None = None,
    ) -> SemanticEntry:
        """Validate and append one active entry. Raises ``ValueError`` on violations.

        A naive ``ts`` is a time in the process timezone.
        """
        entry = SemanticEntry(
            id="",
            ts=to_storage_datetime(ts),
            kind=kind,
            content=content.strip(),
            subject=subject,
            source=source,
            supersedes=supersedes,
        )
        errors = validate_entry(entry)
        if errors:
            raise ValueError(", ".join(errors))
        date = format_timestamp(entry.ts)[:10]
        with self._locked():
            entry = replace(entry, id=self._next_id(date))
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        self._schedule_commit("remember")
        return entry

    def supersede(self, entry_id: str) -> bool:
        """Mark an active entry superseded. False when missing or not active."""
        with self._locked():
            found = False
            out: list[str] = []
            for raw, entry in self._read_lines():
                if not found and entry.id == entry_id and entry.status == "active":
                    found = True
                    raw = json.dumps(replace(entry, status="superseded").to_dict(), ensure_ascii=False)
                out.append(raw)
            if not found:
                return False
            atomic_write_text(
                self.path,
                "".join(line + "\n" for line in out),
                encoding="utf-8",
            )
        self._schedule_commit("supersede")
        return True

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold the persona memory lock of the store directory; check the format version."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        require_store_version(self.store_dir)
        lock_config = MemoryConfig(chat_dir=self.store_dir)
        with persona_memory_lock(lock_config, self.persona_stem) as ok:
            if not ok:
                raise TimeoutError(f"semantic store {self.path}: memory lock timeout")
            yield

    def _next_id(self, date: str) -> str:
        """Next id for ``date``, counted from the file (call inside the lock)."""
        prefix = f"m_{date}_"
        count = sum(1 for _, e in self._read_lines() if e.id.startswith(prefix))
        return f"{prefix}{count + 1:04d}"

    def _read_lines(self) -> list[tuple[str, SemanticEntry]]:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        result: list[tuple[str, SemanticEntry]] = []
        for lineno, line in numbered_jsonl_lines(text):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise MemoryFormatError("record must be a JSON object")
                entry = SemanticEntry.from_dict(data)
            except (json.JSONDecodeError, MemoryFormatError) as exc:
                raise MemoryFormatError(
                    f"{self.path}:{lineno}: {exc}", code=CODE_RECORD_INVALID
                ) from exc
            result.append((line, entry))
        return result

    def _schedule_commit(self, kind: str) -> None:
        schedule_commit(self.path, self.persona_stem, kind, debounce_sec=self.commit_debounce_sec)

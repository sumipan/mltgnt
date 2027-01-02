"""Pending-request metadata store (one JSON file per request id)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ghdag.io import atomic_write_text
from mltgnt.media._core.config import MediaConfig

__all__: list[str] = ["PendingStore"]

_log = logging.getLogger(__name__)


def _read_record(
    path: Path, *, shown: Path | None = None, removed: bool = False
) -> dict[str, Any] | None:
    """Read one record; warn (naming the file) when it exists but is unreadable.

    ``shown`` is the path to name in the warning; ``removed`` says the record is
    being deleted, so the warning reports that instead of asking for a repair.
    """
    tail = "record was removed" if removed else "repair or remove the file"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        _log.warning(
            "pending record unreadable, skipped: %s (%s: %s); %s",
            shown or path,
            type(exc).__name__,
            exc,
            tail,
        )
        return None
    if not isinstance(data, dict):
        _log.warning(
            "pending record is not a JSON object, skipped: %s (got %s); %s",
            shown or path,
            type(data).__name__,
            tail,
        )
        return None
    return data


class PendingStore:
    """Save / load pending metadata as ``<store_dir>/<prefix><uid>.json``."""

    def __init__(self, store_dir: Path, *, prefix: str = "pending-") -> None:
        self._store_dir = store_dir
        self._prefix = prefix

    @classmethod
    def from_config(cls, config: MediaConfig, *, prefix: str = "pending-") -> PendingStore:
        """Store under ``config.pending_dir``."""
        return cls(config.pending_dir, prefix=prefix)

    def _path(self, uid: str) -> Path:
        return self._store_dir / f"{self._prefix}{uid}.json"

    def save(self, uid: str, metadata: dict[str, Any]) -> None:
        """Write atomically (temp file + rename)."""
        self._store_dir.mkdir(parents=True, exist_ok=True)
        target = self._path(uid)
        atomic_write_text(target, json.dumps(metadata, ensure_ascii=False))

    def load(self, uid: str) -> dict[str, Any] | None:
        """Return the saved metadata, or None when missing or unreadable."""
        return _read_record(self._path(uid))

    def delete(self, uid: str) -> bool:
        try:
            self._path(uid).unlink()
            return True
        except FileNotFoundError:
            return False

    def consume(self, uid: str) -> dict[str, Any] | None:
        """Load and delete atomically: only one concurrent caller gets the dict."""
        src = self._path(uid)
        dst = src.with_suffix(".consumed")
        try:
            src.rename(dst)
        except FileNotFoundError:
            return None
        data = _read_record(dst, shown=src, removed=True)
        try:
            dst.unlink()
        except FileNotFoundError:
            pass
        return data

    def items(self) -> list[tuple[str, dict[str, Any]]]:
        """Return ``(uid, metadata)`` for each readable ``<prefix>*.json`` record."""
        if not self._store_dir.is_dir():
            return []
        out: list[tuple[str, dict[str, Any]]] = []
        prefix_len = len(self._prefix)
        suffix = ".json"
        for path in sorted(self._store_dir.glob(f"{self._prefix}*.json")):
            name = path.name
            if not name.startswith(self._prefix) or not name.endswith(suffix):
                continue
            uid = name[prefix_len : -len(suffix)]
            data = self.load(uid)
            if data is not None:
                out.append((uid, data))
        return out

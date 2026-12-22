"""Pending-request metadata store (one JSON file per request id)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from mltgnt.media._core.config import MediaConfig

__all__: list[str] = []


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
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(self._store_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(metadata, f, ensure_ascii=False)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def load(self, uid: str) -> dict[str, Any] | None:
        """Return the saved metadata, or None when missing or unreadable."""
        try:
            data = json.loads(self._path(uid).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        return data if isinstance(data, dict) else None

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
        try:
            data = json.loads(dst.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            data = None
        try:
            dst.unlink()
        except FileNotFoundError:
            pass
        return data if isinstance(data, dict) else None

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

"""mltgnt.memory.dream.api — read/write dream.json."""

from __future__ import annotations

import json
from pathlib import Path

from mltgnt._atomic_write import atomic_write_text
from mltgnt.exceptions import MltgntError
from mltgnt.memory._commit import DEFAULT_COMMIT_DEBOUNCE_SEC, schedule_commit
from mltgnt.memory.dream._format import (
    DreamSummary,
    dream_summary_from_json,
    dream_summary_to_json,
)

__all__ = [
    "DreamInvalidError",
    "read_dream",
    "write_dream",
]


class DreamInvalidError(MltgntError, ValueError):
    """A dream.json exists but cannot be read or parsed."""

    code = "DREAM_INVALID"


def dream_json_path(persona_dir: Path, *, memory_dir_name: str = "memory") -> Path:
    return persona_dir / memory_dir_name / "dream.json"


def read_dream(
    persona_dir: Path,
    *,
    memory_dir_name: str = "memory",
) -> DreamSummary | None:
    """Return the stored summary, or ``None`` when there is no file.

    Raises:
        DreamInvalidError: the file exists but cannot be read or parsed.
    """
    path = dream_json_path(persona_dir, memory_dir_name=memory_dir_name)
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
        return dream_summary_from_json(text)
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        detail = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
        raise DreamInvalidError(
            f"dream summary cannot be read: {path}: {detail}",
            hint=f"move {path} away to start a new summary, or restore it from version control",
        ) from exc


def write_dream(
    persona_dir: Path,
    summary: DreamSummary,
    *,
    memory_dir_name: str = "memory",
    commit_debounce_sec: float | None = DEFAULT_COMMIT_DEBOUNCE_SEC,
) -> None:
    path = dream_json_path(persona_dir, memory_dir_name=memory_dir_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        dream_summary_to_json(summary),
        encoding="utf-8",
    )
    schedule_commit(path, summary.persona, "dream", debounce_sec=commit_debounce_sec)


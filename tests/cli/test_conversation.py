"""CLI: mltgnt conversation (#9898)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _run_mltgnt(*args: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "mltgnt", *args]
    return subprocess.run(
        cmd,
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
        check=False,
    )


def test_migrate_cli_aborts_on_unreadable_key(tmp_path: Path) -> None:
    """Issue #9898 AC12."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    (sessions / "nodash.jsonl").write_text("{}\n", encoding="utf-8")
    (sessions / "hub.ops-a-b.jsonl").write_text("{}\n", encoding="utf-8")
    queue = tmp_path / "queue"
    index = tmp_path / "thread-index"
    queue.mkdir()
    index.mkdir()
    proc = _run_mltgnt(
        "conversation",
        "migrate",
        "--queue-dir",
        str(queue),
        "--sessions-dir",
        str(sessions),
        "--thread-index-dir",
        str(index),
    )
    assert proc.returncode == 1
    assert "nodash.jsonl" in proc.stderr
    assert (sessions / "nodash.jsonl").is_file()
    assert (sessions / "hub.ops-a-b.jsonl").is_file()
    assert not (sessions / ".conversation-format.json").exists()

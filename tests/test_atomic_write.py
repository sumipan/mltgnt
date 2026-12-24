from __future__ import annotations

import os
import stat
import threading
from pathlib import Path

import pytest

from mltgnt._atomic_write import atomic_write_text
from mltgnt.scheduler import atomic_write_text as scheduler_atomic_write_text

_KIB = 1024
_PAYLOAD_A = "A" * (64 * _KIB)
_PAYLOAD_B = "B" * (64 * _KIB)


def test_concurrent_writes_leave_valid_content(tmp_path: Path) -> None:
    target = tmp_path / "data.txt"

    def worker(payload: str) -> None:
        for _ in range(200):
            atomic_write_text(target, payload)

    threads = [
        threading.Thread(target=worker, args=(_PAYLOAD_A,)),
        threading.Thread(target=worker, args=(_PAYLOAD_B,)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    content = target.read_text(encoding="utf-8")
    assert content in (_PAYLOAD_A, _PAYLOAD_B)


def test_encode_failure_preserves_target_and_cleans_temp(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    previous = "kept-content"
    target.write_text(previous, encoding="utf-8")

    with pytest.raises(UnicodeEncodeError):
        atomic_write_text(target, "\u2603", encoding="ascii")

    assert target.read_text(encoding="utf-8") == previous
    assert set(tmp_path.iterdir()) == {target}


def test_preserves_existing_file_mode(tmp_path: Path) -> None:
    target = tmp_path / "secret.json"
    target.write_text("{}", encoding="utf-8")
    os.chmod(target, 0o640)

    atomic_write_text(target, '{"ok": true}')

    assert oct(stat.S_IMODE(target.stat().st_mode)) == oct(0o640)


def test_scheduler_wrapper_creates_parent_and_writes(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "dir" / "state.json"
    text = '{"version": 1}'

    scheduler_atomic_write_text(path, text)

    assert path.is_file()
    assert path.read_text(encoding="utf-8") == text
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

def test_new_file_gets_umask_mode(tmp_path: Path) -> None:
    old = os.umask(0o027)
    try:
        target = tmp_path / "new.txt"
        atomic_write_text(target, "x")
    finally:
        os.umask(old)

    assert stat.S_IMODE(target.stat().st_mode) == 0o666 & ~0o027


def test_delegates_to_ghdag_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mltgnt._atomic_write as mod

    calls: list[Path] = []
    real = mod._ghdag_atomic_write_text

    def spy(path, text, encoding="utf-8"):
        calls.append(Path(path))
        real(path, text, encoding)

    monkeypatch.setattr(mod, "_ghdag_atomic_write_text", spy)
    target = tmp_path / "a.txt"
    mod.atomic_write_text(target, "hi")

    assert calls == [target]
    assert target.read_text(encoding="utf-8") == "hi"


def test_scheduler_wrapper_reaches_ghdag_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mltgnt._atomic_write as mod

    calls: list[Path] = []
    real = mod._ghdag_atomic_write_text

    def spy(path, text, encoding="utf-8"):
        calls.append(Path(path))
        real(path, text, encoding)

    monkeypatch.setattr(mod, "_ghdag_atomic_write_text", spy)
    path = tmp_path / "p" / "q.txt"
    scheduler_atomic_write_text(path, "v")

    assert calls == [path]


def test_memory_store_marker_content_and_mode(tmp_path: Path) -> None:
    import json

    from mltgnt.memory._format import STORE_MARKER_NAME, STORE_VERSION, write_store_marker

    old = os.umask(0o022)
    try:
        write_store_marker(tmp_path)
    finally:
        os.umask(old)

    marker = tmp_path / STORE_MARKER_NAME
    assert json.loads(marker.read_text(encoding="utf-8")) == {"version": STORE_VERSION}
    assert stat.S_IMODE(marker.stat().st_mode) == 0o644
    assert set(tmp_path.iterdir()) == {marker}


def test_memory_store_marker_keeps_existing_mode(tmp_path: Path) -> None:
    from mltgnt.memory._format import STORE_MARKER_NAME, write_store_marker

    marker = tmp_path / STORE_MARKER_NAME
    marker.write_text("{}", encoding="utf-8")
    os.chmod(marker, 0o640)

    write_store_marker(tmp_path)

    assert stat.S_IMODE(marker.stat().st_mode) == 0o640

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

import mltgnt
from mltgnt.daemon._pidlock import PidLock

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="requires fcntl")

_SRC_DIR = str(Path(mltgnt.__file__).resolve().parent.parent)

_HOLDER_CODE = """
import sys
from pathlib import Path
from mltgnt.daemon._pidlock import PidLock

lock = PidLock(Path(sys.argv[1]))
assert lock.acquire()
print("locked", flush=True)
sys.stdin.read()
"""


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = _SRC_DIR if not existing else _SRC_DIR + os.pathsep + existing
    return env


def _start_holder(pid_file: Path) -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLDER_CODE, str(pid_file)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=_subprocess_env(),
    )
    assert proc.stdout is not None
    line = proc.stdout.readline()
    assert line.strip() == "locked", f"holder failed to lock (exit={proc.poll()})"
    return proc


def _close_holder(proc: subprocess.Popen[str]) -> None:
    if proc.stdin is not None and not proc.stdin.closed:
        proc.stdin.close()
    proc.wait(timeout=30)
    if proc.stdout is not None:
        proc.stdout.close()


def test_unrelated_live_pid_does_not_block(tmp_path: Path) -> None:
    pid_file = tmp_path / "daemon.pid"
    pid_file.write_text(str(os.getppid()))

    lock = PidLock(pid_file)
    try:
        assert lock.acquire() is True
        assert pid_file.read_text().strip() == str(os.getpid())
    finally:
        lock.release()


def test_file_left_by_sigkilled_holder_does_not_block(tmp_path: Path) -> None:
    pid_file = tmp_path / "daemon.pid"
    proc = _start_holder(pid_file)
    try:
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=30)
    finally:
        _close_holder(proc)

    assert pid_file.exists()
    lock = PidLock(pid_file)
    try:
        assert lock.acquire() is True
    finally:
        lock.release()


def test_lock_held_by_other_process_blocks(tmp_path: Path) -> None:
    pid_file = tmp_path / "daemon.pid"
    proc = _start_holder(pid_file)
    try:
        assert PidLock(pid_file).acquire() is False

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "mltgnt",
                "run",
                "--components",
                "builtins:list",
                "--pid-file",
                str(pid_file),
            ],
            capture_output=True,
            text=True,
            env=_subprocess_env(),
            timeout=60,
        )
        assert result.returncode == 3, result.stderr
    finally:
        _close_holder(proc)


def test_release_removes_file_and_is_idempotent(tmp_path: Path) -> None:
    pid_file = tmp_path / "daemon.pid"
    lock = PidLock(pid_file)
    assert lock.acquire() is True

    lock.release()
    assert not pid_file.exists()
    lock.release()
    PidLock(tmp_path / "never.pid").release()

    again = PidLock(pid_file)
    try:
        assert again.acquire() is True
    finally:
        again.release()

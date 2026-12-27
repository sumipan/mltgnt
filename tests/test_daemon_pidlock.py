import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

import mltgnt
from mltgnt.daemon import DaemonRunner
from mltgnt.exceptions import DependencyError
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
        assert "error[DEPENDENCY_FAILED]" in result.stderr
        assert str(pid_file) in result.stderr
        assert f"pid {proc.pid}" in result.stderr
        hint_lines = [ln for ln in result.stderr.splitlines() if "hint:" in ln]
        assert any("--pid-file" in ln for ln in hint_lines), result.stderr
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


@pytest.mark.parametrize("content", ["", "not-a-pid"])
def test_held_lock_with_unusable_pid_file_reports_path_only(tmp_path: Path, content: str) -> None:
    pid_file = tmp_path / "daemon.pid"
    proc = _start_holder(pid_file)
    try:
        pid_file.write_text(content)
        with pytest.raises(DependencyError) as excinfo:
            DaemonRunner(pid_file=pid_file, components=[]).run()
        assert excinfo.value.code == "DEPENDENCY_FAILED"
        assert str(pid_file) in str(excinfo.value)
        assert "pid " not in str(excinfo.value)
    finally:
        _close_holder(proc)


def test_holder_pid_missing_file(tmp_path: Path) -> None:
    assert PidLock(tmp_path / "none.pid").holder_pid() is None


@pytest.mark.parametrize("content", [b"", b"abc", b"-1", b"0", b"\xff\xfe\x80"])
def test_holder_pid_unusable_content(tmp_path: Path, content: bytes) -> None:
    pid_file = tmp_path / "daemon.pid"
    pid_file.write_bytes(content)
    assert PidLock(pid_file).holder_pid() is None


def test_holder_pid_parses_padded_number(tmp_path: Path) -> None:
    pid_file = tmp_path / "daemon.pid"
    pid_file.write_text("  4321\n")
    lock = PidLock(pid_file)
    assert lock.holder_pid() == 4321
    assert lock.path == pid_file

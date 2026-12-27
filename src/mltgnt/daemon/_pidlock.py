import os
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - platforms without fcntl (Windows)
    fcntl = None  # type: ignore[assignment]


# Not built on ghdag.io.file_lock: that is a short blocking critical-section
# lock, whereas this must be non-blocking (refuse a second instance at once),
# stay held for the whole process lifetime, and fall back to a PID probe when
# fcntl is unavailable.
class PidLock:
    """Single-instance control via an exclusive lock on a PID file.

    With ``fcntl`` available, ownership is an ``flock`` held on the open file;
    the OS drops it when the process exits, so a leftover file never blocks a
    new start. The PID written into the file is informational only. Without
    ``fcntl``, falls back to checking whether the recorded PID is alive.
    """

    def __init__(self, pid_file: Path) -> None:
        self._pid_file = pid_file
        self._fd: int | None = None

    @property
    def path(self) -> Path:
        """The PID file path given to the constructor."""
        return self._pid_file

    def holder_pid(self) -> int | None:
        """Read the PID recorded in the PID file, or None if it cannot be read.

        Read-only: never takes or changes the lock. The file may be missing,
        empty or partial while the holder starts or releases, so any failure
        yields None.
        """
        try:
            pid = int(self._pid_file.read_text(encoding="utf-8").strip())
        except (OSError, UnicodeDecodeError, ValueError):
            return None
        return pid if pid > 0 else None

    def acquire(self) -> bool:
        """Acquire the lock. True on success; False if another process holds it."""
        if fcntl is None:
            return self._acquire_pid_probe()
        if self._fd is not None:
            return True
        while True:
            self._pid_file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self._pid_file, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                return False
            except BaseException:
                os.close(fd)
                raise
            # A holder may have unlinked the file between our open and flock.
            try:
                fd_stat = os.fstat(fd)
                path_stat = os.stat(self._pid_file)
            except FileNotFoundError:
                os.close(fd)
                continue
            if (fd_stat.st_dev, fd_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
                os.close(fd)
                continue
            try:
                os.ftruncate(fd, 0)
                os.write(fd, str(os.getpid()).encode())
            except BaseException:
                os.close(fd)
                raise
            self._fd = fd
            return True

    def release(self) -> None:
        """Remove the PID file and drop the lock. No-op if not held."""
        if fcntl is None:
            self._release_pid_probe()
            return
        fd = self._fd
        if fd is None:
            return
        # Unlink before unlocking so a waiter on the old inode retries on a fresh file.
        try:
            self._pid_file.unlink()
        except FileNotFoundError:
            pass
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
            self._fd = None

    def _acquire_pid_probe(self) -> bool:
        if self._pid_file.exists():
            try:
                pid = int(self._pid_file.read_text().strip())
                os.kill(pid, 0)
                # Process is alive
                return False
            except PermissionError:
                # Process exists but owned by another user -- treat as alive
                return False
            except (ValueError, ProcessLookupError):
                # stale PID or unreadable -- fall through to overwrite
                pass
        self._pid_file.parent.mkdir(parents=True, exist_ok=True)
        self._pid_file.write_text(str(os.getpid()))
        return True

    def _release_pid_probe(self) -> None:
        try:
            self._pid_file.unlink()
        except FileNotFoundError:
            pass

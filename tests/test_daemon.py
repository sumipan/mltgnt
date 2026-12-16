import os
import signal
import threading

import pytest

from mltgnt.daemon import DaemonComponent, DaemonRunner
from mltgnt.daemon._pidlock import PidLock


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class RecordingComponent:
    def __init__(
        self,
        name: str,
        events: list[str],
        *,
        start_side_effect=None,
        stop_side_effect=None,
    ):
        self._name = name
        self._events = events
        self._start_side_effect = start_side_effect
        self._stop_side_effect = stop_side_effect

    @property
    def name(self) -> str:
        return self._name

    def start(self) -> None:
        if self._start_side_effect is not None:
            self._start_side_effect()
        else:
            self._events.append(f"{self._name}.start")

    def stop(self) -> None:
        if self._stop_side_effect is not None:
            self._stop_side_effect()
        else:
            self._events.append(f"{self._name}.stop")


# ---------------------------------------------------------------------------
# PidLock tests
# ---------------------------------------------------------------------------

def test_pidlock_acquire_and_release(tmp_path):
    pid_file = tmp_path / "test.pid"
    lock = PidLock(pid_file)

    assert lock.acquire() is True
    assert pid_file.exists()
    assert int(pid_file.read_text()) == os.getpid()

    lock.release()
    assert not pid_file.exists()


def test_pidlock_stale_pid(tmp_path):
    pid_file = tmp_path / "test.pid"
    # Write a PID that almost certainly doesn't exist
    pid_file.write_text("99999999")

    lock = PidLock(pid_file)
    assert lock.acquire() is True
    assert int(pid_file.read_text()) == os.getpid()
    lock.release()


def test_pidlock_conflict(tmp_path):
    pid_file = tmp_path / "test.pid"
    # Write current process's PID -- it's alive
    pid_file.write_text(str(os.getpid()))

    lock = PidLock(pid_file)
    assert lock.acquire() is False


# ---------------------------------------------------------------------------
# DaemonRunner tests
# ---------------------------------------------------------------------------

def _run_and_stop(runner: DaemonRunner, started: threading.Event) -> None:
    """Run runner in a background thread and stop it after startup."""
    t = threading.Thread(target=runner.run, daemon=True)
    t.start()
    assert started.wait()
    runner.stop()
    t.join()
    assert not t.is_alive(), "runner did not stop in time"


def test_runner_start_stop_order(tmp_path):
    pid_file = tmp_path / "daemon.pid"
    call_order: list[str] = []
    comp_a = RecordingComponent("a", call_order)
    comp_b = RecordingComponent("b", call_order)

    runner = DaemonRunner(pid_file=pid_file, components=[comp_a, comp_b])
    started = threading.Event()
    comp_a._start_side_effect = lambda: call_order.append("a.start")
    comp_b._start_side_effect = lambda: (call_order.append("b.start"), started.set())
    comp_a._stop_side_effect = lambda: call_order.append("a.stop")
    comp_b._stop_side_effect = lambda: call_order.append("b.stop")

    _run_and_stop(runner, started)

    assert call_order == ["a.start", "b.start", "b.stop", "a.stop"]


def test_runner_sigterm(tmp_path):
    """SIGTERM stops each started daemon component (visible effect: stop on the component)."""
    pid_file = tmp_path / "daemon.pid"
    events: list[str] = []
    started = threading.Event()
    comp = RecordingComponent("c", events, start_side_effect=started.set)

    runner = DaemonRunner(pid_file=pid_file, components=[comp])

    def send_signal() -> None:
        assert started.wait()
        os.kill(os.getpid(), signal.SIGTERM)

    t_signal = threading.Thread(target=send_signal, daemon=True)
    t_run = threading.Thread(target=runner.run, daemon=True)
    t_signal.start()
    t_run.start()
    t_run.join()
    t_signal.join()

    assert not t_run.is_alive()
    assert events.count("c.stop") == 1
    assert not pid_file.exists()


def test_runner_component_start_failure(tmp_path):
    """After a start failure, started components are stopped (visible effect: stop on comp_a)."""
    pid_file = tmp_path / "daemon.pid"
    events: list[str] = []
    comp_a = RecordingComponent("a", events)
    def _start_boom() -> None:
        raise RuntimeError("boom")

    comp_b = RecordingComponent("b", events, start_side_effect=_start_boom)

    runner = DaemonRunner(pid_file=pid_file, components=[comp_a, comp_b])

    with pytest.raises(RuntimeError, match="boom"):
        runner.run()

    assert events.count("a.start") == 1
    assert events.count("a.stop") == 1
    assert "b.stop" not in events
    assert not pid_file.exists()


def test_runner_stop_exception_does_not_prevent_others(tmp_path):
    pid_file = tmp_path / "daemon.pid"
    events: list[str] = []
    started = threading.Event()
    def _stop_error() -> None:
        raise RuntimeError("stop error")

    comp_a = RecordingComponent("a", events, stop_side_effect=_stop_error)
    comp_b = RecordingComponent("b", events, start_side_effect=started.set)

    runner = DaemonRunner(pid_file=pid_file, components=[comp_a, comp_b])
    _run_and_stop(runner, started)

    assert events.count("b.stop") == 1
    assert not pid_file.exists()


def test_daemon_component_protocol():
    events: list[str] = []
    comp = RecordingComponent("x", events)
    assert isinstance(comp, DaemonComponent)

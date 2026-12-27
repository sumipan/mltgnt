"""DaemonRunner contract: start/stop order, rollback, stop errors, single instance."""

from __future__ import annotations

import os
import signal

import pytest

from mltgnt.daemon import DaemonRunner
from mltgnt.exceptions import DependencyError


@pytest.fixture(autouse=True)
def _restore_signals():
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


class Fake:
    def __init__(self, name, events, *, fail_start=False, fail_stop=False, on_start=None):
        self.name = name
        self._events = events
        self._fail_start = fail_start
        self._fail_stop = fail_stop
        self._on_start = on_start

    def start(self):
        if self._fail_start:
            raise RuntimeError(f"start {self.name}")
        self._events.append(("start", self.name))
        if self._on_start:
            self._on_start()

    def stop(self):
        self._events.append(("stop", self.name))
        if self._fail_stop:
            raise RuntimeError(f"stop {self.name}")


def _runner(tmp_path, components):
    return DaemonRunner(pid_file=tmp_path / "d.pid", components=components)


def _with_last_stopper(tmp_path, events, build):
    """build(events) -> components before the last; last one stops the runner."""
    holder = {}
    comps = build(events)
    comps.append(Fake("last", events, on_start=lambda: holder["r"].stop()))
    holder["r"] = _runner(tmp_path, comps)
    return holder["r"]


def test_start_in_order_stop_in_reverse_and_pid_removed(tmp_path):
    events = []
    runner = _with_last_stopper(
        tmp_path, events, lambda e: [Fake("a", e), Fake("b", e)]
    )
    runner.run()
    assert events == [
        ("start", "a"), ("start", "b"), ("start", "last"),
        ("stop", "last"), ("stop", "b"), ("stop", "a"),
    ]
    assert not (tmp_path / "d.pid").exists()


def test_start_failure_rolls_back_started_only(tmp_path):
    events = []
    comps = [
        Fake("a", events),
        Fake("b", events),
        Fake("bad", events, fail_start=True),
        Fake("never", events),
    ]
    runner = _runner(tmp_path, comps)
    with pytest.raises(RuntimeError, match="start bad"):
        runner.run()
    assert events == [
        ("start", "a"), ("start", "b"), ("stop", "b"), ("stop", "a"),
    ]
    assert not (tmp_path / "d.pid").exists()


def test_stop_error_does_not_prevent_other_stops(tmp_path):
    events = []
    runner = _with_last_stopper(
        tmp_path, events,
        lambda e: [Fake("a", e), Fake("b", e, fail_stop=True)],
    )
    runner.run()
    assert [e for e in events if e[0] == "stop"] == [
        ("stop", "last"), ("stop", "b"), ("stop", "a"),
    ]


def test_second_runner_on_same_pid_file_is_refused(tmp_path, caplog):
    events = []
    second_events = []
    caught = []
    holder = {}

    def try_second():
        second = DaemonRunner(
            pid_file=tmp_path / "d.pid", components=[Fake("x", second_events)]
        )
        try:
            second.run()
        except Exception as exc:  # noqa: BLE001
            caught.append(exc)
        holder["first"].stop()

    holder["first"] = _runner(tmp_path, [Fake("a", events, on_start=try_second)])
    with caplog.at_level("ERROR", logger="mltgnt.daemon"):
        holder["first"].run()

    assert len(caught) == 1 and isinstance(caught[0], DependencyError)
    assert second_events == []
    message = str(caught[0])
    assert str(tmp_path / "d.pid") in message
    assert f"pid {os.getpid()}" in message
    assert "--pid-file" in caught[0].hint
    assert message in [r.getMessage() for r in caplog.records]

"""MediaBridgeComponent (thread mode): exit codes, restart limits and stop."""
from __future__ import annotations

import threading

import pytest

from mltgnt.media._core.component import MediaBridgeComponent


def _exit3() -> None:
    raise SystemExit(3)


def _crash() -> None:
    raise RuntimeError("boom")


@pytest.mark.parametrize(
    ("behaviour", "code"),
    [("return", 0), ("exit", 3), ("raise", 1)],
)
def test_run_restarts_once_per_backoff_entry_and_reports_each_exit(behaviour: str, code: int) -> None:
    calls: list[int] = []
    codes: list[int] = []

    def start() -> None:
        calls.append(1)
        if behaviour == "exit":
            _exit3()
        if behaviour == "raise":
            _crash()

    MediaBridgeComponent(start, mode="thread", backoff_sec=(0, 0), on_exit=codes.append).run()
    assert len(calls) == 3
    assert codes == [code] * 3


def test_run_keeps_restarting_when_on_exit_raises() -> None:
    calls: list[int] = []

    def on_exit(code: int) -> None:
        raise RuntimeError("audit down")

    MediaBridgeComponent(lambda: calls.append(1), mode="thread", backoff_sec=(0, 0), on_exit=on_exit).run()
    assert len(calls) == 3


def test_start_is_not_run_again_after_stop() -> None:
    running = threading.Event()
    release = threading.Event()
    calls: list[int] = []
    codes: list[int] = []

    def start() -> None:
        calls.append(1)
        running.set()
        release.wait(timeout=10)

    component = MediaBridgeComponent(start, mode="thread", backoff_sec=(0, 0), on_exit=codes.append)
    component.start()
    assert running.wait(timeout=10)
    stopper = threading.Thread(target=component.stop, kwargs={"timeout": 10})
    stopper.start()
    release.set()
    stopper.join(timeout=10)
    assert calls == [1]
    assert codes == [0]


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        MediaBridgeComponent(lambda: None, mode="fiber", backoff_sec=(0,))  # type: ignore[arg-type]


def test_join_waits_for_supervision_to_give_up() -> None:
    calls: list[int] = []
    component = MediaBridgeComponent(lambda: calls.append(1), mode="thread", backoff_sec=(0,))
    component.start()
    component.join(timeout=10)
    assert calls == [1, 1]


def test_stop_during_backoff_prevents_restart() -> None:
    calls: list[int] = []
    holder: dict[str, MediaBridgeComponent] = {}

    def on_exit(code: int) -> None:
        pass

    def start() -> None:
        calls.append(1)
        holder["c"].stop()

    component = MediaBridgeComponent(start, mode="thread", backoff_sec=(0, 0), on_exit=on_exit)
    holder["c"] = component
    component.run()
    assert calls == [1]

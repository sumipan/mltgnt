from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import mltgnt.persona
import mltgnt.persona.registry
import mltgnt.scheduler
import mltgnt.scheduler.loader
from mltgnt.scheduler import ScheduleJob


def test_list_personas_reexport() -> None:
    from mltgnt.persona import list_personas

    assert "list_personas" in mltgnt.persona.__all__
    assert list_personas is mltgnt.persona.registry.list_personas


def test_load_schedule_jobs_reexport() -> None:
    from mltgnt.scheduler import load_schedule_jobs

    assert "load_schedule_jobs" in mltgnt.scheduler.__all__
    assert load_schedule_jobs is mltgnt.scheduler.loader.load_schedule_jobs


_SNIPPET = (
    "import sys, json\n"
    "{imports}\n"
    "print(json.dumps(sorted(m for m in sys.modules if m.startswith('mltgnt'))))\n"
)


def _loaded(imports: str) -> set[str]:
    import json

    out = subprocess.run(
        [sys.executable, "-c", _SNIPPET.format(imports=imports)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return set(json.loads(out))


@pytest.mark.parametrize(
    ("package", "defining"),
    [
        ("mltgnt.persona", "mltgnt.persona.registry"),
        ("mltgnt.scheduler", "mltgnt.scheduler.loader"),
    ],
)
def test_reexport_loads_no_extra_module(package: str, defining: str) -> None:
    only_package = _loaded(f"import {package}")
    with_defining = _loaded(f"import {package}\nimport {defining}")
    assert defining in only_package
    assert only_package == with_defining


def test_list_personas_behavior(tmp_path: Path) -> None:
    from mltgnt.persona import list_personas

    agents = tmp_path / "agents"
    agents.mkdir()
    (agents / "alice.md").write_text("# alice\n", encoding="utf-8")
    (agents / "bob.md").write_text("# bob\n", encoding="utf-8")
    assert sorted(list_personas(agents)) == ["alice", "bob"]


def test_load_schedule_jobs_behavior(tmp_path: Path) -> None:
    from mltgnt.scheduler import load_schedule_jobs

    path = tmp_path / "s.yaml"
    path.write_text(
        "jobs:\n"
        "  - id: a\n"
        "    mode: interval\n"
        "    action: noop\n"
        "    interval_minutes: 5\n",
        encoding="utf-8",
    )
    jobs = load_schedule_jobs(path, default_timezone="UTC")
    assert len(jobs) == 1
    assert isinstance(jobs[0], ScheduleJob)


def test_scheduler_does_not_export_outcome() -> None:
    assert "Outcome" not in mltgnt.scheduler.__all__
    assert not hasattr(mltgnt.scheduler, "Outcome")
    with pytest.raises(ImportError):
        from mltgnt.scheduler import Outcome  # noqa: F401


def test_outcome_from_skill_outcome() -> None:
    import mltgnt.scheduler.runner
    from mltgnt.skill.outcome import Outcome

    assert mltgnt.scheduler.runner.Outcome is Outcome

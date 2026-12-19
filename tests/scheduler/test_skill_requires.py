"""Scheduled skill jobs skip when host capabilities are unmet (Issue #9268)."""
from __future__ import annotations

import sys
import threading
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.config import SkillConfig, set_skill_config
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.scheduler.runner import PersonaScheduler


@pytest.fixture(autouse=True)
def _reset_skill_config() -> None:
    saved = SkillConfig()
    yield
    set_skill_config(saved)


def _write_run_skill(
    repo_root: Path,
    name: str,
    requires: list[str] | None = None,
    *,
    env_passthrough: list[str] | None = None,
    bin_names: list[str] | None = None,
) -> None:
    skill_dir = repo_root / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    requires_block = ""
    if requires:
        req_lines = "\n".join(f"  - {r}" for r in requires)
        requires_block = f"requires:\n{req_lines}\n"
    env_block = ""
    if env_passthrough:
        env_lines = "\n".join(f"  - {e}" for e in env_passthrough)
        env_block = f"env_passthrough:\n{env_lines}\n"
    bin_block = ""
    if bin_names:
        bin_lines = "\n".join(f"  - {b}" for b in bin_names)
        bin_block = f"bin:\n{bin_lines}\n"
    script = skill_dir / "mark_ran.py"
    script.write_text(
        'from pathlib import Path\n'
        'Path(__file__).with_name("ran.marker").write_text("1", encoding="utf-8")\n',
        encoding="utf-8",
    )
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        "---\n"
        f"name: {name}\n"
        "description: test\n"
        f"{requires_block}"
        f"{env_block}"
        f"{bin_block}"
        "run:\n"
        f"  - {sys.executable}\n"
        "  - mark_ran.py\n"
        "---\n\nbody\n",
        encoding="utf-8",
    )


def _skill_job(skill_name: str, **overrides: object) -> ScheduleJob:
    defaults: dict[str, object] = {
        "id": "job_req",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "skill",
        "notify": "slack_custom",
        "slack_channel": "C1",
        "action_args": {"skill": skill_name},
    }
    defaults.update(overrides)
    return ScheduleJob.from_dict(defaults)


def _fake_enqueue(repo_root: Path):
    from mltgnt.skill.outcome import Outcome

    def _enqueue(*args, **kwargs):
        jobs_dir = repo_root / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        (jobs_dir / "enqueued.marker").write_text("1", encoding="utf-8")
        return Outcome.ok(""), None

    return _enqueue


def test_scheduled_skill_with_unmet_requires_is_skipped_and_notified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_run_skill(tmp_path, "skill-unmet", ["cap-a", "cap-b"])
    set_skill_config(
        SkillConfig(provided_capabilities=lambda: frozenset({"cap-a"}))
    )
    posts: list[str] = []

    class FakeSlack:
        def post(self, text, channel, thread_ts=None, extra=None):
            posts.append(text)
            return "msg-id"

    monkeypatch.setattr(
        "mltgnt.bridges.ghdag_bridge.run_job_with_reply",
        _fake_enqueue(tmp_path),
    )

    sch = PersonaScheduler(
        FakeSlack(),
        state_dir=tmp_path / "state",
        jobs=[_skill_job("skill-unmet")],
        repo_root=tmp_path,
        notify_channel_resolver=lambda _job: "C1",
    )
    sch.reload_jobs()
    d = date(2026, 7, 21)
    finished = threading.Event()
    sch._spawn_job(sch._jobs[0], d, on_finish=finished.set)
    assert finished.wait()

    job = sch._jobs[0]
    assert not (tmp_path / "skills" / "skill-unmet" / "ran.marker").is_file()
    assert not (tmp_path / "jobs" / "enqueued.marker").is_file()
    assert any("cap-b" in text for text in posts)
    assert sch.paths.skipped_path(job.id, d).is_file()
    assert not sch.paths.done_path(job.id, d).is_file()
    assert not sch.paths.failed_path(job.id, d).is_file()


def test_scheduled_skill_with_unmet_requires_skips_silently_when_message_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #10302: None skip message skips without Slack post."""
    _write_run_skill(tmp_path, "skill-unmet", ["cap-a", "cap-b"])
    set_skill_config(
        SkillConfig(
            provided_capabilities=lambda: frozenset({"cap-a"}),
            requires_skip_message=lambda _n, _m: None,
        )
    )
    post_calls: list[str] = []

    class FakeSlack:
        def post(self, text, channel, thread_ts=None, extra=None):
            post_calls.append(text)
            return "msg-id"

    monkeypatch.setattr(
        "mltgnt.bridges.ghdag_bridge.run_job_with_reply",
        _fake_enqueue(tmp_path),
    )

    sch = PersonaScheduler(
        FakeSlack(),
        state_dir=tmp_path / "state",
        jobs=[_skill_job("skill-unmet")],
        repo_root=tmp_path,
        notify_channel_resolver=lambda _job: "C1",
    )
    sch.reload_jobs()
    d = date(2026, 7, 21)
    finished = threading.Event()
    sch._spawn_job(sch._jobs[0], d, on_finish=finished.set)
    assert finished.wait()

    job = sch._jobs[0]
    assert not (tmp_path / "skills" / "skill-unmet" / "ran.marker").is_file()
    assert not (tmp_path / "jobs" / "enqueued.marker").is_file()
    assert post_calls == []
    assert sch.paths.skipped_path(job.id, d).is_file()
    assert not sch.paths.done_path(job.id, d).is_file()
    assert not sch.paths.failed_path(job.id, d).is_file()


def test_scheduled_skill_with_met_or_no_requires_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # AC2
    _write_run_skill(tmp_path, "skill-met", ["cap-a"])
    _write_run_skill(tmp_path, "skill-none", [])
    set_skill_config(
        SkillConfig(provided_capabilities=lambda: frozenset({"cap-a"}))
    )
    monkeypatch.setattr(
        "mltgnt.bridges.ghdag_bridge.run_job_with_reply",
        _fake_enqueue(tmp_path),
    )

    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[],
        repo_root=tmp_path,
    )
    sch.reload_jobs()
    d = date(2026, 7, 21)

    for skill_name in ("skill-met", "skill-none"):
        job = _skill_job(skill_name, id=f"job_{skill_name}")
        finished = threading.Event()
        sch._spawn_job(job, d, on_finish=finished.set)
        assert finished.wait()
        assert (tmp_path / "jobs" / "enqueued.marker").is_file()
        (tmp_path / "jobs" / "enqueued.marker").unlink()
        assert sch.paths.done_path(job.id, d).is_file()
        assert not sch.paths.skipped_path(job.id, d).is_file()


def test_scheduled_skill_with_missing_env_or_bin_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #10333 AC7."""
    _write_run_skill(
        tmp_path,
        "skill-deps",
        env_passthrough=["EXAMPLE_TOKEN"],
        bin_names=["example-cmd"],
    )
    set_skill_config(SkillConfig())
    monkeypatch.delenv("EXAMPLE_TOKEN", raising=False)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("EXAMPLE_SECRET_VALUE", "must-not-appear")
    posts: list[str] = []

    class FakeSlack:
        def post(self, text, channel, thread_ts=None, extra=None):
            posts.append(text)
            return "msg-id"

    monkeypatch.setattr(
        "mltgnt.bridges.ghdag_bridge.run_job_with_reply",
        _fake_enqueue(tmp_path),
    )

    sch = PersonaScheduler(
        FakeSlack(),
        state_dir=tmp_path / "state",
        jobs=[_skill_job("skill-deps")],
        repo_root=tmp_path,
        notify_channel_resolver=lambda _job: "C1",
    )
    sch.reload_jobs()
    d = date(2026, 7, 21)
    finished = threading.Event()
    sch._spawn_job(sch._jobs[0], d, on_finish=finished.set)
    assert finished.wait()

    job = sch._jobs[0]
    assert not (tmp_path / "jobs" / "enqueued.marker").is_file()
    assert sch.paths.skipped_path(job.id, d).is_file()
    assert len(posts) == 1
    assert posts[0] == (
        "Skipped skill 'skill-deps': missing: env:EXAMPLE_TOKEN, bin:example-cmd"
    )
    assert "EXAMPLE_SECRET_VALUE" not in posts[0]
    assert "must-not-appear" not in posts[0]


def test_start_background_refuses_requires_without_provider(
    tmp_path: Path,
) -> None:
    """Issue #10333 AC8."""
    from mltgnt.exceptions import ConfigError

    _write_run_skill(tmp_path, "skill-needs", ["cap-b"])
    set_skill_config(SkillConfig())
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[_skill_job("skill-needs", id="job_cb")],
        repo_root=tmp_path,
    )
    with pytest.raises(ConfigError) as exc:
        sch.start_background()
    assert exc.value.code == "SKILL_REQUIRES_UNCHECKED"
    assert "job_cb" in str(exc.value)
    assert "skill-needs" in str(exc.value)
    assert sch._thread is None


def test_reload_keeps_previous_jobs_when_requires_unchecked(
    tmp_path: Path,
) -> None:
    """Issue #10333 AC9."""
    _write_run_skill(tmp_path, "skill-ok", [])
    _write_run_skill(tmp_path, "skill-needs", ["cap-b"])
    set_skill_config(SkillConfig())
    job_list = [_skill_job("skill-ok", id="job_ok")]
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=job_list,
        repo_root=tmp_path,
    )
    sch.reload_jobs()
    before = list(sch._jobs)
    job_list.append(_skill_job("skill-needs", id="job_bad"))
    sch.reload_jobs()
    assert sch._jobs == before


def test_start_background_allows_provider_or_no_requires(
    tmp_path: Path,
) -> None:
    """Issue #10333 AC10."""
    _write_run_skill(tmp_path, "skill-needs", ["cap-b"])
    _write_run_skill(tmp_path, "skill-plain", [])
    set_skill_config(SkillConfig(provided_capabilities=lambda: frozenset({"cap-b"})))
    sch_with_provider = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[_skill_job("skill-needs")],
        repo_root=tmp_path,
    )
    sch_with_provider.start_background()
    try:
        assert sch_with_provider._thread is not None
        assert sch_with_provider._thread.is_alive()
    finally:
        sch_with_provider.stop()

    sch_no_requires = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[_skill_job("skill-plain")],
        repo_root=tmp_path,
    )
    set_skill_config(SkillConfig())
    sch_no_requires.start_background()
    try:
        assert sch_no_requires._thread is not None
        assert sch_no_requires._thread.is_alive()
    finally:
        sch_no_requires.stop()

    PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[_skill_job("skill-needs")],
        repo_root=tmp_path,
    )


def test_provider_exception_marks_job_failed(tmp_path: Path) -> None:
    # AC4
    _write_run_skill(tmp_path, "skill-boom", ["cap-a"])

    def _boom() -> frozenset[str]:
        raise RuntimeError("provider broken")

    set_skill_config(SkillConfig(provided_capabilities=_boom))
    posts: list[str] = []

    class FakeSlack:
        def post(self, text, channel, thread_ts=None, extra=None):
            posts.append(text)
            return "msg-id"

    sch = PersonaScheduler(
        FakeSlack(),
        state_dir=tmp_path / "state",
        jobs=[_skill_job("skill-boom")],
        repo_root=tmp_path,
        notify_channel_resolver=lambda _job: "C1",
    )
    sch.reload_jobs()
    d = date(2026, 7, 21)
    finished = threading.Event()
    sch._spawn_job(sch._jobs[0], d, on_finish=finished.set)
    assert finished.wait()

    job = sch._jobs[0]
    assert not (tmp_path / "jobs" / "enqueued.marker").is_file()
    assert sch.paths.failed_path(job.id, d).is_file()
    reason = sch.paths.failed_path(job.id, d).read_text(encoding="utf-8")
    assert "RuntimeError" in reason
    assert any("RuntimeError" in text for text in posts)


def test_dependent_of_skipped_skill_job_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_run_skill(tmp_path, "skill-unmet", ["cap-a", "cap-b"])
    set_skill_config(
        SkillConfig(provided_capabilities=lambda: frozenset({"cap-a"}))
    )
    monkeypatch.setattr(
        "mltgnt.bridges.ghdag_bridge.run_job_with_reply",
        _fake_enqueue(tmp_path),
    )
    dep = _skill_job("skill-unmet", id="dep_job")
    child = ScheduleJob.from_dict(
        {
            "id": "child_job",
            "mode": "scheduled",
            "every_day_at": "11:00",
            "action": "noop",
            "notify": "silent",
            "depends_on": ["dep_job"],
        }
    )
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[dep, child],
        repo_root=tmp_path,
    )
    sch.reload_jobs()
    d = date(2026, 7, 21)
    finished = threading.Event()
    sch._spawn_job(dep, d, on_finish=finished.set)
    assert finished.wait()
    assert sch.paths.skipped_path(dep.id, d).is_file()

    from datetime import datetime
    from zoneinfo import ZoneInfo

    now = datetime(2026, 7, 21, 11, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
    with patch.object(sch, "execute_action") as mock_exec:
        sch.tick(now)

    mock_exec.assert_not_called()
    assert sch.paths.skipped_path(child.id, d).is_file()
    assert not sch.paths.done_path(child.id, d).is_file()

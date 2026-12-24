import logging
from datetime import UTC, datetime
from pathlib import Path

from mltgnt.scheduler.actions import patrol, skill


def test_scheduler_action_warnings(tmp_path: Path, caplog, capsys) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    bad = blocker / "audit.jsonl"
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    with caplog.at_level(logging.WARNING):
        skill._write_skill_result_audit(bad, skill_name="s", job_id="j", exit_code=0, diagnostics=[])
        assert skill._resolve_task_timeout_sec("j", "bad") is None
        patrol.append_patrol_audit(bad, job_id="j", allowed=True, reason="ok", eligible_ids=(), selected_ids=(), chargeable_posts_today=0, permission="all", timestamp=ts)
    records = [(r.name, r.levelno) for r in caplog.records]
    assert records == [("mltgnt.scheduler.actions.skill", logging.WARNING)] * 2 + [("mltgnt.scheduler.actions.patrol", logging.WARNING)]
    assert capsys.readouterr().err == ""

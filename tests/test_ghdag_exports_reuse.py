from __future__ import annotations

import json
from pathlib import Path

import pytest
from ghdag.dag import REPLY_BLOCK_INFO, split_reply_block

from mltgnt.bridges.ghdag_bridge import EnqueuedTask, run_job_with_reply, task_listener
from mltgnt.scheduler.fanout import fanout_prompt_suffix

DEP_UUID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
TASK_UUID = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"


def _call(tmp_path: Path):
    jobs_dir = tmp_path / "jobs"
    done_dir = jobs_dir / "done"
    done_dir.mkdir(parents=True)
    return run_job_with_reply(
        "prompt",
        "claude",
        None,
        0.2,
        "idem-key",
        jobs_dir,
        done_dir,
    )


def test_task_uuid_taken_from_uuid_field_not_depends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    line = json.dumps({"depends": [DEP_UUID], "uuid": TASK_UUID, "engine": "claude"})
    assert line.index(DEP_UUID) < line.index(TASK_UUID)
    monkeypatch.setattr("ghdag.pipeline.TaskQueue.enqueue", lambda self, *a, **k: [line])

    seen: list[EnqueuedTask] = []
    with task_listener(seen.append):
        _call(tmp_path)

    assert [t.uuid for t in seen] == [TASK_UUID]


@pytest.mark.parametrize(
    "line",
    ["no uuid here", json.dumps({"engine": "claude", "depends": [DEP_UUID]})],
)
def test_enqueue_line_without_uuid_field_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    monkeypatch.setattr("ghdag.pipeline.TaskQueue.enqueue", lambda self, *a, **k: [line])

    outcome, reply = _call(tmp_path)

    assert outcome.outcome == "failed"
    assert outcome.code == "OTHER"
    assert reply is None


@pytest.mark.parametrize("permission", [None, "read-only"])
def test_fanout_suffix_example_is_valid_reply_block(permission: str | None) -> None:
    suffix = fanout_prompt_suffix(permission)

    _, block = split_reply_block(suffix)

    assert block is not None
    assert suffix.count(f"```{REPLY_BLOCK_INFO}\n") == 1
    if permission is not None:
        assert block.children
        assert all(c.get("permission") == permission for c in block.children)

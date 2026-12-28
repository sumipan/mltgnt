from __future__ import annotations

import logging
from pathlib import Path

import pytest

from mltgnt.exceptions import ScheduleConfigError
from mltgnt.scheduler.loader import load_schedule_jobs


def _job(job_id: str, extra: str = "") -> str:
    return (
        f"  - id: {job_id}\n    mode: interval\n    action: noop\n"
        f"    interval_minutes: 5\n{extra}"
    )


def _write(d: Path, name: str, text: str) -> None:
    p = d / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _load(d: Path):
    return load_schedule_jobs(d, default_timezone="UTC")


def test_files_are_joined_in_name_order(tmp_path):
    _write(tmp_path, "b.yaml", "jobs:\n" + _job("b1"))
    _write(tmp_path, "a.yaml", "jobs:\n" + _job("a1") + _job("a2"))
    assert [j.id for j in _load(tmp_path)] == ["a1", "a2", "b1"]


def test_other_extensions_and_subdirectories_are_ignored(tmp_path):
    _write(tmp_path, "a.yaml", "jobs:\n" + _job("a1"))
    _write(tmp_path, "c.yml", "jobs:\n" + _job("c1"))
    _write(tmp_path, "notes.txt", "jobs:\n" + _job("n1"))
    _write(tmp_path, "sub/d.yaml", "jobs:\n" + _job("d1"))
    assert [j.id for j in _load(tmp_path)] == ["a1"]


@pytest.mark.parametrize("extra", ["", "    enabled: false\n"], ids=["enabled", "disabled"])
def test_duplicate_id_across_files(tmp_path, extra):
    _write(tmp_path, "a.yaml", "jobs:\n" + _job("dup"))
    _write(tmp_path, "b.yaml", "jobs:\n" + _job("dup", extra))
    with pytest.raises(ScheduleConfigError) as ei:
        _load(tmp_path)
    assert ei.value.code == "SCHEDULE_INVALID"
    msg = str(ei.value)
    assert "dup" in msg and "a.yaml" in msg and "b.yaml" in msg
    assert ei.value.hint


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ("jobs: [unclosed\n", "SCHEDULE_INVALID"),
        ("jobs: []\nbogus: 1\n", "SCHEDULE_UNKNOWN_KEY"),
        ("jobs:\n  - id: bad\n    action: noop\n    mode: nonsense\n", "SCHEDULE_INVALID"),
    ],
    ids=["bad-yaml", "unknown-top-key", "invalid-job"],
)
def test_invalid_file_error_names_the_file(tmp_path, content, code):
    _write(tmp_path, "a.yaml", "jobs:\n" + _job("a1"))
    _write(tmp_path, "broken.yaml", content)
    with pytest.raises(ScheduleConfigError) as ei:
        _load(tmp_path)
    assert str(ei.value).startswith("broken.yaml: ")
    assert ei.value.code == code
    assert ei.value.hint


@pytest.mark.parametrize("files", [[], ["x.yml"]], ids=["empty", "only-yml"])
def test_directory_without_yaml_files_warns(tmp_path, caplog, files):
    for name in files:
        _write(tmp_path, name, "jobs: []\n")
    with caplog.at_level(logging.WARNING):
        assert _load(tmp_path) == []
    assert any(
        r.levelno == logging.WARNING and str(tmp_path) in r.getMessage()
        for r in caplog.records
    )

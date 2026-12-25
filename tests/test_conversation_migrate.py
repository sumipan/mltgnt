import os

import pytest

from mltgnt.cli.main import main
from mltgnt.conversation import migrate as m

SUMMARY = "unchanged: {}\nrename: {}\nunreadable: {}\ncollision: {}\n"

def _run(root, capsys, *extra):
    dirs = [f"--{n}-dir={root / n}" for n in ("queue", "sessions", "thread-index")]
    with pytest.raises(SystemExit) as info:
        main(["conversation", "migrate", *dirs, *extra])
    return (info.value.code, *capsys.readouterr())

@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_write_failure_reports_code_and_hint(tmp_path, capsys):
    tmp_path.chmod(0o555)
    try:
        code, _, err = _run(tmp_path, capsys)
    finally:
        tmp_path.chmod(0o755)
    assert code == 2 and f"error[{m.CODE_WRITE_FAILED}]: " in err and "\nhint: " in err and "Traceback" not in err

def test_unreadable_and_collision_report_codes(tmp_path, capsys):
    (tmp_path / "queue" / "nodash").mkdir(parents=True)
    (tmp_path / "sessions").mkdir()
    for name in ("C1-a-b.jsonl", "C1-a%2Db.jsonl"):
        (tmp_path / "sessions" / name).write_text("")
    code, out, err = _run(tmp_path, capsys)
    assert code == 1 and err.count("hint: ") == 2 and out == SUMMARY.format(1, 0, 1, 1)
    assert f"error[{m.CODE_KEY_UNREADABLE}]: unreadable: nodash\n" in err
    assert f"error[{m.CODE_KEY_COLLISION}]: collision: C1-a-b.jsonl -> C1-a%2Db.jsonl (exists)\n" in err

@pytest.mark.parametrize("extra", [["--dry-run"], []])
def test_success_and_dry_run_output(tmp_path, capsys, extra):
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "C1-a-b.jsonl").write_text("")
    code, out, err = _run(tmp_path, capsys, *extra)
    assert code == 0 and err == "" and ("backup: " in out) == (not extra)
    assert out.startswith(SUMMARY.format(0, 1, 0, 0) + "  C1-a-b.jsonl -> C1-a%2Db.jsonl (C1:a-b)\n")


def test_marker_content_and_mode(tmp_path):
    import json
    import stat

    old = os.umask(0o022)
    try:
        m.write_store_marker(tmp_path / "store")
    finally:
        os.umask(old)
    marker = tmp_path / "store" / m.STORE_MARKER_NAME
    assert json.loads(marker.read_text(encoding="utf-8")) == {"version": m.STORE_VERSION}
    assert stat.S_IMODE(marker.stat().st_mode) == 0o644


def test_marker_write_oserror_reports_write_failed(tmp_path, capsys, monkeypatch):
    def boom(path, text, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(m, "atomic_write_text", boom)
    code, _, err = _run(tmp_path, capsys)
    assert code == 2 and f"error[{m.CODE_WRITE_FAILED}]: " in err


@pytest.mark.parametrize("name", ["queue", "sessions", "thread-index"])
def test_store_path_under_regular_file_reports_read_failed(tmp_path, capsys, name):
    blocker = tmp_path / "blocker"
    blocker.write_text("")
    dirs = {n: tmp_path / n for n in ("queue", "sessions", "thread-index")}
    dirs[name] = blocker / name
    args = [f"--{n}-dir={d}" for n, d in dirs.items()]
    with pytest.raises(SystemExit) as info:
        main(["conversation", "migrate", *args])
    err = capsys.readouterr().err
    assert info.value.code == 2 and err.startswith(f"error[{m.CODE_READ_FAILED}]: ")
    assert str(blocker) in err
    assert "\nhint: " in err and "Traceback" not in err


def test_read_store_version_oserror_raises_config_error(tmp_path):
    from mltgnt.exceptions import ConfigError

    blocker = tmp_path / "blocker"
    blocker.write_text("")
    with pytest.raises(ConfigError) as info:
        m.read_store_version(blocker / "store")
    assert info.value.code == m.CODE_READ_FAILED


def test_missing_store_dirs_are_treated_as_empty(tmp_path, capsys):
    assert m.read_store_version(tmp_path / "missing") is None
    code, out, err = _run(tmp_path, capsys)
    assert code == 0 and out == SUMMARY.format(0, 0, 0, 0)
    for n in ("queue", "sessions", "thread-index"):
        assert (tmp_path / n / m.STORE_MARKER_NAME).is_file()

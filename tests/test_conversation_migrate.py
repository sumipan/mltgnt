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

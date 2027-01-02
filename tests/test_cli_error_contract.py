import json

import pytest

from mltgnt.cli.main import main
from mltgnt.cli.run import _FACTORY_USAGE_HINT
from mltgnt.memory.dream import DreamSection, DreamSummary, write_dream

def _run(capsys, *argv):
    with pytest.raises(SystemExit) as info:
        main([str(a) for a in argv])
    return (info.value.code, *capsys.readouterr())

@pytest.mark.parametrize("argv", [["--no-such-option"], ["memory", "migrate", "--chat-dir", "."]])
def test_usage_error(capsys, argv):
    code, _, err = _run(capsys, *argv)
    assert code == 2 and err.startswith("error[USAGE_INVALID]: ") and "\nhint: run 'mltgnt" in err

@pytest.mark.parametrize("sub, tz, want", [("", "Not/AZone", (2, "error[CONFIG_INVALID]: ")),
    ("missing", "UTC", (1, "error[MEMORY_STORE_NOT_FOUND]: ")), ("", "UTC", (0, ""))])
def test_migrate(tmp_path, capsys, sub, tz, want):
    code, _, err = _run(capsys, "memory", "migrate", "--chat-dir", tmp_path / sub, "--timezone", tz)
    assert (code, err[: len(want[1])]) == want and (err == "") == (code == 0)

@pytest.mark.parametrize("write, category, want", [(False, "likes", "error[DREAM_NOT_FOUND]: "),
    (True, "nope", "error[DREAM_CATEGORY_NOT_FOUND]: "), (True, "likes", "")])
def test_forget(tmp_path, capsys, monkeypatch, write, category, want):
    monkeypatch.chdir(tmp_path)
    if write:
        write_dream(tmp_path / "p", DreamSummary("p", [DreamSection("likes", "x", 1)], "2026-01-01T00:00:00+00:00"))
    code, out, err = _run(capsys, "memory", "dream", "forget", "p", "--category", category, "--chat-dir", tmp_path)
    assert (code, err.startswith(want)) == ((1 if want else 0), True)
    assert ("hint: available categories: likes" in err) == (category == "nope")
    assert (out == "Removed category 'likes' from dream summary for p\n") == (code == 0)

@pytest.mark.parametrize("argv", [["show", "p"], ["forget", "p", "--category", "likes"]])
def test_dream_broken_file(tmp_path, capsys, monkeypatch, argv):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "p" / "memory").mkdir(parents=True)
    (tmp_path / "p" / "memory" / "dream.json").write_text("{broken")
    code, _, err = _run(capsys, "memory", "dream", *argv, "--chat-dir", tmp_path)
    assert code == 1 and err.startswith("error[DREAM_INVALID]: ") and "\nhint: " in err


@pytest.mark.parametrize("content", ["[", "[]"])
def test_catalog_bad_titles(tmp_path, capsys, content):
    (tmp_path / "t.json").write_text(content)
    code, _, err = _run(capsys, "skill", "catalog", "skills", "--titles", tmp_path / "t.json")
    assert code == 2 and err.startswith("error[CONFIG_INVALID]: ") and f"\nhint: fix {tmp_path / 't.json'}" in err

def test_catalog_build_failure(tmp_path, capsys):
    code, _, err = _run(capsys, "skill", "catalog", "skills", "--repo", tmp_path)
    assert code == 3 and err.startswith("error[DEPENDENCY_FAILED]: ")
    assert "\nhint: pass a git work tree with --repo" in err


def test_scheduler_badformat(capsys):
    code, _, err = _run(capsys, "schedule", "run-once", "job1", "--scheduler", "badformat")
    assert code == 2 and err.startswith("error[CONFIG_INVALID]: ")
    assert "--scheduler" in err and "--components" not in err
    assert f"\nhint: {_FACTORY_USAGE_HINT}" in err


def test_components_badformat(capsys):
    code, _, err = _run(capsys, "run", "--components", "badformat")
    assert code == 2
    assert err.startswith(
        "error[CONFIG_INVALID]: --components must be in 'module:function' format, got: 'badformat'\n"
    )
    assert f"\nhint: {_FACTORY_USAGE_HINT}" in err


def test_scheduler_module_not_found(capsys):
    code, _, err = _run(capsys, "schedule", "run-once", "job1", "--scheduler", "no_such_module_xyz:make")
    assert code == 2 and "--scheduler" in err and "--components" not in err


@pytest.mark.parametrize("argv", [
    ["skill", "lint", "{p}/none"],
    ["skill", "explain", "{p}/none", "--result", "{p}/r.md"],
    ["skill", "fence", "{p}/none", "--ledger", "{p}/l", "--code", "{p}"],
    ["skill", "import-fence", "{p}/none", "--tools", "{p}/t", "--ledger", "{p}/l", "--package", "x"],
    ["skill", "portable", "{p}/none", "--ledger", "{p}/l", "--package", "x"],
    ["persona", "fence", "{p}/none", "--ledger", "{p}/l", "--code", "{p}"],
])
def test_missing_path_has_hint(tmp_path, capsys, argv):
    code, _, err = _run(capsys, *[a.format(p=tmp_path) for a in argv])
    assert code == 2 and err.startswith("error[CONFIG_INVALID]: ") and "\nhint: " in err


def test_explain_non_utf8_result(tmp_path, capsys):
    (tmp_path / "SKILL.md").write_text("---\nname: x\ndescription: d\n---\nbody\n")
    bad = tmp_path / "r.md"
    bad.write_bytes(b"\xff\xfe\x00bad")
    code, _, err = _run(capsys, "skill", "explain", tmp_path, "--result", bad)
    assert code == 2 and err.startswith("error[CONFIG_INVALID]: ")
    assert str(bad) in err and "\nhint: " in err

@pytest.mark.parametrize("argv, msg, hint", [
    (["hub", "serve", "x.yml", "--config", "y.yml"], "--config", "mltgnt hub serve"),
    (["memory", "migrate", "--bogus"], None, "mltgnt memory migrate"),
    (["nosuch"], None, "mltgnt"),
    (["--no-such-option"], None, "mltgnt"),
])
def test_usage_hint_names_command(capsys, argv, msg, hint):
    code, _, err = _run(capsys, *argv)
    assert code == 2 and err.startswith("error[USAGE_INVALID]: ")
    assert (msg is None) or err.startswith(f"error[USAGE_INVALID]: unrecognized arguments: {msg}")
    assert f"hint: run '{hint} --help'" in err

@pytest.mark.parametrize("extra, hint", [
    (["memory", "migrate", "--timezone", "UTC"], "mltgnt memory migrate"),
    (["memory", "dream", "show", "p"], "mltgnt memory dream show"),
])
def test_unrecognized_hint_nested(tmp_path, capsys, extra, hint):
    code, _, err = _run(capsys, *extra, "--chat-dir", tmp_path, "--bogus")
    assert code == 2 and err.startswith("error[USAGE_INVALID]: unrecognized arguments: --bogus")
    assert f"hint: run '{hint} --help'" in err


def _json_error(capsys, *argv):
    code, out, err = _run(capsys, *argv)
    return code, json.loads(out), err


def test_json_lint_missing_dir(tmp_path, capsys):
    code, data, err = _json_error(capsys, "skill", "lint", tmp_path / "none", "--json")
    assert code == 2 and err.startswith("error[CONFIG_INVALID]: ")
    assert data["error"]["code"] == "CONFIG_INVALID"
    assert data["error"]["message"] in err
    assert data["error"]["hint"] == "pass a directory that contains SKILL.md files"


@pytest.mark.parametrize("cmd, extra", [("fence", ["--code", "."]), ("portable", ["--package", "x"])])
def test_json_missing_ledger(tmp_path, capsys, cmd, extra):
    code, data, err = _json_error(
        capsys, "skill", cmd, tmp_path, "--ledger", tmp_path / "nope.txt", *extra, "--json"
    )
    assert code == 2 and err.startswith("error[CONFIG_INVALID]: ")
    assert data["error"]["code"] == "CONFIG_INVALID"
    assert str(tmp_path / "nope.txt") in data["error"]["message"]
    assert data["error"]["hint"] == "pass an existing ledger file with --ledger"


def test_json_bad_scheduler(capsys):
    code, data, err = _json_error(
        capsys, "schedule", "run-once", "job1", "--scheduler", "badformat", "--json"
    )
    assert code == 2 and data["error"]["code"] == "CONFIG_INVALID"
    assert "--scheduler" in data["error"]["message"]
    assert data["error"]["hint"] == _FACTORY_USAGE_HINT


@pytest.mark.parametrize(
    "argv",
    [
        ["skill", "lint", "--json"],
        ["skill", "fence", "d", "--json"],
        ["skill", "portable", "d", "--json"],
        ["schedule", "run-once", "job1", "--json"],
    ],
)
def test_json_missing_required_argument(capsys, argv):
    code, data, err = _json_error(capsys, *argv)
    assert code == 2 and err.startswith("error[USAGE_INVALID]: ")
    assert data["error"]["code"] == "USAGE_INVALID"
    assert "the following arguments are required" in data["error"]["message"]
    assert data["error"]["message"] in err
    assert data["error"]["hint"].startswith("run 'mltgnt")


def test_json_unknown_job_id(capsys, monkeypatch):
    import mltgnt.cli.schedule as sched
    from mltgnt.exceptions import MltgntError
    from mltgnt.scheduler.runner import PersonaScheduler

    def _run_once(self, job_id, **kwargs):
        raise MltgntError(
            f"schedule job not found: {job_id!r}",
            code="SCHEDULE_JOB_NOT_FOUND",
            hint="Valid job ids: a.",
        )

    monkeypatch.setattr(PersonaScheduler, "run_once", _run_once)
    monkeypatch.setattr(
        sched.run_module, "resolve_factory", lambda *a, **k: lambda: object.__new__(PersonaScheduler)
    )
    code, data, err = _json_error(
        capsys, "schedule", "run-once", "nope", "--scheduler", "m:f", "--json"
    )
    assert code == 1 and err.startswith("error[SCHEDULE_JOB_NOT_FOUND]: ")
    assert data == {
        "error": {
            "code": "SCHEDULE_JOB_NOT_FOUND",
            "message": "schedule job not found: 'nope'",
            "hint": "Valid job ids: a.",
        }
    }


def test_no_json_stdout_empty(tmp_path, capsys):
    code, out, err = _run(capsys, "skill", "lint", tmp_path / "none")
    assert code == 2 and out == "" and err.startswith("error[CONFIG_INVALID]: ")
    code, out, _ = _run(capsys, "skill", "lint")
    assert code == 2 and out == ""


def test_catalog_non_utf8_titles(tmp_path, capsys):
    (tmp_path / "t.json").write_bytes(b"\xff\xfe\x00bad")
    code, out, err = _run(capsys, "skill", "catalog", "skills", "--titles", tmp_path / "t.json")
    assert code == 2 and err.startswith("error[CONFIG_INVALID]: ")
    assert str(tmp_path / "t.json") in err and "\nhint: " in err

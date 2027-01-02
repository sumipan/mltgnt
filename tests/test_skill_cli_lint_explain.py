"""CLI tests for ``mltgnt skill lint``, ``explain`` and ``catalog``."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from mltgnt.cli.main import main


def _run(capsys, *argv):
    with pytest.raises(SystemExit) as info:
        main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return info.value.code, out, err


def _skill(root: Path, name: str, frontmatter: str, files: tuple[str, ...] = ()) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\n{frontmatter}\n---\n\nBody.\n", encoding="utf-8")
    for rel in files:
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text("x = 1\n", encoding="utf-8")
    return d


def _clean(root: Path, name: str = "good") -> Path:
    return _skill(root, name, f"name: {name}\ndescription: ok")


def _schema_bad(root: Path, name: str = "badschema") -> Path:
    return _skill(root, name, f"name: {name}\ndescription: ok\nbogus_key: 1")


def _nodesc(root: Path, name: str = "nodesc") -> Path:
    return _skill(root, name, f"name: {name}")


def _badyaml(root: Path, name: str = "badyaml") -> Path:
    return _skill(root, name, "name: [unclosed\ndescription: x")


def _lines(out: str, *needles: str) -> list[str]:
    return [ln for ln in out.splitlines() if all(n in ln for n in needles)]


def test_lint_schema_error(tmp_path, capsys):
    _schema_bad(tmp_path)
    code, out, _ = _run(capsys, "skill", "lint", tmp_path)
    assert code == 1
    assert len(_lines(out, str(tmp_path / "badschema"), "SCHEMA")) == 1


@pytest.mark.parametrize("make, name", [(_badyaml, "badyaml"), (_nodesc, "nodesc")])
def test_lint_load_error(tmp_path, capsys, make, name):
    make(tmp_path)
    code, out, _ = _run(capsys, "skill", "lint", tmp_path)
    assert code == 1
    assert len(_lines(out, str(tmp_path / name), "cannot load")) == 1


def test_lint_cross_skill_error(tmp_path, capsys):
    _skill(tmp_path, "consumer", "name: consumer\ndescription: ok\nconsumes:\n  - producer: nosuch")
    code, out, _ = _run(capsys, "skill", "lint", tmp_path)
    assert code == 1
    assert _lines(out, "V18")


def test_lint_clean_tree(tmp_path, capsys):
    _clean(tmp_path, "one")
    _clean(tmp_path, "two")
    code, out, _ = _run(capsys, "skill", "lint", tmp_path)
    assert (code, out) == (0, "")


@pytest.mark.parametrize("flag, shown", [([], False), (["--all"], True)])
def test_lint_notes_only_with_all(tmp_path, capsys, flag, shown):
    _skill(
        tmp_path,
        "noted",
        "name: noted\ndescription: ok\nside_effects: {writes: []}",
        files=("scripts/go.py",),
    )
    code, out, _ = _run(capsys, "skill", "lint", tmp_path, *flag)
    assert code == 0
    assert bool(_lines(out, "V13")) is shown


def test_lint_scope_follows_path(tmp_path, capsys):
    good = _clean(tmp_path)
    _schema_bad(tmp_path)
    code, out, _ = _run(capsys, "skill", "lint", tmp_path)
    assert code == 1 and _lines(out, "badschema", "SCHEMA")
    code, out, _ = _run(capsys, "skill", "lint", good)
    assert code == 0 and "badschema" not in out


def test_lint_json_findings(tmp_path, capsys):
    _schema_bad(tmp_path)
    _nodesc(tmp_path)
    code, out, _ = _run(capsys, "skill", "lint", tmp_path, "--json")
    assert code == 1
    rows = json.loads(out)
    schema = [r for r in rows if r["code"] == "SCHEMA"]
    load = [r for r in rows if r["code"] == "LOAD"]
    assert len(schema) == 1 and schema[0]["skill"].endswith("badschema/SKILL.md")
    assert len(load) == 1 and load[0]["severity"] == "error"
    assert load[0]["skill"].endswith("nodesc/SKILL.md")


def test_lint_json_clean(tmp_path, capsys):
    _clean(tmp_path)
    code, out, _ = _run(capsys, "skill", "lint", tmp_path, "--json")
    assert (code, json.loads(out)) == (0, [])


def _explain_skill(root: Path) -> Path:
    return _skill(
        root,
        "explainer",
        "name: explainer\ndescription: ok\ndeclarations:\n  - name: NOTE_IT\n    payload: text",
    )


def test_explain_success(tmp_path, capsys):
    skill = _explain_skill(tmp_path)
    result = tmp_path / "result.txt"
    result.write_text("some body line\nNOTE_IT: something\n", encoding="utf-8")
    code, out, _ = _run(capsys, "skill", "explain", skill, "--result", result)
    assert code == 0
    payload = json.loads(out)
    assert [d["name"] for d in payload["declarations"]] == ["NOTE_IT"]
    assert payload["declarations"][0]["payload"] == "something"
    assert "NOTE_IT" not in payload["body"]
    assert "some body line" in payload["body"]
    assert payload["violations"] == []


def test_explain_missing_result(tmp_path, capsys):
    skill = _explain_skill(tmp_path)
    result = tmp_path / "absent.txt"
    code, _, err = _run(capsys, "skill", "explain", skill, "--result", result)
    assert code == 2
    assert err.startswith("error[CONFIG_INVALID]: ") and str(result) in err


def test_explain_unloadable_skill(tmp_path, capsys):
    skill = _nodesc(tmp_path)
    result = tmp_path / "result.txt"
    result.write_text("body\n", encoding="utf-8")
    code, _, err = _run(capsys, "skill", "explain", skill, "--result", result)
    assert code == 2
    assert err.startswith("error[CONFIG_INVALID]: ") and "\nhint: " in err


def _git_repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "skills").mkdir(parents=True)
    (repo / "skills" / ".keep").write_text("", encoding="utf-8")

    def git(*a: str) -> None:
        subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.name", "tester")
    git("config", "user.email", "tester@example.invalid")
    git("config", "commit.gpgsign", "false")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    return repo


def test_catalog_empty_skills_prints_table(tmp_path, capsys):
    repo = _git_repo(tmp_path)
    code, out, _ = _run(capsys, "skill", "catalog", "skills", "--repo", repo)
    assert code == 0
    assert "|" in out and "---" in out
    assert len(out.strip().splitlines()) == 2


def test_catalog_titles_and_out(tmp_path, capsys):
    repo = _git_repo(tmp_path)
    titles = tmp_path / "titles.json"
    titles.write_text(json.dumps({"o/r#1": "A title"}), encoding="utf-8")
    dest = tmp_path / "catalog.md"
    code, out, _ = _run(
        capsys, "skill", "catalog", "skills", "--repo", repo,
        "--titles", titles, "--out", dest,
    )
    assert (code, out) == (0, "")
    text = dest.read_text(encoding="utf-8")
    assert "|" in text and "---" in text


@pytest.mark.parametrize(
    "front",
    ["turn_context: {run: [echo], extra: 1}", "turn_context: {body: with_output}"],
)
def test_lint_turn_context_errors(tmp_path, capsys, front):
    _skill(tmp_path, "tc", f"name: tc\ndescription: ok\n{front}")
    code, out, _ = _run(capsys, "skill", "lint", tmp_path)
    assert code == 1
    assert len(_lines(out, str(tmp_path / "tc"), "cannot load")) == 1


@pytest.mark.parametrize("make", [_nodesc, _badyaml])
def test_lint_json_load_hint(tmp_path, capsys, make):
    make(tmp_path)
    _, out, _ = _run(capsys, "skill", "lint", tmp_path, "--json")
    load = [r for r in json.loads(out) if r["code"] == "LOAD"]
    assert len(load) == 1 and load[0]["hint"]


def test_lint_json_skill_path_relative(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _skill(
        Path("skills"),
        "consumer",
        "name: consumer\ndescription: ok\nbogus_key: 1\nconsumes:\n  - producer: nosuch",
    )
    _, out, _ = _run(capsys, "skill", "lint", "skills", "--json")
    rows = json.loads(out)
    codes = {r["code"] for r in rows}
    assert {"SCHEMA", "V18"} <= codes
    expected = str(Path("skills") / "consumer" / "SKILL.md")
    assert all(r["skill"] == expected for r in rows)


def test_lint_absolute_write_path_is_error(tmp_path, capsys):
    _skill(tmp_path, "w", "name: w\ndescription: ok\nside_effects:\n  writes: [/abs/out.md]")
    code, out, _ = _run(capsys, "skill", "lint", tmp_path)
    assert code == 1
    assert len([ln for ln in out.splitlines() if "error: V17" in ln]) == 1

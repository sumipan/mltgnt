"""Per-skill and set-level lint rules from mltgnt.skill.rules."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from mltgnt.skill import discover
from mltgnt.skill.rules import run_set_rules, run_skill_rules


def _skill(root: Path, dirname: str, fm: dict | None = None, *, scripts=(), readme=False) -> Path:
    d = root / dirname
    d.mkdir(parents=True, exist_ok=True)
    md = d / "SKILL.md"
    md.write_text("---\nname: x\n---\nbody\n", encoding="utf-8")
    for rel in scripts:
        f = d / "scripts" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x", encoding="utf-8")
    if readme:
        (d / "README.md").write_text("r", encoding="utf-8")
    return md


def _paths(findings) -> list[str]:
    return [f.path for f in findings]


def _severity(findings, path=""):
    return {f.severity for f in findings if f.path == path}


def test_scripts_without_side_effects_reported(tmp_path):
    md = _skill(tmp_path, "s", scripts=["run.py"], readme=True)
    assert "" in _paths(run_skill_rules({"name": "s"}, md))
    assert _paths(run_skill_rules({"name": "s", "side_effects": {}}, md)) == []


def test_cache_and_hidden_scripts_do_not_count(tmp_path):
    md = _skill(tmp_path, "s", scripts=["__pycache__/a.pyc", ".hidden", "sub/.x"])
    assert run_skill_rules({"name": "s"}, md) == []


def test_missing_readme_is_note_and_readme_clears_it(tmp_path):
    md = _skill(tmp_path, "s", scripts=["run.py"])
    findings = run_skill_rules({"name": "s", "side_effects": {}}, md)
    assert _paths(findings) == [""]
    assert _severity(findings) == {"note"}
    (md.parent / "README.md").write_text("r", encoding="utf-8")
    assert run_skill_rules({"name": "s", "side_effects": {}}, md) == []


def test_name_must_match_directory(tmp_path):
    md = _skill(tmp_path, "s")
    assert "name" in _paths(run_skill_rules({"name": "other"}, md))
    assert run_skill_rules({"name": "s"}, md) == []
    assert run_skill_rules({}, md) == []


def test_absolute_and_home_writes_reported(tmp_path):
    md = _skill(tmp_path, "s")
    fm = {"name": "s", "side_effects": {"writes": ["ok/a.md", "/abs", "~/h"]}}
    findings = run_skill_rules(fm, md)
    assert _paths(findings) == ["side_effects/writes/1", "side_effects/writes/2"]
    assert {f.severity for f in findings} == {"error"}


@pytest.mark.parametrize("bad", ["/abs/out.md", "~/out.md"])
def test_discover_skips_skill_with_absolute_or_home_write(tmp_path, caplog, bad):
    _write_set(tmp_path, "s", f"side_effects:\n  writes:\n    - {bad}\n")
    with caplog.at_level(logging.ERROR):
        skills = discover([tmp_path])
    assert "s" not in skills
    hint = "write the path relative to the host root, without a leading / or ~"
    assert any(
        r.levelno == logging.ERROR and "V17" in r.getMessage() and hint in r.getMessage()
        for r in caplog.records
    )


def test_discover_keeps_skill_with_relative_write(tmp_path):
    _write_set(tmp_path, "s", "side_effects:\n  writes:\n    - out/a.md\n")
    assert "s" in discover([tmp_path])


def _write_set(root: Path, name: str, front: str) -> None:
    d = root / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: d\n{front}---\nbody\n", encoding="utf-8"
    )


def _set_findings(root: Path):
    return run_set_rules(discover([root]))


def test_missing_run_paths_reported_by_location(tmp_path):
    _write_set(
        tmp_path,
        "a",
        "run: [python3, scripts/missing.py]\n"
        "declarations:\n  - name: GO\n    run: [python3, scripts/nope.py]\n"
        "commands:\n  - name: cmd\n    run: [python3, scripts/gone.py]\n",
    )
    found = _set_findings(tmp_path)
    assert {p for _, p in ((s, f.path) for s, f in found)} == {
        "run/1",
        "declarations/0/run/1",
        "commands/0/run/1",
    }
    assert all(s == (tmp_path / "a" / "SKILL.md").resolve() for s, _ in found)


def test_existing_and_absolute_run_paths_not_reported(tmp_path):
    _write_set(
        tmp_path,
        "a",
        "side_effects: {}\nrun: [python3, scripts/here.py, /abs/there.py]\n",
    )
    (tmp_path / "a" / "scripts").mkdir()
    (tmp_path / "a" / "scripts" / "here.py").write_text("x", encoding="utf-8")
    assert _set_findings(tmp_path) == []


def test_unknown_consumes_producer_reported(tmp_path):
    _write_set(
        tmp_path,
        "a",
        "consumes:\n  - producer: b\n  - producer: ghost\n",
    )
    _write_set(tmp_path, "b", "")
    found = _set_findings(tmp_path)
    assert [(s.parent.name, f.path) for s, f in found] == [("a", "consumes/1/producer")]


def test_duplicate_command_name_reported_on_second_skill(tmp_path):
    _write_set(tmp_path, "a", "commands:\n  - name: same\n    run: [echo]\n")
    _write_set(tmp_path, "b", "commands:\n  - name: other\n    run: [echo]\n  - name: same\n    run: [echo]\n")
    found = _set_findings(tmp_path)
    assert [(s.parent.name, f.path) for s, f in found] == [("b", "commands/1/name")]


def test_clean_set_reports_nothing(tmp_path):
    _write_set(tmp_path, "a", "consumes:\n  - producer: b\ncommands:\n  - name: one\n    run: [echo]\n")
    _write_set(tmp_path, "b", "commands:\n  - name: two\n    run: [echo]\n")
    assert _set_findings(tmp_path) == []


def test_turn_context_missing_run_path_reported(tmp_path):
    _write_set(tmp_path, "a", "turn_context:\n  run: [scripts/missing.py]\n")
    found = _set_findings(tmp_path)
    assert [f.path for _, f in found] == ["turn_context/run/0"]


def test_rule_tables_have_hints():
    from mltgnt.skill.rules import SET_RULES, SKILL_RULES

    for rule in SKILL_RULES + SET_RULES:
        assert isinstance(rule.hint, str) and rule.hint, rule.code

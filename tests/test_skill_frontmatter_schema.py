"""Skill frontmatter JSON Schema: examples validate and load."""

from __future__ import annotations

import jsonschema
import pytest
import yaml

from mltgnt.cli.schema import _load_bundled_schema
from mltgnt.skill import discover
from mltgnt.skill.schema import load_schema, validate_frontmatter

SCHEMA = _load_bundled_schema("skill-frontmatter")


def test_schema_is_valid_and_has_examples() -> None:
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    assert isinstance(SCHEMA["examples"], list) and SCHEMA["examples"]


def test_examples_validate() -> None:
    v = jsonschema.Draft202012Validator(SCHEMA)
    for ex in SCHEMA["examples"]:
        v.validate(ex)


def test_examples_have_no_findings() -> None:
    for ex in SCHEMA["examples"]:
        assert not validate_frontmatter(ex)


@pytest.mark.parametrize("idx", range(len(SCHEMA["examples"])))
def test_examples_pass_discover(idx: int, tmp_path) -> None:
    ex = SCHEMA["examples"][idx]
    name = ex.get("name", "example-skill")
    d = tmp_path / "skills" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\n{yaml.safe_dump(ex)}---\nbody\n", encoding="utf-8")
    assert name in discover([tmp_path / "skills"])


def test_load_schema_still_loads() -> None:
    assert load_schema()


def _write_skill(base, name, fm):
    d = base / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\n{yaml.safe_dump(fm)}---\nbody\n", encoding="utf-8")


@pytest.mark.parametrize("idx", range(len(SCHEMA["examples"])))
def test_examples_pass_load(idx: int, tmp_path) -> None:
    from mltgnt.skill import load

    ex = SCHEMA["examples"][idx]
    name = ex.get("name", "example-skill")
    _write_skill(tmp_path / "skills", name, ex)
    metas = discover([tmp_path / "skills"])
    assert load(metas[name]).meta.name == name


def test_build_meta_keys_match_schema_properties() -> None:
    import ast
    import inspect
    import textwrap

    from mltgnt.skill.loader import build_meta

    tree = ast.parse(textwrap.dedent(inspect.getsource(build_meta)))
    read: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "fm"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            read.add(node.args[0].value)
        elif (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
            and any(isinstance(op, ast.In) for op in node.ops)
            and any(isinstance(c, ast.Name) and c.id == "fm" for c in node.comparators)
        ):
            read.add(node.left.value)
    unread = {"extensions"}
    assert read == set(load_schema()["properties"]) - unread


def test_unknown_key_hint_suggests_closest_key() -> None:
    findings = validate_frontmatter({"description": "d", "trigers": ["x"]})
    hints = [f.hint for f in findings if "trigers" in f.message]
    assert hints and hints[0].startswith("did you mean 'triggers'?")


def test_declaration_item_keys_match_schema_properties() -> None:
    import ast
    import inspect
    import textwrap

    from mltgnt.skill.declarations import parse_declaration_item

    tree = ast.parse(textwrap.dedent(inspect.getsource(parse_declaration_item)))
    read: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "item"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            read.add(node.args[0].value)
        elif (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
            and any(isinstance(op, ast.In) for op in node.ops)
            and any(isinstance(c, ast.Name) and c.id == "item" for c in node.comparators)
        ):
            read.add(node.left.value)
    assert read == set(load_schema()["properties"]["declarations"]["items"]["properties"])


def _decl_findings(decl: dict) -> list:
    return validate_frontmatter({"description": "d", "declarations": [decl]})


def test_schema_continue_turn_needs_approval() -> None:
    ok = {"name": "X", "run": ["h"], "approval": True, "continue_turn": True}
    assert not _decl_findings(ok)
    assert _decl_findings({"name": "X", "run": ["h"], "continue_turn": True})
    assert _decl_findings({**ok, "continue_turn": "yes"})

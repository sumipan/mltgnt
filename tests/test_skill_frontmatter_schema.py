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

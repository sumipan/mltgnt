"""Persona frontmatter JSON Schema: key parity, examples, and CLI output."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema
import pytest
import yaml

from mltgnt.cli.main import main
from mltgnt.cli.schema import _load_bundled_schema
from mltgnt.persona.schema import (
    _KNOWN_OPS_KEYS,
    _KNOWN_OPS_SLACK_KEYS,
    _KNOWN_PERSONA_KEYS,
    _KNOWN_TOP_KEYS,
    parse_fm,
)

NAME = "persona-frontmatter"
SCHEMA = _load_bundled_schema(NAME)
SCHEMA_FILE = Path(__file__).resolve().parents[1] / "src/mltgnt/schemas" / f"{NAME}.schema.json"


def _validator() -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(SCHEMA)


def _parse(meta: dict, tmp_path: Path, stem: str = "guide"):
    path = tmp_path / f"{stem}.md"
    path.write_text(f"---\n{yaml.safe_dump(meta)}---\n", encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(text.split("---\n")[1])
    return parse_fm(loaded, file_stem=stem)


def test_key_parity() -> None:
    assert set(SCHEMA["properties"]) == set(_KNOWN_TOP_KEYS)
    assert set(SCHEMA["$defs"]["persona"]["properties"]) == set(_KNOWN_PERSONA_KEYS)
    assert set(SCHEMA["$defs"]["ops"]["properties"]) == set(_KNOWN_OPS_KEYS)
    assert set(SCHEMA["$defs"]["ops_slack"]["properties"]) == set(_KNOWN_OPS_SLACK_KEYS)


def test_closed_objects_and_examples() -> None:
    assert SCHEMA["additionalProperties"] is False
    for name in ("persona", "ops", "ops_slack"):
        assert SCHEMA["$defs"][name]["additionalProperties"] is False
    assert SCHEMA["$defs"]["ops"]["properties"]["phrases"].get("additionalProperties") is not False
    assert isinstance(SCHEMA["examples"], list) and SCHEMA["examples"]


def test_schema_is_valid_and_examples_validate() -> None:
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    for example in SCHEMA["examples"]:
        _validator().validate(example)


def test_examples_have_no_unknown_keys(tmp_path: Path) -> None:
    for i, example in enumerate(SCHEMA["examples"]):
        assert _parse(example, tmp_path, f"p{i}").unknown_keys == []


def test_unknown_key_rejected(tmp_path: Path) -> None:
    base = SCHEMA["examples"][0]
    cases = [
        ((), "bogus", "bogus"),
        (("persona",), "bogus", "persona.bogus"),
        (("ops",), "bogus", "ops.bogus"),
        (("ops", "slack"), "bogus", "ops.slack.bogus"),
    ]
    for path, key, reported in cases:
        bad = copy.deepcopy(base)
        node = bad
        for part in path:
            node = node[part]
        node[key] = 1
        assert not _validator().is_valid(bad)
        assert reported in _parse(bad, tmp_path).unknown_keys

    ok = copy.deepcopy(base)
    ok["ops"]["phrases"]["anything"] = {"x": 1}
    assert _validator().is_valid(ok)


def test_cli_show_persona_frontmatter(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["schema", "show", NAME])
    assert info.value.code == 0
    out = capsys.readouterr().out
    assert json.loads(out) == json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))

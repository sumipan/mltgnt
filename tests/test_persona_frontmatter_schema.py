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
    _FM_FIELD_TYPES,
    _KNOWN_TOP_KEYS,
    parse_fm,
)
from mltgnt.persona import PersonaValidationError, load_persona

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


# ---------------------------------------------------------------------------
# Loader vs schema: every value replaced one at a time
# ---------------------------------------------------------------------------

_VARIANTS = [None, "", "word", 7, True, ["x"], {"k": "v"}]


def _walk(node, path=()):
    """Yield the path of every value (and list item), skipping inside ops.phrases."""
    yield path
    if path == ("ops", "phrases"):
        return
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _walk(v, (*path, k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, (*path, i))


def _dotted(path) -> str:
    out = ""
    for part in path:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else part)
    return out


def _set(doc, path, value):
    node = doc
    for part in path[:-1]:
        node = node[part]
    node[path[-1]] = value


def test_loader_rejects_what_schema_rejects(tmp_path: Path) -> None:
    base = SCHEMA["examples"][0]
    checked = 0
    for path in _walk(base):
        if not path:
            continue
        for variant in _VARIANTS:
            doc = copy.deepcopy(base)
            _set(doc, path, copy.deepcopy(variant))
            if _validator().is_valid(doc):
                continue
            checked += 1
            (tmp_path / "guide.md").write_text(f"---\n{yaml.safe_dump(doc)}---\n", encoding="utf-8")
            with pytest.raises(PersonaValidationError) as info:
                load_persona("guide", persona_dir=tmp_path)
            assert info.value.code in {"PERSONA_INVALID", "PERSONA_UNKNOWN_KEY"}
            assert info.value.hint
            assert _dotted(path) in str(info.value), (path, variant, str(info.value))
    assert checked > 60


def test_examples_still_load(tmp_path: Path) -> None:
    for i, example in enumerate(SCHEMA["examples"]):
        (tmp_path / f"p{i}.md").write_text(f"---\n{yaml.safe_dump(example)}---\n", encoding="utf-8")
        load_persona(f"p{i}", persona_dir=tmp_path)


def test_non_string_key_is_unknown_key(tmp_path: Path) -> None:
    (tmp_path / "guide.md").write_text("---\npersona:\n  name: guide\n1: x\n---\n", encoding="utf-8")
    with pytest.raises(PersonaValidationError) as info:
        load_persona("guide", persona_dir=tmp_path)
    assert info.value.code == "PERSONA_UNKNOWN_KEY"
    assert "1" in str(info.value)


_KIND_TO_SCHEMA = {"str": "string", "str_list": "array", "mapping": "object"}


def _schema_paths() -> dict[str, str]:
    out: dict[str, str] = {}

    def visit(prefix: str, node: dict) -> None:
        if "$ref" in node:
            node = SCHEMA["$defs"][node["$ref"].rsplit("/", 1)[1]]
        for key, sub in node.get("properties", {}).items():
            resolved = SCHEMA["$defs"][sub["$ref"].rsplit("/", 1)[1]] if "$ref" in sub else sub
            path = f"{prefix}.{key}" if prefix else key
            out[path] = resolved["type"]
            visit(path, resolved)

    visit("", SCHEMA)
    return out


def test_type_table_parity() -> None:
    schema_paths = _schema_paths()
    assert set(_FM_FIELD_TYPES) == set(schema_paths)
    for path, (kind, _example) in _FM_FIELD_TYPES.items():
        assert _KIND_TO_SCHEMA[kind] == schema_paths[path], path

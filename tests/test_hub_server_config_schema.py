"""Hub server config JSON Schema: key parity, examples, and CLI output."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema
import pytest
import yaml

from mltgnt.cli.main import main
from mltgnt.cli.schema import _load_bundled_schema
from mltgnt.exceptions import ConfigError
from mltgnt.media.hub.server import (
    _GUARD_KEYS,
    _ROOM_MAPPING_KEYS,
    _SERVER_CONFIG_KEYS,
    load_server_config,
)
from mltgnt.skill.schema import load_schema

NAME = "hub-server-config"
SCHEMA = _load_bundled_schema(NAME)
SCHEMA_FILE = Path(__file__).resolve().parents[1] / "src/mltgnt/schemas" / f"{NAME}.schema.json"


def test_key_parity() -> None:
    assert set(SCHEMA["properties"]) == set(_SERVER_CONFIG_KEYS)
    assert set(SCHEMA["$defs"]["room_mapping"]["properties"]) == set(_ROOM_MAPPING_KEYS)
    assert set(SCHEMA["$defs"]["guard"]["properties"]) == set(_GUARD_KEYS)


def test_closed_objects_and_examples() -> None:
    assert SCHEMA["additionalProperties"] is False
    assert SCHEMA["$defs"]["room_mapping"]["additionalProperties"] is False
    assert SCHEMA["$defs"]["guard"]["additionalProperties"] is False
    assert isinstance(SCHEMA["examples"], list) and SCHEMA["examples"]


def test_schema_is_valid_and_examples_validate() -> None:
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    for example in SCHEMA["examples"]:
        jsonschema.Draft202012Validator(SCHEMA).validate(example)


def _room_names(rooms: list) -> list[str]:
    return [r if isinstance(r, str) else r["name"] for r in rooms]


def test_examples_load(tmp_path: Path) -> None:
    for example in SCHEMA["examples"]:
        path = tmp_path / "hub.yaml"
        path.write_text(yaml.safe_dump(example), encoding="utf-8")
        env = {var: "secret" for var in example["token_env"].values()}
        config = load_server_config(path, environ=env)
        assert list(config.rooms) == _room_names(example["rooms"])


def test_unknown_key_rejected(tmp_path: Path) -> None:
    bad = copy.deepcopy(SCHEMA["examples"][0])
    bad["bogus"] = 1
    assert not jsonschema.Draft202012Validator(SCHEMA).is_valid(bad)
    path = tmp_path / "hub.yaml"
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    env = {var: "secret" for var in bad["token_env"].values()}
    with pytest.raises(ConfigError) as info:
        load_server_config(path, environ=env)
    assert info.value.code == "HUB_UNKNOWN_KEY"


def test_cli_show_hub_server_config(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["schema", "show", NAME])
    assert info.value.code == 0
    out = capsys.readouterr().out
    assert json.loads(out) == json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))


def test_cli_show_skill_frontmatter(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["schema", "show", "skill-frontmatter"])
    assert info.value.code == 0
    expected = json.dumps(load_schema(), indent=2, ensure_ascii=False) + "\n"
    assert capsys.readouterr().out == expected

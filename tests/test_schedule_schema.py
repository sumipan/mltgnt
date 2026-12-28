"""Schedule JSON Schema: key parity, enums, examples, and CLI output."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema
import pytest
import yaml

from mltgnt.cli.main import main
from mltgnt.cli.schema import _load_bundled_schema
from mltgnt.exceptions import ScheduleConfigError
from mltgnt.scheduler.loader import load_schedule_jobs
from mltgnt.scheduler.models import DAY_NAMES, SCHEDULE_ACTIONS, _JOB_KEYS, _SCHEDULE_TOP_KEYS, ScheduleJob

NAME = "schedule"
SCHEMA = _load_bundled_schema(NAME)
SCHEMA_FILE = Path(__file__).resolve().parents[1] / "src/mltgnt/schemas" / f"{NAME}.schema.json"
JOB = SCHEMA["$defs"]["job"]


def _validator() -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(SCHEMA)


def _write(doc: dict, tmp_path: Path, name: str = "schedule.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


def test_key_parity() -> None:
    assert set(SCHEMA["properties"]) == set(_SCHEDULE_TOP_KEYS)
    assert set(JOB["properties"]) == set(_JOB_KEYS)


def test_closed_objects() -> None:
    assert SCHEMA["additionalProperties"] is False
    assert JOB["additionalProperties"] is False
    args = JOB["properties"]["action_args"]
    assert args["type"] == "object"
    assert args.get("additionalProperties") is not False
    assert "properties" not in args


def test_enums_match_loader() -> None:
    props = JOB["properties"]
    assert props["mode"]["enum"] == ["scheduled", "fuzzy_window", "interval", "chained"]
    assert props["action"]["enum"] == list(SCHEDULE_ACTIONS)
    assert props["notify"]["enum"] == ["silent", "post"]
    assert props["fuzzy_method"]["enum"] == ["hash", "random"]
    assert props["on_window_missed"]["enum"] == ["notify", "silent", "mark_done"]
    assert SCHEMA["$defs"]["day_name"]["enum"] == list(DAY_NAMES)


def test_schema_is_valid_and_examples_validate() -> None:
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    for example in SCHEMA["examples"]:
        _validator().validate(example)
    assert {e["jobs"][0]["mode"] for e in SCHEMA["examples"]} == set(
        JOB["properties"]["mode"]["enum"]
    )


def test_examples_load(tmp_path: Path) -> None:
    for i, example in enumerate(SCHEMA["examples"]):
        path = _write(example, tmp_path, f"s{i}.yaml")
        assert len(load_schedule_jobs(path, default_timezone="UTC")) == 1
        ScheduleJob.from_dict(example["jobs"][0], default_timezone="UTC")


def test_unknown_key_rejected(tmp_path: Path) -> None:
    base = SCHEMA["examples"][0]

    top = copy.deepcopy(base)
    top["bogus"] = 1
    job = copy.deepcopy(base)
    job["jobs"][0]["bogus"] = 1
    for i, bad in enumerate((top, job)):
        assert not _validator().is_valid(bad)
        with pytest.raises(ScheduleConfigError) as info:
            load_schedule_jobs(_write(bad, tmp_path, f"b{i}.yaml"), default_timezone="UTC")
        assert info.value.code == "SCHEDULE_UNKNOWN_KEY"

    ok = copy.deepcopy(base)
    ok["jobs"][0]["action_args"] = {"anything": {"x": 1}}
    assert _validator().is_valid(ok)


def test_unknown_action_rejected() -> None:
    bad = copy.deepcopy(SCHEMA["examples"][0])
    bad["jobs"][0]["action"] = "health_check"
    assert not _validator().is_valid(bad)


def test_cli_show_schedule(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["schema", "show", NAME])
    assert info.value.code == 0
    out = capsys.readouterr().out
    assert json.loads(out) == json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))

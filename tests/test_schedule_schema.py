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
from mltgnt.scheduler.models import DAY_NAMES, SCHEDULE_ACTIONS, _JOB_KEY_TYPES, _JOB_KEYS, _SCHEDULE_TOP_KEYS, ScheduleJob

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
        loaded = load_schedule_jobs(path, default_timezone="UTC")
        assert len(loaded) == len(example["jobs"])
        for entry in example["jobs"]:
            ScheduleJob.from_dict(entry, default_timezone="UTC")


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


# ---------------------------------------------------------------------------
# Loader vs schema: every value replaced one at a time
# ---------------------------------------------------------------------------

_VARIANTS = [None, "", "word", 7, True, ["x"], {"k": "v"}]

BASE_SCHEDULE = {
    "jobs": [
        {
            "id": "morning", "mode": "scheduled", "action": "skill", "notify": "post",
            "notify_silent": False, "daily_thread": "news", "timezone": "UTC",
            "enabled": True, "action_args": {"skill": "x"}, "every_day_at": "09:00",
            "space": "general", "timeout_seconds": 300, "memory": True, "persona": "guide",
            "every_week_on": ["monday", "friday"],
        },
        {
            "id": "lunch", "mode": "fuzzy_window", "action": "noop",
            "window_start": "11:00", "window_end": "13:00", "fuzzy_method": "hash",
            "on_window_missed": "silent", "every_week_on": "monday",
        },
        {"id": "poll", "mode": "interval", "action": "noop", "interval_minutes": 30},
        {
            "id": "after", "mode": "chained", "action": "noop", "depends_on": ["morning"],
            "on_chain_failure": "silent", "chain_every_run": True,
        },
    ]
}


def _walk(node, path=()):
    yield path
    if path and path[-1] == "action_args":
        return
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _walk(v, (*path, k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, (*path, i))


def test_base_schedule_uses_every_key(tmp_path: Path) -> None:
    assert _validator().is_valid(BASE_SCHEDULE)
    used = {k for job in BASE_SCHEDULE["jobs"] for k in job}
    assert used == set(_JOB_KEYS)
    assert len(load_schedule_jobs(_write(BASE_SCHEDULE, tmp_path), default_timezone="UTC")) == 4


def test_loader_rejects_what_schema_rejects(tmp_path: Path) -> None:
    checked = 0
    for path in _walk(BASE_SCHEDULE):
        if not path or len(path) == 2:  # skip the root and whole job entries
            continue
        for variant in _VARIANTS:
            doc = copy.deepcopy(BASE_SCHEDULE)
            node = doc
            for part in path[:-1]:
                node = node[part]
            node[path[-1]] = copy.deepcopy(variant)
            if _validator().is_valid(doc):
                continue
            checked += 1
            # the name the message must contain: the job key, or "jobs"
            needle = path[2] if len(path) >= 3 else "jobs"
            with pytest.raises(ScheduleConfigError) as info:
                load_schedule_jobs(_write(doc, tmp_path), default_timezone="UTC")
            assert info.value.code
            assert info.value.hint
            assert needle in str(info.value), (path, variant, str(info.value))
    assert checked > 150


def test_empty_jobs_and_missing_jobs_load(tmp_path: Path) -> None:
    assert load_schedule_jobs(_write({"jobs": []}, tmp_path), default_timezone="UTC") == []
    assert load_schedule_jobs(_write({}, tmp_path, "b.yaml"), default_timezone="UTC") == []


_KIND_TO_SCHEMA = {
    "str": "string", "bool": "boolean", "int": "integer",
    "mapping": "object", "str_list": "array",
}


def test_job_type_table_parity() -> None:
    assert set(_JOB_KEY_TYPES) == set(_JOB_KEYS)
    for key, (kind, _example) in _JOB_KEY_TYPES.items():
        prop = JOB["properties"][key]
        if kind == "day_or_days":
            assert {"string", "array"} == {
                "string" if "$ref" in alt else alt["type"] for alt in prop["oneOf"]
            }
        else:
            assert _KIND_TO_SCHEMA[kind] == prop["type"], key

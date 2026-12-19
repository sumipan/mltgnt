"""Skill frontmatter JSON Schema validation (Issue #10132)."""

from __future__ import annotations

import copy
import datetime

import pytest
from jsonschema import Draft202012Validator

from mltgnt.exceptions import ConfigError
from mltgnt.skill.schema import (
    Finding,
    _validate_schema_definition,
    load_schema,
    validate_frontmatter,
)


def _paths(findings: list[Finding]) -> set[str]:
    return {f.path for f in findings}


def _jsonschema_paths(fm: dict) -> set[str]:
    validator = Draft202012Validator(load_schema())
    return {"/".join(str(p) for p in err.absolute_path) for err in validator.iter_errors(fm)}


def test_minimal_description_passes() -> None:
    """Issue #10132 AC1."""
    assert validate_frontmatter({"description": "x"}) == []


def test_missing_required_description_at_root() -> None:
    """Issue #10132 AC2."""
    findings = validate_frontmatter({})
    assert len(findings) == 1
    f = findings[0]
    assert f.code == "SCHEMA"
    assert f.severity == "error"
    assert f.path == ""
    assert "description" in f.message


def test_unknown_top_level_key_is_error_with_extensions_hint() -> None:
    """Issue #10468 AC1."""
    findings = validate_frontmatter({"description": "x", "foo": 1})
    assert len(findings) == 1
    f = findings[0]
    assert f.code == "SCHEMA"
    assert f.severity == "error"
    assert f.path == ""
    assert "foo" in f.message
    assert f.hint is not None and "extensions" in f.hint


def test_unknown_artifact_item_key_is_error() -> None:
    """Issue #10468 AC2."""
    findings = validate_frontmatter(
        {"description": "x", "produces": {"artifacts": [{"path": "out.md", "foo": 1}]}}
    )
    assert len(findings) == 1
    f = findings[0]
    assert f.severity == "error"
    assert f.path == "produces/artifacts/0"


def test_skill_io_v1_requires_produces() -> None:
    """Issue #10132 AC4."""
    findings = validate_frontmatter({"description": "x", "skill_io": "v1"})
    assert len(findings) == 1
    f = findings[0]
    assert f.severity == "error"
    assert f.path == ""
    assert "produces" in f.message


def test_status_marker_pattern_violation_path() -> None:
    """Issue #10132 AC5."""
    findings = validate_frontmatter({"description": "x", "produces": {"status_markers": ["accepted"]}})
    assert len(findings) == 1
    f = findings[0]
    assert f.severity == "error"
    assert f.path == "produces/status_markers/0"


def test_declaration_name_must_not_be_pipeline_status() -> None:
    """Issue #10132 AC6."""
    findings = validate_frontmatter({"description": "x", "declarations": [{"name": "PIPELINE_STATUS"}]})
    assert len(findings) == 1
    f = findings[0]
    assert f.severity == "error"
    assert f.path == "declarations/0/name"


def test_declaration_approval_true_requires_run() -> None:
    """Issue #10132 AC7."""
    bare = validate_frontmatter({"description": "x", "declarations": [{"name": "DO", "approval": True}]})
    assert len(bare) == 1
    assert bare[0].path == "declarations/0"
    assert (
        validate_frontmatter(
            {
                "description": "x",
                "declarations": [{"name": "DO", "approval": True, "run": ["a"]}],
            }
        )
        == []
    )


def test_env_passthrough_requires_run() -> None:
    """Issue #10359 AC7."""
    assert (
        validate_frontmatter(
            {
                "description": "x",
                "run": ["true"],
                "env_passthrough": ["EXAMPLE_TOKEN"],
            }
        )
        == []
    )
    fm = {
        "description": "x",
        "env_passthrough": ["EXAMPLE_TOKEN"],
    }
    assert len(validate_frontmatter(fm)) >= 1


def test_bin_schema_accepts_names_and_rejects_paths() -> None:
    """Issue #10333 AC1."""
    assert validate_frontmatter({"description": "x", "bin": ["pandoc"]}) == []
    bad_cases = [
        {"description": "x", "bin": "pandoc"},
        {"description": "x", "bin": ["/usr/bin/pandoc"]},
        {"description": "x", "bin": [""]},
        {"description": "x", "bin": ["pandoc", "pandoc"]},
    ]
    for fm in bad_cases:
        findings = validate_frontmatter(fm)
        assert len(findings) >= 1
        assert all(f.code == "SCHEMA" and f.severity == "error" for f in findings)


def test_schema_show_lists_bin_and_env_passthrough_check(capsys) -> None:
    """Issue #10333 AC2."""
    from mltgnt.cli.main import main

    with pytest.raises(SystemExit) as exc:
        main(["schema", "show", "skill-frontmatter"])
    assert exc.value.code == 0
    import json

    out = json.loads(capsys.readouterr().out)
    assert "bin" in out["properties"]
    for key in ("bin", "env_passthrough"):
        desc = out["properties"][key]["description"].lower()
        assert "checked before" in desc


def test_command_name_pattern_violation_path() -> None:
    """Issue #10132 AC8."""
    findings = validate_frontmatter(
        {
            "description": "x",
            "commands": [{"name": "Chat_Log", "run": ["python3", "scripts/x.py"]}],
        }
    )
    assert len(findings) == 1
    f = findings[0]
    assert f.severity == "error"
    assert f.path == "commands/0/name"


_AC9_CASES = [
    {"description": "x"},
    {},
    {"description": "x", "side_effect": {}},
    {"description": "x", "skill_io": "v1"},
    {"description": "x", "produces": {"status_markers": ["accepted"]}},
    {"description": "x", "declarations": [{"name": "PIPELINE_STATUS"}]},
    {"description": "x", "declarations": [{"name": "DO", "approval": True}]},
    {
        "description": "x",
        "commands": [{"name": "Chat_Log", "run": ["python3", "scripts/x.py"]}],
    },
    {
        "description": "x",
        "declarations": [{"name": "DO", "approval": True, "run": ["a"]}],
    },
]


@pytest.mark.parametrize("fm", _AC9_CASES)
def test_paths_match_jsonschema_reference(fm: dict) -> None:
    """Issue #10132 AC9."""
    assert _paths(validate_frontmatter(fm)) == _jsonschema_paths(fm)


def test_unsupported_schema_keyword_raises_config_error() -> None:
    """Issue #10132 AC12."""
    schema = copy.deepcopy(load_schema())
    schema["properties"]["description"]["maxLength"] = 3
    with pytest.raises(ConfigError, match="maxLength"):
        _validate_schema_definition(schema)
    load_schema()  # bundled schema still loads


def test_unsupported_schema_type_raises_config_error() -> None:
    """Issue #10132 design 3: unsupported type names are rejected, not ignored."""
    schema = copy.deepcopy(load_schema())
    schema["properties"]["name"]["type"] = "integer"
    with pytest.raises(ConfigError, match="integer"):
        _validate_schema_definition(schema)


@pytest.mark.parametrize(
    "fm",
    [
        {"description": "x", "declarations": [{"name": "DO", "approval": 1}]},
        {"description": "x", "requires": [datetime.date(2026, 1, 1), datetime.date(2026, 1, 1)]},
    ],
)
def test_strict_equality_matches_jsonschema_reference(fm: dict) -> None:
    """const/enum/uniqueItems use JSON equality (1 is not true) and do not crash on YAML dates."""
    assert _paths(validate_frontmatter(fm)) == _jsonschema_paths(fm)


def test_extensions_with_valid_name_passes() -> None:
    """Issue #10464 AC1."""
    assert validate_frontmatter(
        {"description": "x", "extensions": {"example-hook": {"any": "value"}}}
    ) == []


def test_extensions_bad_name_is_error_matching_jsonschema() -> None:
    """Issue #10464 AC2."""
    fm = {"description": "x", "extensions": {"Bad Name": 1}}
    findings = validate_frontmatter(fm)
    assert len(findings) == 1
    f = findings[0]
    assert f.code == "SCHEMA"
    assert f.severity == "error"
    assert f.path == "extensions"
    assert _paths(findings) == _jsonschema_paths(fm)


def test_artifact_description_passes() -> None:
    """Issue #10464 AC3."""
    assert (
        validate_frontmatter(
            {
                "description": "x",
                "produces": {"artifacts": [{"path": "out.md", "description": "Report"}]},
            }
        )
        == []
    )


def test_artifact_empty_description_is_error() -> None:
    """Issue #10464 AC4."""
    findings = validate_frontmatter(
        {
            "description": "x",
            "produces": {"artifacts": [{"path": "out.md", "description": ""}]},
        }
    )
    assert len(findings) == 1
    f = findings[0]
    assert f.severity == "error"
    assert f.path == "produces/artifacts/0/description"


def test_extensions_contents_not_checked() -> None:
    """Issue #10468 AC5."""
    assert (
        validate_frontmatter(
            {"description": "x", "extensions": {"host-a": {"anything": 1}}}
        )
        == []
    )

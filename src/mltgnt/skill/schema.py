"""JSON Schema validation for SKILL.md frontmatter (Issue #10132)."""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any

from mltgnt.exceptions import ConfigError

_SUPPORTED_TYPES = frozenset({"object", "array", "string", "boolean", "null"})
_SCHEMA_ANNOTATIONS = frozenset({"$schema", "$id", "title", "description", "default", "examples"})
_SCHEMA_KEYWORDS = frozenset(
    {
        "type",
        "required",
        "properties",
        "additionalProperties",
        "enum",
        "const",
        "pattern",
        "minLength",
        "minItems",
        "uniqueItems",
        "items",
        "not",
        "allOf",
        "if",
        "then",
        "propertyNames",
        "$ref",
    }
)


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str
    path: str
    message: str
    hint: str | None


def _path_str(parts: list[str | int]) -> str:
    return "/".join(str(p) for p in parts)


def _check_schema_keyword(key: str, value: object) -> None:
    if key in _SCHEMA_ANNOTATIONS:
        return
    if key not in _SCHEMA_KEYWORDS:
        raise ConfigError(f"unsupported schema keyword: {key}")
    if key == "$ref" and (not isinstance(value, str) or not value.startswith("#/$defs/")):
        raise ConfigError(f"unsupported $ref form: {value!r}")
    if key == "type":
        names = value if isinstance(value, list) else [value]
        for name in names:
            if name not in _SUPPORTED_TYPES:
                raise ConfigError(f"unsupported schema type: {name!r}")
    if key == "additionalProperties" and value is not False:
        raise ConfigError(f"unsupported additionalProperties form: {value!r} (only false)")


def _validate_schema_definition(node: object, *, in_property_map: bool = False) -> None:
    if isinstance(node, dict):
        if in_property_map:
            for sub in node.values():
                _validate_schema_definition(sub, in_property_map=False)
            return
        for key, val in node.items():
            if key == "$defs":
                if isinstance(val, dict):
                    _validate_schema_definition(val, in_property_map=True)
                continue
            _check_schema_keyword(key, val)
            if key == "properties" and isinstance(val, dict):
                _validate_schema_definition(val, in_property_map=True)
            elif key == "allOf" and isinstance(val, list):
                for sub in val:
                    _validate_schema_definition(sub, in_property_map=False)
            elif key in ("items", "not", "if", "then", "propertyNames") and isinstance(val, dict):
                _validate_schema_definition(val, in_property_map=False)
    elif isinstance(node, list):
        for item in node:
            _validate_schema_definition(item, in_property_map=False)


@cache
def load_schema() -> dict[str, Any]:
    """Load bundled skill frontmatter JSON Schema; validate supported keywords once."""
    raw = files("mltgnt.schemas").joinpath("skill-frontmatter.schema.json").read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(raw)
    _validate_schema_definition(data)
    return data


def validate_frontmatter(fm: dict[str, Any]) -> list[Finding]:
    """Validate frontmatter dict against the bundled schema; return findings in discovery order."""
    root = load_schema()
    findings: list[Finding] = []
    _validate_value(fm, root, root, [], findings)
    return findings


def _resolve_schema(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    ref = schema.get("$ref")
    if ref is None:
        return schema
    if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
        raise ConfigError(f"unsupported $ref form: {ref!r}")
    name = ref[len("#/$defs/") :]
    defs = root.get("$defs")
    if not isinstance(defs, dict) or name not in defs:
        raise ConfigError(f"unknown $ref target: {ref}")
    resolved = defs[name]
    if not isinstance(resolved, dict):
        raise ConfigError(f"invalid $ref target: {ref}")
    return resolved


def _value_type_ok(value: object, type_name: str) -> bool:
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "boolean":
        return type(value) is bool
    if type_name == "null":
        return value is None
    return False


def _matches_type(value: object, schema_type: object) -> bool:
    if isinstance(schema_type, str):
        return _value_type_ok(value, schema_type)
    if isinstance(schema_type, list):
        return any(_value_type_ok(value, t) for t in schema_type)
    return False


def _validate_value(
    value: object,
    schema: dict[str, Any],
    root: dict[str, Any],
    path: list[str | int],
    findings: list[Finding],
) -> None:
    schema = _resolve_schema(schema, root)

    if "allOf" in schema:
        subschemas = schema["allOf"]
        if isinstance(subschemas, list):
            for sub in subschemas:
                if isinstance(sub, dict):
                    _validate_value(value, sub, root, path, findings)

    if_schema = schema.get("if")
    if isinstance(if_schema, dict) and _instance_valid(value, if_schema, root):
        then_schema = schema.get("then")
        if isinstance(then_schema, dict):
            _validate_value(value, then_schema, root, path, findings)

    if "type" in schema and not _matches_type(value, schema["type"]):
        findings.append(
            Finding(
                code="SCHEMA",
                severity="error",
                path=_path_str(path),
                message=f"value at {_path_str(path) or 'root'} is not of type {schema['type']!r}",
                hint=None,
            )
        )
        return

    if "enum" in schema:
        enum_vals = schema["enum"]
        if isinstance(enum_vals, list) and not any(_json_equal(value, v) for v in enum_vals):
            findings.append(
                Finding(
                    code="SCHEMA",
                    severity="error",
                    path=_path_str(path),
                    message=f"{value!r} is not one of enum values",
                    hint=", ".join(repr(v) for v in enum_vals),
                )
            )

    if "const" in schema and not _json_equal(value, schema["const"]):
        findings.append(
            Finding(
                code="SCHEMA",
                severity="error",
                path=_path_str(path),
                message=f"{value!r} is not equal to const {schema['const']!r}",
                hint=None,
            )
        )

    if "not" in schema:
        inner = schema["not"]
        if isinstance(inner, dict) and _instance_valid(value, inner, root):
            findings.append(
                Finding(
                    code="SCHEMA",
                    severity="error",
                    path=_path_str(path),
                    message=f"{value!r} should not be valid under {inner!r}",
                    hint=None,
                )
            )

    if isinstance(value, dict):
        _validate_object(value, schema, root, path, findings)
    elif isinstance(value, str):
        _validate_string(value, schema, path, findings)
    elif isinstance(value, list):
        _validate_array(value, schema, root, path, findings)


def _unknown_key_findings(
    value: dict[str, Any],
    properties: dict[str, Any],
    path: list[str | int],
) -> list[Finding]:
    allowed = sorted(properties.keys())
    findings: list[Finding] = []
    for key in value:
        if key in properties:
            continue
        key_label = str(key) if not isinstance(key, str) else key
        parts: list[str] = []
        matches = difflib.get_close_matches(key_label, allowed, n=1)
        if matches:
            parts.append(f"did you mean '{matches[0]}'?")
        parts.append(f"allowed keys: {', '.join(allowed)}")
        parts.append("host-specific data goes under top-level 'extensions'")
        findings.append(
            Finding(
                code="SCHEMA",
                severity="error",
                path=_path_str(path),
                message=f"Additional property {key_label!r} is not allowed",
                hint="; ".join(parts),
            )
        )
    return findings


def unknown_top_level_keys(fm: dict[str, Any]) -> list[Finding]:
    """Return SCHEMA findings for top-level keys not in the schema (no other checks)."""
    properties = load_schema().get("properties")
    if not isinstance(properties, dict):
        properties = {}
    return _unknown_key_findings(fm, properties, [])


def _validate_object(
    value: dict[str, Any],
    schema: dict[str, Any],
    root: dict[str, Any],
    path: list[str | int],
    findings: list[Finding],
) -> None:
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        properties = {}

    for key, prop_schema in properties.items():
        if key in value and isinstance(prop_schema, dict):
            _validate_value(value[key], prop_schema, root, [*path, key], findings)

    names_schema = schema.get("propertyNames")
    if isinstance(names_schema, dict):
        for key in value:
            _validate_value(key, names_schema, root, path, findings)

    additional = schema.get("additionalProperties", True)
    if additional is False:
        findings.extend(_unknown_key_findings(value, properties, path))

    required = schema.get("required")
    if isinstance(required, list):
        for key in required:
            if key not in value:
                findings.append(
                    Finding(
                        code="SCHEMA",
                        severity="error",
                        path=_path_str(path),
                        message=f"'{key}' is a required property",
                        hint=None,
                    )
                )


def _validate_string(value: str, schema: dict[str, Any], path: list[str | int], findings: list[Finding]) -> None:
    min_length = schema.get("minLength")
    if isinstance(min_length, int) and len(value) < min_length:
        findings.append(
            Finding(
                code="SCHEMA",
                severity="error",
                path=_path_str(path),
                message=f"string at {_path_str(path)} is shorter than minLength {min_length}",
                hint=None,
            )
        )

    pattern = schema.get("pattern")
    if isinstance(pattern, str) and re.search(pattern, value) is None:
        findings.append(
            Finding(
                code="SCHEMA",
                severity="error",
                path=_path_str(path),
                message=f"{value!r} does not match pattern {pattern!r}",
                hint=None,
            )
        )


def _validate_array(
    value: list[Any],
    schema: dict[str, Any],
    root: dict[str, Any],
    path: list[str | int],
    findings: list[Finding],
) -> None:
    min_items = schema.get("minItems")
    if isinstance(min_items, int) and len(value) < min_items:
        findings.append(
            Finding(
                code="SCHEMA",
                severity="error",
                path=_path_str(path),
                message=f"array at {_path_str(path)} has fewer than minItems {min_items}",
                hint=None,
            )
        )

    if schema.get("uniqueItems") is True:
        seen: list[Any] = []
        for item in value:
            if any(_json_equal(item, prev) for prev in seen):
                findings.append(
                    Finding(
                        code="SCHEMA",
                        severity="error",
                        path=_path_str(path),
                        message="array items are not unique",
                        hint=None,
                    )
                )
                break
            seen.append(item)

    item_schema = schema.get("items")
    if isinstance(item_schema, dict):
        for index, item in enumerate(value):
            _validate_value(item, item_schema, root, [*path, index], findings)


def _json_equal(a: object, b: object) -> bool:
    """JSON Schema equality: bool is distinct from numbers; works for non-JSON values (e.g. YAML dates)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    try:
        return bool(a == b)
    except Exception:
        return False


def _instance_valid(value: object, schema: dict[str, Any], root: dict[str, Any]) -> bool:
    scratch: list[Finding] = []
    _validate_value(value, schema, root, [], scratch)
    return len(scratch) == 0

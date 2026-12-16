"""mltgnt schema show CLI (Issue #10132)."""

from __future__ import annotations

import json
from importlib.resources import files

import pytest

from mltgnt.cli.main import main


def test_schema_show_skill_frontmatter_matches_bundled_file(capsys) -> None:
    """Issue #10132 AC10."""
    with pytest.raises(SystemExit) as exc:
        main(["schema", "show", "skill-frontmatter"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    shown = json.loads(out)
    bundled = json.loads(
        files("mltgnt.schemas").joinpath("skill-frontmatter.schema.json").read_text(encoding="utf-8")
    )
    assert shown == bundled


def test_schema_show_unknown_name_exits_two(capsys) -> None:
    """Issue #10132 AC11."""
    with pytest.raises(SystemExit) as exc:
        main(["schema", "show", "nope"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "nope" in err
    assert "skill-frontmatter" in err

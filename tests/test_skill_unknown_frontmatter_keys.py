"""Unknown top-level SKILL.md frontmatter keys are reported on every load path."""

from __future__ import annotations

import json
import logging

import pytest
import yaml

from mltgnt.skill import discover
from mltgnt.skill.loader import load
from mltgnt.skill.models import SkillLoadError


def _write(base, name, fm):
    d = base / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\n{yaml.safe_dump(fm)}---\nbody\n", encoding="utf-8")
    return d / "SKILL.md"


def _load_unchecked(path):
    from mltgnt.skill.loader import build_meta
    from mltgnt.bridges.files_adapter import md_read

    md = md_read(path.name, repo_root=path.parent)
    return build_meta(md.frontmatter, path)


def test_load_raises_on_unknown_key(tmp_path):
    p = _write(tmp_path, "bad", {"description": "d", "trigers": ["x"]})
    with pytest.raises(SkillLoadError) as ei:
        load(_load_unchecked(p))
    assert ei.value.code == "SKILL_UNKNOWN_KEY"
    assert "triggers" in ei.value.hint and "extensions" in ei.value.hint


def test_discover_skips_and_reports_hint(tmp_path, caplog):
    _write(tmp_path / "s", "bad", {"description": "d", "trigers": ["x"]})
    _write(tmp_path / "s", "good", {"description": "d"})
    diag = tmp_path / "diag"
    with caplog.at_level(logging.ERROR):
        result = discover([tmp_path / "s"], diagnostics_dir=diag)
    assert list(result) == ["good"]
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any("triggers" in m and "extensions" in m for m in errors)
    data = json.loads((diag / "bad.json").read_text(encoding="utf-8"))
    assert "triggers" in data["errors"][0]["message"]


def test_extensions_key_passes(tmp_path):
    _write(tmp_path, "ok", {"description": "d", "extensions": {"host_x": 1}})
    result = discover([tmp_path])
    assert "ok" in result
    assert load(result["ok"]).meta.name == "ok"

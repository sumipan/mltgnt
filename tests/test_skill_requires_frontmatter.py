"""Frontmatter parsers and unmet_requires from mltgnt.skill.requires."""
from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.config import SkillConfig, get_skill_config, set_skill_config
from mltgnt.skill import discover
from mltgnt.skill.requires import (
    parse_bin_frontmatter,
    parse_env_passthrough_frontmatter,
    unmet_requires,
)

PARSERS = [
    (parse_bin_frontmatter, "bin", "git", "tool-1.2"),
    (parse_env_passthrough_frontmatter, "env_passthrough", "TOKEN_A", "_B2"),
]


@pytest.mark.parametrize("parse,field,a,b", PARSERS)
def test_empty_values_give_empty_tuple(parse, field, a, b):
    assert parse(None) == ()
    assert parse([]) == ()


@pytest.mark.parametrize("parse,field,a,b", PARSERS)
def test_duplicates_dropped_keeping_order(parse, field, a, b):
    assert parse([b, a, b, a]) == (b, a)


@pytest.mark.parametrize("parse,field,a,b", PARSERS)
@pytest.mark.parametrize("bad", ["x", {"a": 1}, [1], [""], [None], ["has space"], ["-x", "a;b"]])
def test_invalid_values_raise_naming_field(parse, field, a, b, bad):
    with pytest.raises(ValueError, match=field):
        parse(bad)


@pytest.fixture
def restore_config():
    saved = get_skill_config()
    yield
    set_skill_config(saved)


def _meta(tmp_path: Path):
    d = tmp_path / "skills" / "need"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        "---\nname: need\ndescription: d\nrun: [echo]\n"
        "requires: [cap_a, cap_b]\n"
        "env_passthrough: [MLT_TEST_ONE, MLT_TEST_TWO]\n"
        "bin: [mlt-tool-one, mlt-tool-two]\n---\nbody\n",
        encoding="utf-8",
    )
    return discover([tmp_path / "skills"])["need"]


def _bindir(tmp_path: Path, *names: str) -> Path:
    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    for n in names:
        f = d / n
        f.write_text("#!/bin/sh\n", encoding="utf-8")
        f.chmod(0o755)
    return d


def test_unmet_requires_order_and_content(tmp_path, monkeypatch, restore_config):
    meta = _meta(tmp_path)
    set_skill_config(SkillConfig(provided_capabilities=lambda: {"cap_b"}))
    monkeypatch.delenv("MLT_TEST_ONE", raising=False)
    monkeypatch.setenv("MLT_TEST_TWO", "")
    monkeypatch.setenv("PATH", str(_bindir(tmp_path, "mlt-tool-two")))
    assert unmet_requires(meta) == ["cap_a", "env:MLT_TEST_ONE", "bin:mlt-tool-one"]


def test_unmet_requires_all_missing(tmp_path, monkeypatch, restore_config):
    meta = _meta(tmp_path)
    set_skill_config(SkillConfig(provided_capabilities=lambda: set()))
    monkeypatch.delenv("MLT_TEST_ONE", raising=False)
    monkeypatch.delenv("MLT_TEST_TWO", raising=False)
    monkeypatch.setenv("PATH", str(_bindir(tmp_path)))
    assert unmet_requires(meta) == [
        "cap_a",
        "cap_b",
        "env:MLT_TEST_ONE",
        "env:MLT_TEST_TWO",
        "bin:mlt-tool-one",
        "bin:mlt-tool-two",
    ]


def test_unmet_requires_empty_when_satisfied(tmp_path, monkeypatch, restore_config):
    meta = _meta(tmp_path)
    set_skill_config(SkillConfig(provided_capabilities=lambda: {"cap_a", "cap_b"}))
    monkeypatch.setenv("MLT_TEST_ONE", "1")
    monkeypatch.setenv("MLT_TEST_TWO", "2")
    monkeypatch.setenv("PATH", str(_bindir(tmp_path, "mlt-tool-one", "mlt-tool-two")))
    assert unmet_requires(meta) == []


def test_unmet_requires_without_provider_lists_all_capabilities(tmp_path, monkeypatch, restore_config):
    meta = _meta(tmp_path)
    set_skill_config(SkillConfig(provided_capabilities=None))
    monkeypatch.setenv("MLT_TEST_ONE", "1")
    monkeypatch.setenv("MLT_TEST_TWO", "2")
    monkeypatch.setenv("PATH", str(_bindir(tmp_path, "mlt-tool-one", "mlt-tool-two")))
    assert unmet_requires(meta) == ["cap_a", "cap_b"]


def test_env_passthrough_with_turn_context_run_loads():
    from mltgnt.skill.loader import build_meta

    base = {"name": "tcx", "description": "d", "env_passthrough": ["TOKEN_A"]}
    meta = build_meta({**base, "turn_context": {"run": ["echo"]}}, Path("/x/tcx/SKILL.md"))
    assert meta.env_passthrough == ("TOKEN_A",)


def test_env_passthrough_with_turn_context_without_run_raises():
    from mltgnt.skill.loader import build_meta

    fm = {
        "name": "tcx",
        "description": "d",
        "env_passthrough": ["TOKEN_A"],
        "turn_context": {"body": "always"},
    }
    with pytest.raises(ValueError, match="turn_context.run"):
        build_meta(fm, Path("/x/tcx/SKILL.md"))

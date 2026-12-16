"""
tests/test_skill/test_tool_validation.py — Issue #2090: tools frontmatter and Tool validation.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.bridges.files_adapter import md_read
from mltgnt.skill.loader import build_meta, validate_tool_refs
from mltgnt.skill.models import SkillLoadError, SkillMeta


def _fm_and_meta(yaml_content: str, tmp_path: Path) -> SkillMeta:
    skill_path = tmp_path / "SKILL.md"
    skill_path.write_text(f"---\n{yaml_content}\n---\nbody\n", encoding="utf-8")
    md = md_read(skill_path.name, repo_root=tmp_path)
    return build_meta(md.frontmatter, skill_path)


def _meta(name: str, tools: list[str], path: Path | None = None) -> SkillMeta:
    return SkillMeta(
        name=name,
        description="desc",
        argument_hint="",
        model=None,
        path=path or Path(f"/fake/skills/{name}/SKILL.md"),
        tools=tools,
    )


def _completed_process(stdout: str, *, returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["ghdag", "tools", "list"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


class TestToolsFrontmatterParse:
    def test_tools_list(self, tmp_path: Path) -> None:
        """tools: [existing_tool] -> SkillMeta.tools == ['existing_tool']"""
        meta = _fm_and_meta(
            'name: test\ndescription: desc\ntools:\n  - existing_tool\n',
            tmp_path,
        )
        assert meta.tools == ["existing_tool"]

    def test_tools_missing(self, tmp_path: Path) -> None:
        """missing tools key -> SkillMeta.tools == []"""
        meta = _fm_and_meta("name: test\ndescription: desc\n", tmp_path)
        assert meta.tools == []

    def test_tools_not_a_list(self, tmp_path: Path) -> None:
        """tools: "not_a_list" -> ValueError"""
        with pytest.raises(ValueError, match="tools"):
            _fm_and_meta('name: test\ndescription: desc\ntools: "not_a_list"\n', tmp_path)


class TestValidateToolRefs:
    def test_unknown_tool_raises(self, tmp_path: Path) -> None:
        """unknown Tool reference raises SkillLoadError (includes skill and Tool names)"""
        skills = {"bad-skill": _meta("bad-skill", ["nonexistent_tool"])}
        proc = _completed_process(json.dumps({"tools": []}))
        with patch("mltgnt.skill.loader.subprocess.run", return_value=proc):
            with pytest.raises(SkillLoadError) as exc_info:
                validate_tool_refs(skills, tmp_path)
        msg = str(exc_info.value)
        assert "bad-skill" in msg
        assert "nonexistent_tool" in msg

    def test_empty_tools_skipped(self, tmp_path: Path) -> None:
        """skills with empty tools skip validation"""
        skills = {"no-tools": _meta("no-tools", [])}
        run_calls: list[object] = []

        def _fail_run(*_args: object, **_kwargs: object) -> object:
            run_calls.append(1)
            raise AssertionError("subprocess.run must not be called for empty tools")

        with patch("mltgnt.skill.loader.subprocess.run", new=_fail_run):
            validate_tool_refs(skills, tmp_path)
        assert run_calls == []

    def test_existing_tool_passes(self, tmp_path: Path) -> None:
        """known Tool references do not error"""
        skills = {"good-skill": _meta("good-skill", ["existing_tool"])}
        proc = _completed_process(json.dumps({"tools": [{"name": "existing_tool"}]}))
        with patch("mltgnt.skill.loader.subprocess.run", return_value=proc):
            validate_tool_refs(skills, tmp_path)

    def test_ghdag_failure_raises(self, tmp_path: Path) -> None:
        """SkillLoadError includes stderr when ghdag tools list fails"""
        skills = {"any": _meta("any", ["tool-a"])}
        proc = _completed_process("", returncode=1, stderr="command failed: not found")
        with patch("mltgnt.skill.loader.subprocess.run", return_value=proc):
            with pytest.raises(SkillLoadError) as exc_info:
                validate_tool_refs(skills, tmp_path)
        assert "command failed: not found" in str(exc_info.value)

    def test_multiple_unknown_tools_aggregated(self, tmp_path: Path) -> None:
        """aggregate unknown Tools from multiple skills into one SkillLoadError"""
        skills = {
            "skill-a": _meta("skill-a", ["unknown-a"]),
            "skill-b": _meta("skill-b", ["unknown-b", "unknown-c"]),
        }
        proc = _completed_process(json.dumps({"tools": []}))
        with patch("mltgnt.skill.loader.subprocess.run", return_value=proc):
            with pytest.raises(SkillLoadError) as exc_info:
                validate_tool_refs(skills, tmp_path)
        msg = str(exc_info.value)
        assert "skill-a" in msg
        assert "unknown-a" in msg
        assert "skill-b" in msg
        assert "unknown-b" in msg
        assert "unknown-c" in msg

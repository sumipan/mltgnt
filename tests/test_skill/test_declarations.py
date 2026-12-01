"""Tests for mltgnt.skill.declarations (Issue #8367)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.skill.declarations import (
    DeclarationError,
    DeclaredLine,
    check_declarations,
    run_declaration,
    split_declarations,
)
from mltgnt.skill.models import Declaration, SkillMeta


def _meta(
    name: str,
    path: Path,
    *,
    declarations: list[Declaration] | None = None,
) -> SkillMeta:
    return SkillMeta(
        name=name,
        description="desc",
        argument_hint="",
        model=None,
        path=path,
        declarations=declarations or [],
    )


class TestSplitDeclarations:
    @pytest.fixture
    def store_skill(self, tmp_path: Path) -> dict[str, SkillMeta]:
        skill_dir = tmp_path / "store"
        skill_dir.mkdir()
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("---\nname: store\ndescription: d\n---\n", encoding="utf-8")
        decl = Declaration(
            name="STORE_ADD",
            run=("python3", "scripts/add.py"),
            payload="json",
        )
        return {"store": _meta("store", skill_md, declarations=[decl])}

    @pytest.mark.parametrize(
        "line",
        [
            'STORE_ADD: {"name": "x"}',
            '- STORE_ADD: {"name": "x"}',
            '* STORE_ADD: {"name": "x"}',
            f'{chr(0x30fb)} STORE_ADD: {{"name": "x"}}',
            '1. STORE_ADD: {"name": "x"}',
            '`STORE_ADD:` {"name": "x"}',
            "**STORE_ADD**: {\"name\": \"x\"}",
            f'store_add{chr(0xff1a)} {{"name": "x"}}',
        ],
    )
    def test_split_tolerant_forms(
        self, store_skill: dict[str, SkillMeta], line: str
    ) -> None:
        body = f"hello\n{line}\nworld"
        cleaned, lines = split_declarations(body, store_skill)
        assert "STORE_ADD" not in cleaned and "store_add" not in cleaned.lower()
        assert len(lines) == 1
        assert lines[0].declaration.name == "STORE_ADD"
        assert lines[0].payload == {"name": "x"}

    def test_split_keeps_undeclared_names(self, store_skill: dict[str, SkillMeta]) -> None:
        body = "OTHER_THING: x\nSTORE_ADD: {\"n\": 1}\n"
        cleaned, lines = split_declarations(body, store_skill)
        assert "OTHER_THING: x" in cleaned
        assert len(lines) == 1

    def test_not_allowed_is_removed_and_not_enqueued(
        self, store_skill: dict[str, SkillMeta], tmp_path: Path
    ) -> None:
        body = "STORE_ADD: {}\n"
        cleaned, lines = split_declarations(body, store_skill, allowed=set())
        assert "STORE_ADD" not in cleaned
        assert lines[0].mark == "not_allowed"

        with patch("mltgnt.bridges.ghdag_bridge.enqueue_and_wait") as mock_eq:
            result = run_declaration(
                lines[0],
                context={},
                jobs_dir=tmp_path / "jobs",
                exec_done_dir=tmp_path / "done",
                timeout=1.0,
                idempotency_key="k1",
            )
            mock_eq.assert_not_called()
        assert result.status == "not_allowed"

    def test_unreadable_json_is_removed_and_not_enqueued(
        self, store_skill: dict[str, SkillMeta], tmp_path: Path
    ) -> None:
        body = "STORE_ADD: not-json\n"
        _, lines = split_declarations(body, store_skill)
        assert lines[0].mark == "unreadable"
        with patch("mltgnt.bridges.ghdag_bridge.enqueue_and_wait") as mock_eq:
            result = run_declaration(
                lines[0],
                context={},
                jobs_dir=tmp_path / "jobs",
                exec_done_dir=tmp_path / "done",
                timeout=1.0,
                idempotency_key="k2",
            )
            mock_eq.assert_not_called()
        assert result.status == "unreadable"


class TestCheckDeclarations:
    def test_check_declarations_collects_reasons(self, tmp_path: Path) -> None:
        d1 = tmp_path / "a" / "SKILL.md"
        d2 = tmp_path / "b" / "SKILL.md"
        d1.parent.mkdir(parents=True)
        d2.parent.mkdir(parents=True)
        script_a = d1.parent / "scripts" / "a.py"
        script_a.parent.mkdir(parents=True)
        script_a.write_text("x", encoding="utf-8")

        decl_a = Declaration(
            name="DUP",
            run=("python3", "scripts/a.py"),
            needs=("poster",),
        )
        decl_b = Declaration(
            name="DUP",
            run=("python3", "scripts/missing.py"),
            needs=("unknown_need",),
        )
        skills = {
            "a": _meta("a", d1, declarations=[decl_a]),
            "b": _meta("b", d2, declarations=[decl_b]),
        }
        with pytest.raises(DeclarationError) as exc_info:
            check_declarations(skills, provided=frozenset({"poster"}))
        reasons = exc_info.value.reasons
        assert len(reasons) == 3
        assert any("duplicate" in r for r in reasons)
        assert any("missing file" in r for r in reasons)
        assert any("unknown context key" in r for r in reasons)


class TestRunDeclaration:
    def test_run_declaration_enqueues_shell_job(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "skill"
        skill_dir.mkdir()
        script = skill_dir / "scripts" / "run.py"
        script.parent.mkdir()
        script.write_text("print(1)", encoding="utf-8")

        decl = Declaration(name="RUN_ME", run=("python3", "scripts/run.py"), payload="none")
        line = DeclaredLine(
            skill="skill",
            skill_dir=skill_dir,
            declaration=decl,
            payload=None,
            raw="RUN_ME",
        )
        jobs_dir = tmp_path / "jobs"
        captured: dict = {}

        def fake_enqueue(cmd, engine, model, timeout, idem, jd, ed):
            captured["cmd"] = cmd
            captured["engine"] = engine
            captured["model"] = model
            input_json = jobs_dir / "declarations" / "idem-1.json"
            assert input_json.is_file()
            data = json.loads(input_json.read_text(encoding="utf-8"))
            assert data["name"] == "RUN_ME"
            assert data["context"] == {"poster": "U1"}
            return True, '{"text": "ok"}'

        with patch(
            "mltgnt.bridges.ghdag_bridge.enqueue_and_wait",
            side_effect=fake_enqueue,
        ):
            run_declaration(
                line,
                context={"poster": "U1"},
                jobs_dir=jobs_dir,
                exec_done_dir=tmp_path / "done",
                timeout=30.0,
                idempotency_key="idem-1",
            )

        assert captured["engine"] == "shell"
        assert captured["model"] == "bash"
        assert str(script.resolve()) in captured["cmd"]
        assert "idem-1.json" in captured["cmd"]

    @pytest.mark.parametrize(
        "enqueue_ret, expected_status, expected_text, expected_detail",
        [
            ((True, '{"text": "t", "artifacts": ["a"]}'), "done", "t", ""),
            ((False, "failed_exit: 1"), "failed", "", "failed_exit: 1"),
            ((True, "not json"), "failed", "", ""),
        ],
    )
    def test_run_declaration_result_status(
        self,
        tmp_path: Path,
        enqueue_ret: tuple,
        expected_status: str,
        expected_text: str,
        expected_detail: str,
    ) -> None:
        skill_dir = tmp_path / "s"
        skill_dir.mkdir()
        decl = Declaration(name="X", run=("echo", "hi"), payload="none")
        line = DeclaredLine(
            skill="s",
            skill_dir=skill_dir,
            declaration=decl,
            payload=None,
            raw="X",
        )
        with patch(
            "mltgnt.bridges.ghdag_bridge.enqueue_and_wait",
            return_value=enqueue_ret,
        ):
            result = run_declaration(
                line,
                context={},
                jobs_dir=tmp_path / "jobs",
                exec_done_dir=tmp_path / "done",
                timeout=1.0,
                idempotency_key="k",
            )
        assert result.status == expected_status
        assert result.text == expected_text
        if expected_detail:
            assert result.detail == expected_detail
        elif expected_status == "failed" and enqueue_ret[0] is True:
            assert result.detail
        if expected_status == "done":
            assert result.artifacts == ("a",)


class TestImportOrder:
    def test_import_order(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        src = str(repo_root / "src")
        for first, second in (
            ("mltgnt.skill.declarations", "mltgnt.bridges.ghdag_bridge"),
            ("mltgnt.bridges.ghdag_bridge", "mltgnt.skill.declarations"),
        ):
            code = f"import {first}; import {second}"
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=repo_root,
                env={**dict(**__import__("os").environ), "PYTHONPATH": src},
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stderr

"""
tests/test_skill/test_loader.py — unit tests for loader.discover / loader.load.

Design: Issue #124 §8 AC-1, AC-2
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from mltgnt.skill.loader import discover, load
from mltgnt.skill.models import SkillCommand, SkillMeta


# --- helpers ---

def _write_skill(tmp_path: Path, rel: str, content: str) -> Path:
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


FULL_SKILL_MD = """\
---
name: review
description: Review a journal file
argument_hint: "[target-file]"
model: null
---

body here
"""

NO_NAME_SKILL_MD = """\
---
description: summary skill
---

body
"""

NO_DESCRIPTION_SKILL_MD = """\
---
name: bad
---

body
"""

INVALID_YAML_MD = """\
---
name: broken
description: [unclosed
---

body
"""

NO_FRONTMATTER_MD = "body only\n"


# --- AC-1: SkillMeta parse ---

class TestSkillMetaParse:
    def test_full_fields(self, tmp_path: Path) -> None:
        """AC-1-1: SKILL.md with all fields present"""
        p = _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        skills = discover([tmp_path])
        assert "review" in skills
        meta = skills["review"]
        assert meta.name == "review"
        assert meta.description == "Review a journal file"
        assert meta.argument_hint == "[target-file]"
        assert meta.model is None
        assert meta.path == p.resolve()

    def test_name_fallback_to_dir(self, tmp_path: Path) -> None:
        """AC-1-2: missing name falls back to directory name"""
        _write_skill(tmp_path, "summarize/SKILL.md", NO_NAME_SKILL_MD)
        skills = discover([tmp_path])
        assert "summarize" in skills
        assert skills["summarize"].name == "summarize"

    def test_missing_description_skipped(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """AC-1-3: missing description is skipped as a parse error"""
        _write_skill(tmp_path, "bad/SKILL.md", NO_DESCRIPTION_SKILL_MD)
        with caplog.at_level(logging.WARNING, logger="mltgnt.skill.loader"):
            skills = discover([tmp_path])
        assert skills == {}
        assert any("Parse error" in r.message for r in caplog.records)

    def test_invalid_yaml_skipped(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """AC-1-4: invalid YAML is skipped"""
        _write_skill(tmp_path, "broken/SKILL.md", INVALID_YAML_MD)
        with caplog.at_level(logging.WARNING, logger="mltgnt.skill.loader"):
            skills = discover([tmp_path])
        assert skills == {}
        assert any("Parse error" in r.message for r in caplog.records)

    def test_no_frontmatter_skipped(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """AC-1-5: missing frontmatter is skipped"""
        _write_skill(tmp_path, "nofront/SKILL.md", NO_FRONTMATTER_MD)
        with caplog.at_level(logging.WARNING, logger="mltgnt.skill.loader"):
            skills = discover([tmp_path])
        assert skills == {}
        assert any("Parse error" in r.message for r in caplog.records)


# --- AC-2: discover ---

class TestDiscover:
    def test_multiple_skills(self, tmp_path: Path) -> None:
        """AC-2-1: multiple skills can be discovered"""
        _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        _write_skill(tmp_path, "summarize/SKILL.md", NO_NAME_SKILL_MD)
        skills = discover([tmp_path])
        assert set(skills.keys()) == {"review", "summarize"}

    def test_empty_directory(self, tmp_path: Path) -> None:
        """AC-2-2: empty directory → {}"""
        skills = discover([tmp_path])
        assert skills == {}

    def test_nonexistent_path_logs_debug_only(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Issue #10218 AC3."""
        with caplog.at_level(logging.DEBUG, logger="mltgnt.skill.loader"):
            skills = discover([tmp_path / "missing"])
        assert skills == {}
        debug_lines = [
            r
            for r in caplog.records
            if r.levelno == logging.DEBUG and "Path does not exist" in r.message
        ]
        assert len(debug_lines) == 1
        assert not any(r.levelno >= logging.WARNING for r in caplog.records)

    def test_parse_error_logs_error_and_skips(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Issue #10218 AC1."""
        _write_skill(tmp_path, "broken/SKILL.md", INVALID_YAML_MD)
        with caplog.at_level(logging.DEBUG, logger="mltgnt.skill.loader"):
            skills = discover([tmp_path])
        assert skills == {}
        errors = [
            r
            for r in caplog.records
            if r.levelno == logging.ERROR
            and "Parse error" in r.message
            and "fix the SKILL.md frontmatter" in r.message
        ]
        assert len(errors) == 1

    def test_duplicate_name_warning_says_rename(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Issue #10218 AC4."""
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        _write_skill(dir_a, "review/SKILL.md", FULL_SKILL_MD)
        _write_skill(dir_b, "review/SKILL.md", FULL_SKILL_MD)
        with caplog.at_level(logging.WARNING, logger="mltgnt.skill.loader"):
            discover([dir_a, dir_b])
        dupes = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING
            and "Duplicate" in r.message
            and "rename one of them" in r.message
        ]
        assert len(dupes) == 1

    def test_duplicate_name_first_wins(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """AC-2-4: same skill name on multiple paths → first wins"""
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        _write_skill(dir_a, "review/SKILL.md", FULL_SKILL_MD)
        _write_skill(dir_b, "review/SKILL.md", FULL_SKILL_MD)
        with caplog.at_level(logging.WARNING, logger="mltgnt.skill.loader"):
            skills = discover([dir_a, dir_b])
        assert len(skills) == 1
        assert skills["review"].path.parent.parent == dir_a.resolve()
        assert any("Duplicate" in r.message or "duplicate" in r.message.lower() for r in caplog.records)

    def test_ignores_non_skill_files(self, tmp_path: Path) -> None:
        """AC-2-5: non-SKILL.md files are ignored"""
        _write_skill(tmp_path, "review/skill.yaml", "name: review\n")
        skills = discover([tmp_path])
        assert skills == {}

    def test_load_returns_skill_file(self, tmp_path: Path) -> None:
        """load() returns a SkillFile"""
        _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        skills = discover([tmp_path])
        sf = load(skills["review"])
        assert sf.meta.name == "review"
        assert "body here" in sf.body

    def test_load_file_not_found(self, tmp_path: Path) -> None:
        """load() raises FileNotFoundError"""
        meta = SkillMeta(
            name="ghost",
            description="ghost",
            argument_hint="",
            model=None,
            path=tmp_path / "ghost" / "SKILL.md",
        )
        with pytest.raises(FileNotFoundError):
            load(meta)


# --- Issue #1383 U2: skill_io / produces / consumes parse ---

V1_SKILL_MD = """\
---
name: v1-skill
description: v1 skill
skill_io: v1
input_schema:
  type: object
  properties:
    target:
      type: string
produces:
  content_type: text/plain
  artifacts:
    - path: output.txt
      role: log
  status_markers:
    - ACCEPTED
consumes:
  - producer: upstream-skill
    content_type: text/markdown
---

body
"""


def _write_v1_skill(tmp_path: Path) -> Path:
    """Write V1_SKILL_MD to disk."""
    return _write_skill(tmp_path, "v1-skill/SKILL.md", V1_SKILL_MD)


class TestSkillIoParse:
    def test_skill_io_v1(self, tmp_path: Path) -> None:
        """AC1: skill_io: v1 is parsed"""
        _write_v1_skill(tmp_path)
        skills = discover([tmp_path])
        meta = skills["v1-skill"]
        assert meta.skill_io == "v1"

    def test_skill_io_default_legacy(self, tmp_path: Path) -> None:
        """AC1: missing skill_io defaults to legacy"""
        _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        skills = discover([tmp_path])
        assert skills["review"].skill_io == "legacy"

    def test_produces_parsed(self, tmp_path: Path) -> None:
        """AC1: produces dict → ProducesSpec"""
        _write_v1_skill(tmp_path)
        meta = discover([tmp_path])["v1-skill"]
        assert meta.produces is not None
        assert meta.produces.content_type == "text/plain"
        assert len(meta.produces.artifacts) == 1
        assert meta.produces.artifacts[0].path == "output.txt"
        assert meta.produces.artifacts[0].role == "log"
        assert meta.produces.status_markers == ["ACCEPTED"]

    def test_produces_none_when_missing(self, tmp_path: Path) -> None:
        """AC1: missing produces is None"""
        _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        assert discover([tmp_path])["review"].produces is None

    def test_consumes_parsed(self, tmp_path: Path) -> None:
        """AC1: consumes list → list[ConsumesSpec]"""
        _write_v1_skill(tmp_path)
        meta = discover([tmp_path])["v1-skill"]
        assert len(meta.consumes) == 1
        assert meta.consumes[0].producer == "upstream-skill"
        assert meta.consumes[0].content_type == "text/markdown"

    def test_input_schema_parsed(self, tmp_path: Path) -> None:
        """AC1: input_schema dict is set as-is"""
        _write_v1_skill(tmp_path)
        meta = discover([tmp_path])["v1-skill"]
        assert meta.input_schema["type"] == "object"
        assert "target" in meta.input_schema["properties"]

    def test_input_schema_default_empty(self, tmp_path: Path) -> None:
        """AC1: missing input_schema is {}"""
        _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        assert discover([tmp_path])["review"].input_schema == {}


# --- Issue #1403: mltgnt-create-skill / create-persona v1 template examples ---

CREATE_SKILL_V1_TEMPLATE_MD = """\
---
name: example-skill
description: >
  Example skill (mltgnt-create-skill §3 v1 template equivalent)
argument_hint: "[target-file]"
skill_io: v1
input_schema:
  target_file:
    type: string
    description: "target file path"
produces:
  content_type: text/markdown
  status_markers: []
model: null
---

body
"""


class TestCreateSkillV1TemplateParse:
    """Issue #1403 AC-3: v1 generation template examples parse correctly"""

    def test_create_skill_template_build_meta(self, tmp_path: Path) -> None:
        """Validate mltgnt-create-skill §3 v1-template SKILL.md via build_meta"""
        from mltgnt.bridges.files_adapter import md_read
        from mltgnt.skill.loader import build_meta

        skill_path = tmp_path / "example-skill" / "SKILL.md"
        skill_path.parent.mkdir(parents=True)
        skill_path.write_text(CREATE_SKILL_V1_TEMPLATE_MD, encoding="utf-8")
        md = md_read("SKILL.md", repo_root=skill_path.parent)
        meta = build_meta(md.frontmatter, skill_path)
        assert meta.skill_io == "v1"
        assert meta.produces is not None
        assert isinstance(meta.input_schema, dict)
        assert meta.input_schema["target_file"]["type"] == "string"
        assert meta.produces.content_type == "text/markdown"
        assert meta.produces.status_markers == []

    def test_create_skill_template_discover(self, tmp_path: Path) -> None:
        """v1 template example is still obtainable after discover + lint integration"""
        _write_skill(tmp_path, "example-skill/SKILL.md", CREATE_SKILL_V1_TEMPLATE_MD)
        meta = discover([tmp_path])["example-skill"]
        assert meta.skill_io == "v1"
        assert meta.produces is not None
        assert isinstance(meta.input_schema, dict)


# --- Issue #1383 U4: discover lint integration ---

INVALID_SKILL_IO_MD = """\
---
name: bad-io
description: bad skill_io
skill_io: v2
---

body
"""

NAME_MISMATCH_MD = """\
---
name: wrong-name
description: name mismatch
---

body
"""


class TestDiscoverLintIntegration:
    def test_lint_failure_logs_error(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Issue #10218 AC2."""
        skill_dir = tmp_path / "bad-markers"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            "name: bad-markers\n"
            "description: desc\n"
            "produces:\n"
            "  status_markers:\n"
            "    - 'REJECTED:'\n"
            "---\n\n",
            encoding="utf-8",
        )
        with caplog.at_level(logging.DEBUG, logger="mltgnt.skill.loader"):
            skills = discover([tmp_path])
        assert skills == {}
        failed = [
            r for r in caplog.records if "skill lint failed" in r.message
        ]
        assert failed
        assert all(r.levelno == logging.ERROR for r in failed)

    def test_v4_fail_excluded_from_discover(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """AC3: V4 FAIL skills are excluded from discover results"""
        _write_skill(tmp_path, "bad-io/SKILL.md", INVALID_SKILL_IO_MD)
        with caplog.at_level(logging.WARNING, logger="mltgnt.skill.loader"):
            skills = discover([tmp_path])
        assert skills == {}
        assert any("skill lint failed" in r.message for r in caplog.records)

    def test_v3_fail_excluded_from_discover(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """AC3: V3 FAIL skills are excluded from discover results"""
        _write_skill(tmp_path, "bad-name/SKILL.md", NAME_MISMATCH_MD)
        with caplog.at_level(logging.WARNING, logger="mltgnt.skill.loader"):
            skills = discover([tmp_path])
        assert skills == {}
        assert any("skill lint failed" in r.message for r in caplog.records)

    def test_legacy_skill_still_discovered(self, tmp_path: Path) -> None:
        """AC3: legacy skills remain included in discover"""
        _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        skills = discover([tmp_path])
        assert "review" in skills
        assert skills["review"].skill_io == "legacy"

    def test_v17_warning_keeps_skill_discoverable(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Issue #10021 AC6."""
        skill_dir = tmp_path / "abs-writes"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            "name: abs-writes\n"
            "description: desc\n"
            "side_effects:\n"
            "  writes:\n"
            "    - /tmp/out-*\n"
            "---\n\n",
            encoding="utf-8",
        )
        with caplog.at_level(logging.WARNING, logger="mltgnt.skill.loader"):
            skills = discover([tmp_path])
        assert "abs-writes" in skills
        warning_lines = [
            r.message for r in caplog.records if r.message.startswith("skill lint warning:")
        ]
        assert len(warning_lines) == 1
        assert "V17:" in warning_lines[0]


# --- Issue #3030: knowledge index during discover ---

class TestDiscoverKnowledgePaths:
    def test_discover_knowledge_md(self, tmp_path: Path) -> None:
        skill = _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        knowledge = skill.parent / "knowledge.md"
        knowledge.write_text("k1\n\nk2", encoding="utf-8")
        skills = discover([tmp_path])
        assert skills["review"].knowledge_paths == [knowledge]

    def test_discover_knowledge_subdir(self, tmp_path: Path) -> None:
        skill = _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        sub = skill.parent / "knowledge"
        sub.mkdir()
        a = sub / "a.md"
        b = sub / "b.md"
        a.write_text("a", encoding="utf-8")
        b.write_text("b", encoding="utf-8")
        skills = discover([tmp_path])
        assert skills["review"].knowledge_paths == [a, b]

    def test_discover_no_knowledge(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        skills = discover([tmp_path])
        assert skills["review"].knowledge_paths == []

    def test_discover_both_patterns(self, tmp_path: Path) -> None:
        skill = _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        single = skill.parent / "knowledge.md"
        single.write_text("root", encoding="utf-8")
        sub = skill.parent / "knowledge"
        sub.mkdir()
        extra = sub / "extra.md"
        extra.write_text("extra", encoding="utf-8")
        skills = discover([tmp_path])
        assert skills["review"].knowledge_paths == [single, extra]



# --- Issue #3041 / #3179: discover diagnostics_dir opt-in ---

INVALID_SKILL_IO_MD_FOR_UNRESOLVED = """\
---
name: bad-io
description: bad skill_io
skill_io: v2
---

body
"""

VALID_LEGACY_AFTER_FIX = """\
---
name: bad-io
description: fixed skill
---

body
"""


class TestUnresolved:
    def test_default_diagnostics_dir_writes_nothing(self, tmp_path: Path) -> None:
        """AC-3: diagnostics_dir=None (default) writes no diagnostic JSON"""
        _write_skill(tmp_path, "bad-io/SKILL.md", INVALID_SKILL_IO_MD_FOR_UNRESOLVED)
        skills = discover([tmp_path])
        assert skills == {}
        assert not (tmp_path / "_unresolved").exists()
        assert list(tmp_path.glob("*.json")) == []

    def test_lint_fail_writes_to_diagnostics_dir(self, tmp_path: Path) -> None:
        """AC-3: with diagnostics_dir set, write <tmp>/{name}.json (no _unresolved subdir)"""
        diag_dir = tmp_path / "diag-out"
        diag_dir.mkdir()
        _write_skill(tmp_path, "bad-io/SKILL.md", INVALID_SKILL_IO_MD_FOR_UNRESOLVED)
        skills = discover([tmp_path], diagnostics_dir=diag_dir)
        assert skills == {}
        diag = diag_dir / "bad-io.json"
        assert diag.is_file()
        assert not (tmp_path / "_unresolved").exists()
        data = json.loads(diag.read_text(encoding="utf-8"))
        assert data["skill_name"] == "bad-io"
        assert data["path"] == "bad-io/SKILL.md"
        assert any(e["id"] == "SCHEMA" for e in data["errors"])
        assert any("SCHEMA:" in e["message"] for e in data["errors"])

    def test_lint_pass_deletes_from_diagnostics_dir(self, tmp_path: Path) -> None:
        """AC-3: after lint passes, diagnostics_dir/{name}.json is deleted"""
        diag_dir = tmp_path / "diag-out"
        diag_dir.mkdir()
        stale = diag_dir / "bad-io.json"
        stale.write_text('{"skill_name":"bad-io"}', encoding="utf-8")
        _write_skill(tmp_path, "bad-io/SKILL.md", VALID_LEGACY_AFTER_FIX)
        skills = discover([tmp_path], diagnostics_dir=diag_dir)
        assert "bad-io" in skills
        assert not stale.exists()

    def test_unresolved_dir_skipped_by_discover(self, tmp_path: Path) -> None:
        """SKILL.md under underscore-prefixed dirs is skipped by discover scan"""
        _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        _write_skill(
            tmp_path,
            "_unresolved/fake-skill/SKILL.md",
            FULL_SKILL_MD.replace("name: review", "name: fake-skill"),
        )
        skills = discover([tmp_path])
        assert "review" in skills
        assert "fake-skill" not in skills


# --- Issue #8367: declarations frontmatter ---

DECLARE_SKILL_MD = """\
---
name: store-add
description: add a store via declaration
side_effects:
  writes: []
declarations:
  - name: STORE_ADD
    payload: json
    run: [python3, scripts/store_add.py]
    needs: [poster]
---

body
"""


class TestDeclarationsFrontmatter:
    def test_discover_reads_declarations(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "store-add"
        skill_dir.mkdir()
        script = skill_dir / "scripts" / "store_add.py"
        script.parent.mkdir()
        script.write_text("# stub\n", encoding="utf-8")
        _write_skill(tmp_path, "store-add/SKILL.md", DECLARE_SKILL_MD)
        meta = discover([tmp_path])["store-add"]
        assert len(meta.declarations) == 1
        d = meta.declarations[0]
        assert d.name == "STORE_ADD"
        assert d.payload == "json"
        assert d.run == ("python3", "scripts/store_add.py")
        assert d.needs == ("poster",)

    def test_discover_without_declarations_is_empty(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)
        meta = discover([tmp_path])["review"]
        assert meta.declarations == []

    @pytest.mark.parametrize(
        "yaml_extra,match",
        [
            ('declarations:\n  - name: store_add\n    run: [echo, hi]\n', "name"),
            ('declarations:\n  - name: STORE_ADD\n    payload: xml\n    run: [echo, hi]\n', "payload"),
        ],
    )
    def test_build_meta_rejects_bad_declarations(
        self, tmp_path: Path, yaml_extra: str, match: str
    ) -> None:
        from mltgnt.bridges.files_adapter import md_read
        from mltgnt.skill.loader import build_meta

        content = f"---\nname: bad\ndescription: d\n{yaml_extra}---\nbody\n"
        skill_path = tmp_path / "SKILL.md"
        skill_path.write_text(content, encoding="utf-8")
        md = md_read("SKILL.md", repo_root=tmp_path)
        with pytest.raises(ValueError, match=match):
            build_meta(md.frontmatter, skill_path)


# --- Issue #8626: top-level run frontmatter ---

RUN_SKILL_MD = """\
---
name: report
description: generate report without LLM
side_effects:
  writes: []
run: [python3, scripts/report.py]
---

body
"""


class TestTopLevelRunFrontmatter:
    def test_discover_parses_top_level_run_and_defaults_empty(self, tmp_path: Path) -> None:
        """Issue #8626 AC-1: top-level run parses; missing run defaults to ()."""
        skill_dir = tmp_path / "report"
        skill_dir.mkdir()
        (skill_dir / "scripts").mkdir()
        _write_skill(tmp_path, "report/SKILL.md", RUN_SKILL_MD)
        _write_skill(tmp_path, "review/SKILL.md", FULL_SKILL_MD)

        skills = discover([tmp_path])
        assert skills["report"].run == ("python3", "scripts/report.py")
        assert skills["review"].run == ()

    @pytest.mark.parametrize(
        "yaml_run",
        [
            "run: []\n",
            'run: "python3 x.py"\n',
            'run: [python3, ""]\n',
        ],
    )
    def test_discover_rejects_invalid_top_level_run(
        self, tmp_path: Path, yaml_run: str
    ) -> None:
        """Issue #8626 AC-2: invalid top-level run omits skill from discover registry."""
        content = f"---\nname: bad\ndescription: d\n{yaml_run}---\nbody\n"
        _write_skill(tmp_path, "bad/SKILL.md", content)
        skills = discover([tmp_path])
        assert "bad" not in skills


class TestSkillMetaTriggers:
    """SkillMeta.triggers parsing from frontmatter."""

    @staticmethod
    def _fm_and_meta(yaml_content: str, tmp_path: Path, path: Path | None = None):
        from mltgnt.bridges.files_adapter import md_read
        from mltgnt.skill.loader import build_meta

        skill_path = tmp_path / "SKILL.md"
        skill_path.write_text(f"---\n{yaml_content}\n---\nbody\n", encoding="utf-8")
        md = md_read(skill_path.name, repo_root=tmp_path)
        return build_meta(md.frontmatter, path or Path("/fake/skills/test/SKILL.md"))

    def test_triggers_list_parsed_from_frontmatter(self, tmp_path: Path) -> None:
        meta = self._fm_and_meta(
            'name: test\ndescription: desc\ntriggers:\n  - "a"\n  - "b"\n',
            tmp_path,
        )
        assert meta.triggers == ["a", "b"]

    def test_triggers_default_empty_when_missing(self, tmp_path: Path) -> None:
        meta = self._fm_and_meta("name: test\ndescription: desc\n", tmp_path)
        assert meta.triggers == []

    def test_triggers_non_list_raises_value_error(self, tmp_path: Path) -> None:
        from mltgnt.skill.loader import build_meta  # noqa: F401

        with pytest.raises(ValueError, match="triggers"):
            self._fm_and_meta(
                'name: test\ndescription: desc\ntriggers: "not a list"\n',
                tmp_path,
            )


class TestCommandsFrontmatter:
    """Issue #10078 W4: SKILL.md commands frontmatter (Issue #10103)."""

    def test_build_meta_reads_commands_and_defaults_empty(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "chat-log"
        skill_dir.mkdir()
        script = skill_dir / "scripts" / "chat_log.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text("# stub\n", encoding="utf-8")
        content = """\
---
name: chat-log
description: chat log skill
side_effects:
  writes: []
commands:
  - name: chat-log
    run: [python3, scripts/chat_log.py]
---

body
"""
        _write_skill(tmp_path, "chat-log/SKILL.md", content)
        meta = discover([tmp_path])["chat-log"]
        assert meta.commands == [
            SkillCommand(
                name="chat-log",
                run=("python3", "scripts/chat_log.py"),
                subcommands=(),
            )
        ]
        _write_skill(tmp_path, "plain/SKILL.md", FULL_SKILL_MD.replace("review", "plain"))
        assert discover([tmp_path])["plain"].commands == []

    def test_build_meta_reads_subcommands(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "win-tidy"
        skill_dir.mkdir()
        script = skill_dir / "scripts" / "tidy.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text("# stub\n", encoding="utf-8")
        content = """\
---
name: win-tidy
description: tidy
side_effects:
  writes: []
commands:
  - name: win-tidy
    run: [python3, scripts/tidy.py]
    subcommands: [plan, undo]
---

body
"""
        _write_skill(tmp_path, "win-tidy/SKILL.md", content)
        meta = discover([tmp_path])["win-tidy"]
        assert meta.commands[0].subcommands == ("plan", "undo")

    @pytest.mark.parametrize(
        "yaml_extra,match",
        [
            ("commands: {}\n", "list"),
            (
                "commands:\n  - name: chat-log\n    run: []\n",
                "non-empty",
            ),
            (
                'commands:\n  - name: chat-log\n    run: "python3 x.py"\n',
                "non-empty",
            ),
            (
                'commands:\n  - name: chat-log\n    run: [python3, ""]\n',
                "non-empty",
            ),
            (
                "commands:\n  - name: Chat-Log\n    run: [echo, hi]\n",
                "name",
            ),
            (
                "commands:\n  - name: chat-log\n    run: [echo, hi]\n"
                "  - name: chat-log\n    run: [echo, bye]\n",
                "duplicate",
            ),
            (
                "commands:\n  - name: chat-log\n    run: [echo, hi]\n    extra: 1\n",
                "unknown",
            ),
            (
                "commands:\n  - name: chat-log\n    run: [echo, hi]\n"
                "    subcommands: []\n",
                "subcommands",
            ),
        ],
    )
    def test_build_meta_rejects_invalid_commands(
        self, tmp_path: Path, yaml_extra: str, match: str
    ) -> None:
        from mltgnt.bridges.files_adapter import md_read
        from mltgnt.skill.loader import build_meta

        content = f"---\nname: bad\ndescription: d\n{yaml_extra}---\nbody\n"
        skill_path = tmp_path / "SKILL.md"
        skill_path.write_text(content, encoding="utf-8")
        md = md_read("SKILL.md", repo_root=tmp_path)
        with pytest.raises(ValueError, match=match):
            build_meta(md.frontmatter, skill_path)


class TestSkillMetaRequires:
    """SKILL.md requires frontmatter (Issue #9034)."""

    def test_build_meta_requires_keeps_order_and_drops_duplicates(
        self, tmp_path: Path
    ) -> None:
        """AC-1: load preserves requires order and deduplicates names."""
        content = """\
---
name: conn
description: uses connectors
requires:
  - slack
  - gmail
  - slack
---

body
"""
        skill_path = _write_skill(tmp_path, "conn/SKILL.md", content)
        from mltgnt.bridges.files_adapter import md_read
        from mltgnt.skill.loader import build_meta

        md = md_read("SKILL.md", repo_root=skill_path.parent)
        skill_file = load(build_meta(md.frontmatter, skill_path))
        assert skill_file.meta.requires == ["slack", "gmail"]

    def test_build_meta_requires_defaults_to_empty(self, tmp_path: Path) -> None:
        """AC-2: omitted requires is an empty list."""
        _write_skill(
            tmp_path,
            "plain/SKILL.md",
            "---\nname: plain\ndescription: d\n---\nbody\n",
        )
        skill_file = load(discover([tmp_path])["plain"])
        assert skill_file.meta.requires == []

    @pytest.mark.parametrize(
        "requires_yaml",
        [
            'requires: "slack"\n',
            "requires: [1]\n",
            'requires: [""]\n',
        ],
    )
    def test_build_meta_requires_rejects_invalid(
        self, tmp_path: Path, requires_yaml: str
    ) -> None:
        """AC-3: invalid requires values raise ValueError from build_meta."""
        from mltgnt.bridges.files_adapter import md_read
        from mltgnt.skill.loader import build_meta

        skill_path = tmp_path / "SKILL.md"
        skill_path.write_text(
            f"---\nname: bad\ndescription: d\n{requires_yaml}---\nbody\n",
            encoding="utf-8",
        )
        md = md_read(skill_path.name, repo_root=tmp_path)
        with pytest.raises(ValueError, match="requires"):
            build_meta(md.frontmatter, skill_path)


class TestSkillMetaEnvPassthrough:
    """SKILL.md env_passthrough frontmatter (Issue #10359)."""

    def test_env_passthrough_is_loaded_for_script_skill(
        self, tmp_path: Path
    ) -> None:
        content = """\
---
name: script-skill
description: posts on a schedule
run:
  - python3
  - scripts/run.py
env_passthrough:
  - EXAMPLE_TOKEN
  - EXAMPLE_TOKEN
---

body
"""
        _write_skill(tmp_path, "script-skill/SKILL.md", content)
        skill_file = load(discover([tmp_path])["script-skill"])
        assert skill_file.meta.env_passthrough == ("EXAMPLE_TOKEN",)

    def test_env_passthrough_rejected_without_run(self, tmp_path: Path) -> None:
        from mltgnt.bridges.files_adapter import md_read
        from mltgnt.skill.loader import build_meta

        skill_path = tmp_path / "SKILL.md"
        skill_path.write_text(
            "---\nname: bad\ndescription: d\n"
            "env_passthrough:\n  - EXAMPLE_TOKEN\n---\nbody\n",
            encoding="utf-8",
        )
        md = md_read(skill_path.name, repo_root=tmp_path)
        with pytest.raises(ValueError, match="script-only skills"):
            build_meta(md.frontmatter, skill_path)

    @pytest.mark.parametrize(
        "env_yaml",
        [
            "env_passthrough:\n  - EXAMPLE_*\n",
            'env_passthrough:\n  - ""\n',
            "env_passthrough: EXAMPLE_TOKEN\n",
        ],
    )
    def test_env_passthrough_rejects_bad_names(
        self, tmp_path: Path, env_yaml: str
    ) -> None:
        from mltgnt.bridges.files_adapter import md_read
        from mltgnt.skill.loader import build_meta

        skill_path = tmp_path / "SKILL.md"
        skill_path.write_text(
            f"---\nname: bad\ndescription: d\nrun:\n  - echo\n  - ok\n{env_yaml}---\nbody\n",
            encoding="utf-8",
        )
        md = md_read(skill_path.name, repo_root=tmp_path)
        with pytest.raises(ValueError, match="env_passthrough"):
            build_meta(md.frontmatter, skill_path)


def test_bin_is_loaded_in_order(tmp_path: Path) -> None:
    """Issue #10333 AC3."""
    from mltgnt.skill.loader import build_meta

    skill_path = tmp_path / "script-s" / "SKILL.md"
    skill_path.parent.mkdir(parents=True)
    skill_path.write_text(
        """\
---
name: script-s
description: runs tools
bin:
  - pandoc
  - jq
run:
  - echo
  - ok
---

body
""",
        encoding="utf-8",
    )
    skill_file = load(discover([tmp_path])["script-s"])
    assert skill_file.meta.bin == ("pandoc", "jq")

    deduped = build_meta(
        {
            "name": "script-s",
            "description": "runs tools",
            "bin": ["pandoc", "jq", "pandoc"],
            "run": ["echo", "ok"],
        },
        skill_path,
    )
    assert deduped.bin == ("pandoc", "jq")

    from mltgnt.bridges.files_adapter import md_read

    bad_path = tmp_path / "bad-bin" / "SKILL.md"
    bad_path.parent.mkdir(parents=True)
    bad_path.write_text(
        "---\nname: bad-bin\ndescription: d\nbin:\n  - a/b\n---\nbody\n",
        encoding="utf-8",
    )
    md = md_read("bad-bin/SKILL.md", repo_root=tmp_path)
    with pytest.raises(ValueError, match="bin"):
        build_meta(md.frontmatter, bad_path)

    plain = tmp_path / "plain" / "SKILL.md"
    plain.parent.mkdir(parents=True)
    plain.write_text("---\nname: plain\ndescription: d\n---\nbody\n", encoding="utf-8")
    assert load(discover([tmp_path])["plain"]).meta.bin == ()


class TestDiscoverLintAcceptance:
    def test_v3_writes_diagnostics_and_excludes_discover(self, tmp_path: Path) -> None:
        """Issue #10133 AC2."""
        diag_dir = tmp_path / "diag"
        diag_dir.mkdir()
        _write_skill(tmp_path, "bad-name/SKILL.md", NAME_MISMATCH_MD)
        skills = discover([tmp_path], diagnostics_dir=diag_dir)
        assert skills == {}
        data = json.loads((diag_dir / "wrong-name.json").read_text(encoding="utf-8"))
        v3 = [e for e in data["errors"] if e["id"] == "V3"]
        assert len(v3) == 1

    def test_v14_error_on_lint_and_excludes_discover(self, tmp_path: Path) -> None:
        """Issue #10133 AC3."""
        from mltgnt.bridges.files_adapter import md_read
        from mltgnt.skill.lint import lint_skill_meta

        skill_dir = tmp_path / "scripted"
        skill_dir.mkdir()
        scripts = skill_dir / "scripts"
        scripts.mkdir()
        (scripts / "run.py").write_text("x\n", encoding="utf-8")
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text(
            "---\nname: scripted\ndescription: desc\n---\n\n",
            encoding="utf-8",
        )
        md = md_read(skill_md.name, repo_root=skill_dir)
        findings = lint_skill_meta(md.frontmatter, skill_md)
        v14 = [f for f in findings if f.code == "V14" and f.severity == "error"]
        assert len(v14) == 1
        assert discover([tmp_path]) == {}

    def test_v13_note_does_not_block_discover(self, tmp_path: Path) -> None:
        """Issue #10133 AC4."""
        from mltgnt.bridges.files_adapter import md_read
        from mltgnt.skill.lint import lint_skill_meta

        skill_dir = tmp_path / "scripted"
        skill_dir.mkdir()
        scripts = skill_dir / "scripts"
        scripts.mkdir()
        (scripts / "run.py").write_text("x\n", encoding="utf-8")
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text(
            "---\n"
            "name: scripted\n"
            "description: desc\n"
            "side_effects: {}\n"
            "---\n\n",
            encoding="utf-8",
        )
        md = md_read(skill_md.name, repo_root=skill_dir)
        findings = lint_skill_meta(md.frontmatter, skill_md)
        v13 = [f for f in findings if f.code == "V13"]
        assert len(v13) == 1
        assert v13[0].severity == "note"
        assert "scripted" in discover([tmp_path])

    def test_v1_missing_produces_excludes_discover(self, tmp_path: Path) -> None:
        """Issue #10133 AC5."""
        diag_dir = tmp_path / "diag"
        diag_dir.mkdir()
        _write_skill(
            tmp_path,
            "v1-empty/SKILL.md",
            "---\n"
            "name: v1-empty\n"
            "description: desc\n"
            "skill_io: v1\n"
            "---\n\n",
        )
        skills = discover([tmp_path], diagnostics_dir=diag_dir)
        assert skills == {}
        data = json.loads((diag_dir / "v1-empty.json").read_text(encoding="utf-8"))
        assert any(e["id"] == "SCHEMA" for e in data["errors"])

    def test_unknown_key_still_discoverable(self, tmp_path: Path) -> None:
        """Issue #10133 AC6."""
        _write_skill(
            tmp_path,
            "extra-key/SKILL.md",
            "---\nname: extra-key\ndescription: desc\nfoo: 1\n---\n\n",
        )
        skills = discover([tmp_path])
        assert "extra-key" in skills

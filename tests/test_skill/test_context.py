"""tests/test_skill/test_context.py — unit tests for build_extra_context (Issue #3030 / #3173)."""
from __future__ import annotations

import json
from pathlib import Path

from mltgnt.config import MemoryConfig
from mltgnt import memory as memory_mod
from mltgnt.skill.context import build_extra_context
from mltgnt.skill.models import SkillMeta


def _meta(tmp_path: Path, *, knowledge_paths: list[Path] | None = None) -> SkillMeta:
    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        "---\nname: demo\ndescription: demo\n---\n\nbody",
        encoding="utf-8",
    )
    return SkillMeta(
        name="demo",
        description="demo",
        argument_hint="",
        model=None,
        path=skill_file,
        knowledge_paths=list(knowledge_paths or []),
    )


def _write_memory(repo_root: Path, persona_name: str, text: str, *, directory: bool = False) -> None:
    """Write a version 2 memory store under ``<repo_root>/chat/memory``."""
    mem_dir = repo_root / "chat" / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    (mem_dir / ".memory-format.json").write_text('{"version": 2}', encoding="utf-8")
    if directory:
        (mem_dir / persona_name).mkdir(exist_ok=True)
        path = mem_dir / persona_name / "episodes.jsonl"
    else:
        path = mem_dir / f"{persona_name}.jsonl"
    path.write_text(text, encoding="utf-8")


def _jsonl_line(
    *,
    ts: str = "2026-04-21T14:25:00+09:00",
    role: str = "user",
    content: str,
    source: str = "slack",
) -> str:
    record = {"ts": ts, "role": role, "content": content, "source": source}
    return json.dumps(record, ensure_ascii=False)


class TestBuildExtraContext:
    def test_neither_returns_none(self, tmp_path: Path) -> None:
        meta = _meta(tmp_path)
        assert build_extra_context(meta, tmp_path, "persona-a") is None

    def test_defaults_are_zero_even_if_files_exist(self, tmp_path: Path) -> None:
        """AC-1: default knowledge_count/memory_max_bytes are 0 and inject nothing."""
        knowledge = tmp_path / "skills" / "demo" / "knowledge.md"
        knowledge.parent.mkdir(parents=True, exist_ok=True)
        knowledge.write_text("p1\n\np2", encoding="utf-8")
        meta = _meta(tmp_path, knowledge_paths=[knowledge])
        _write_memory(
            tmp_path,
            "persona-a",
            _jsonl_line(content="last night's talk") + "\n",
        )
        assert build_extra_context(meta, tmp_path, "persona-a") is None

    def test_knowledge_only(self, tmp_path: Path) -> None:
        knowledge = tmp_path / "skills" / "demo" / "knowledge.md"
        knowledge.parent.mkdir(parents=True, exist_ok=True)
        knowledge.write_text("p1\n\np2\n\np3", encoding="utf-8")
        meta = _meta(tmp_path, knowledge_paths=[knowledge])

        result = build_extra_context(meta, tmp_path, "persona-a", knowledge_count=2)

        assert result is not None
        assert "### knowledge (last 2)" in result.text
        assert "p2" in result.text and "p3" in result.text
        assert "p1" not in result.text
        assert "### Memory (tail)" not in result.text

    def test_knowledge_subdir_files(self, tmp_path: Path) -> None:
        sub = tmp_path / "skills" / "demo" / "knowledge"
        sub.mkdir(parents=True, exist_ok=True)
        a = sub / "a.md"
        b = sub / "b.md"
        a.write_text("from-a\n\nmid-a", encoding="utf-8")
        b.write_text("from-b", encoding="utf-8")
        meta = _meta(tmp_path, knowledge_paths=sorted([a, b]))

        result = build_extra_context(meta, tmp_path, "persona-a", knowledge_count=2)

        assert result is not None
        assert "mid-a" in result.text
        assert "from-b" in result.text
        assert "from-a" not in result.text

    def test_memory_skips_empty_content(self, tmp_path: Path) -> None:
        meta = _meta(tmp_path)
        lines = "\n".join([_jsonl_line(content=""), _jsonl_line(content="valid")])
        _write_memory(tmp_path, "persona-a", lines + "\n")

        result = build_extra_context(meta, tmp_path, "persona-a", memory_max_bytes=4096)

        assert result is not None
        assert "user: valid" in result.text
        assert not any(
            line.rstrip().endswith("user:") for line in result.text.splitlines()
        )

    def test_memory_reads_directory_layout(self, tmp_path: Path) -> None:
        """Issue #9386: the scheduled skill reads <name>/episodes.jsonl through the memory owner."""
        meta = _meta(tmp_path)
        _write_memory(
            tmp_path, "persona-a", _jsonl_line(content="from directory") + "\n", directory=True
        )

        result = build_extra_context(meta, tmp_path, "persona-a", memory_max_bytes=4096)

        assert result is not None
        assert "from directory" in result.text

    def test_memory_exclusion_matches_bare_source_exactly(self, tmp_path: Path) -> None:
        """Issue #9386: memory_exclude_source_tags compares the bare source name."""
        meta = _meta(tmp_path)
        lines = "\n".join(
            [
                _jsonl_line(content="from scheduled", source="scheduled"),
                _jsonl_line(content="from slack", source="slack"),
                _jsonl_line(content="from scheduled-x", source="scheduled-x"),
            ]
        )
        _write_memory(tmp_path, "persona-a", lines + "\n")

        result = build_extra_context(
            meta,
            tmp_path,
            "persona-a",
            memory_max_bytes=4096,
            memory_exclude_source_tags=["scheduled"],
        )

        assert result is not None
        assert not any(
            line.endswith("user: from scheduled") for line in result.text.splitlines()
        )
        assert "from slack" in result.text
        assert "from scheduled-x" in result.text

    def test_memory_max_bytes_keeps_newest_entries(self, tmp_path: Path) -> None:
        meta = _meta(tmp_path)
        lines = "\n".join([_jsonl_line(content="old " * 40), _jsonl_line(content="newest")])
        _write_memory(tmp_path, "persona-a", lines + "\n")

        result = build_extra_context(meta, tmp_path, "persona-a", memory_max_bytes=80)

        assert result is not None
        assert "newest" in result.text
        assert "old" not in result.text

    def test_knowledge_and_memory_extra_context_fields(self, tmp_path: Path) -> None:
        """Issue #9900 AC6."""
        knowledge = tmp_path / "skills" / "demo" / "knowledge.md"
        knowledge.parent.mkdir(parents=True, exist_ok=True)
        knowledge.write_text("p1\n\np2\n\np3", encoding="utf-8")
        meta = _meta(tmp_path, knowledge_paths=[knowledge])
        memory_line = _jsonl_line(content="mem body")
        _write_memory(tmp_path, "persona-a", memory_line + "\n")

        result = build_extra_context(
            meta,
            tmp_path,
            "persona-a",
            knowledge_count=3,
            memory_max_bytes=4096,
        )

        assert result is not None
        assert result.knowledge_paragraphs == 3
        entry = memory_mod.read_memory_entries(
            MemoryConfig(chat_dir=tmp_path / "chat"),
            "persona-a",
        )
        expected_line = (
            f"- [{memory_mod.format_timestamp(entry[0].ts)}] user: mem body"
        )
        assert result.memory_bytes == len(expected_line.encode("utf-8"))
        assert result.text == (
            "### knowledge (last 3)\n\n"
            "p1\n\np2\n\np3\n\n"
            "### Memory (tail)\n\n"
            f"{expected_line}"
        )

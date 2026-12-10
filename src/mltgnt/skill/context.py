"""mltgnt.skill.context — build extra_context from knowledge + memory.

Design: Issue #3030 / #3173
"""
from __future__ import annotations

from pathlib import Path

from mltgnt.config import MemoryConfig
from mltgnt.memory._format import (
    MemoryFormatError,
    display_entry_minute,
    ensure_store_version,
    entry_from_json,
)
from mltgnt.memory.api import memory_file_path, tail_utf8_bytes
from mltgnt.skill.models import SkillMeta


def build_extra_context(
    skill_meta: SkillMeta,
    repo_root: Path,
    persona_name: str,
    *,
    knowledge_count: int = 0,
    memory_max_bytes: int = 0,
    memory_exclude_source_tags: list[str] | None = None,
) -> str | None:
    """Build an extra_context string from knowledge and memory files."""
    knowledge_text = _read_knowledge(skill_meta.knowledge_paths, knowledge_count)
    memory_text = _read_memory(
        repo_root,
        persona_name,
        memory_max_bytes,
        exclude_sources=memory_exclude_source_tags,
    )

    parts: list[str] = []
    if knowledge_text:
        parts.append(f"### knowledge (last {knowledge_count})\n\n{knowledge_text}")
    if memory_text:
        parts.append(f"### Memory (tail)\n\n{memory_text}")
    return "\n\n".join(parts) if parts else None


def _read_knowledge(knowledge_paths: list[Path], knowledge_count: int) -> str:
    """Concatenate knowledge_paths files; return the last knowledge_count paragraphs."""
    if not knowledge_paths or knowledge_count <= 0:
        return ""
    texts: list[str] = []
    for p in knowledge_paths:
        if p.is_file():
            texts.append(p.read_text(encoding="utf-8"))
    combined = "\n\n".join(texts)
    paragraphs = [seg for seg in combined.split("\n\n") if seg.strip()]
    return "\n\n".join(paragraphs[-knowledge_count:])


def _read_memory(
    repo_root: Path,
    persona_name: str,
    max_bytes: int,
    *,
    exclude_sources: list[str] | None = None,
) -> str:
    """Read persona episodic memory via the memory module (directory layout aware)."""
    if max_bytes <= 0:
        return ""
    memory_dir = repo_root / "chat" / "memory"
    cfg = MemoryConfig(chat_dir=repo_root / "chat", chat_memory_dir=memory_dir)
    try:
        ensure_store_version(memory_dir)
    except MemoryFormatError:
        return ""
    path = memory_file_path(cfg, persona_name)
    if not path.is_file():
        return ""
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(entry_from_json(line))
        except MemoryFormatError:
            continue
    exclude = set(exclude_sources or [])
    if exclude:
        entries = [e for e in entries if e.source not in exclude]
    if not entries:
        return ""
    lines_out: list[str] = []
    for entry in entries:
        ts_label = display_entry_minute(entry)
        lines_out.append(f"- [{ts_label}] {entry.role}: {entry.content}")
    text = "\n".join(lines_out)
    return tail_utf8_bytes(text, max_bytes)

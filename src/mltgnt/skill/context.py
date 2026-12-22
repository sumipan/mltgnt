"""mltgnt.skill.context — build extra_context from knowledge + memory.

Design: Issue #3030 / #3173
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path

from mltgnt.config import MemoryConfig
from mltgnt.skill.models import SkillMeta


@dataclass(frozen=True)
class ExtraContext:
    text: str
    knowledge_paragraphs: int
    memory_bytes: int


def build_extra_context(
    skill_meta: SkillMeta,
    repo_root: Path,
    persona_name: str,
    *,
    knowledge_count: int = 0,
    memory_max_bytes: int = 0,
    memory_exclude_source_tags: list[str] | None = None,
) -> ExtraContext | None:
    """Build an extra_context string from knowledge and memory files.

    Args:
        skill_meta: SkillMeta.knowledge_paths must hold indexed paths
        repo_root: Repo root (for resolving memory files)
        persona_name: Persona name (used in memory filenames)
        knowledge_count: Paragraphs from the end (blank-line delimited). Default 0 (off)
        memory_max_bytes: Memory bytes from the end. Default 0 (off)
        memory_exclude_source_tags: Exclude entries whose source equals one of these (exact, bare names)

    Returns:
        None when both knowledge and memory are empty (extra_context=None compat)
        Otherwise ExtraContext whose ``text`` matches the legacy string shape.
    """
    paragraphs = _read_knowledge(skill_meta.knowledge_paths, knowledge_count)
    knowledge_text = "\n\n".join(paragraphs) if paragraphs else ""
    memory_text = _read_memory(
        repo_root,
        persona_name,
        memory_max_bytes,
        exclude_source_tags=memory_exclude_source_tags,
    )

    parts: list[str] = []
    if knowledge_text:
        parts.append(f"### knowledge (last {knowledge_count})\n\n{knowledge_text}")
    if memory_text:
        parts.append(f"### Memory (tail)\n\n{memory_text}")
    if not parts:
        return None
    return ExtraContext(
        text="\n\n".join(parts),
        knowledge_paragraphs=len(paragraphs),
        memory_bytes=len(memory_text.encode("utf-8")) if memory_text else 0,
    )


def _read_knowledge(knowledge_paths: list[Path], knowledge_count: int) -> list[str]:
    """Concatenate knowledge_paths files; return the last knowledge_count paragraphs."""
    if not knowledge_paths or knowledge_count <= 0:
        return []
    texts: list[str] = []
    for p in knowledge_paths:
        if p.is_file():
            texts.append(p.read_text(encoding="utf-8"))
    combined = "\n\n".join(texts)
    paragraphs = [seg for seg in combined.split("\n\n") if seg.strip()]
    return paragraphs[-knowledge_count:]


def _read_memory(
    repo_root: Path,
    persona_name: str,
    max_bytes: int,
    *,
    exclude_source_tags: list[str] | None = None,
) -> str:
    """Bullet lines of the newest memory entries of a persona, within max_bytes.

    Entries come from the memory owner (``mltgnt.memory``) for the store
    ``<repo_root>/chat/memory``, flat or directory layout. Entries whose
    ``source`` equals one of ``exclude_source_tags`` are left out.
    """
    if max_bytes <= 0:
        return ""
    # skill and memory are sibling layers: resolve memory at runtime (import-linter).
    memory = importlib.import_module("mltgnt.memory")
    config = MemoryConfig(chat_dir=repo_root / "chat")
    exclude = set(exclude_source_tags or [])
    lines_rev: list[str] = []
    size = 0
    for entry in reversed(memory.read_memory_entries(config, persona_name)):
        if not entry.content or entry.source in exclude:
            continue
        line = f"- [{memory.format_timestamp(entry.ts)}] {entry.role}: {entry.content}"
        added = len(line.encode("utf-8")) + (1 if lines_rev else 0)
        if size + added > max_bytes:
            break
        lines_rev.append(line)
        size += added
    return "\n".join(reversed(lines_rev))

"""mltgnt.memory — re-export hub."""
from mltgnt.memory._format import (
    MemoryEntry,
    MemoryFormatError,
    MemoryRef,
    assemble_entries_text,
    entry_from_json,
    entry_to_json,
    parse_jsonl,
    serialize_entry,
)
from mltgnt.memory.api import (
    MEMORY_DEDUPE_SCAN_BYTES,
    MEMORY_DEDUPE_SCAN_LINES,
    append_memory_entry,
    memory_file_path,
    persona_memory_lock,
    read_memory_tail_text,
    tail_utf8_bytes,
)
from mltgnt.memory.context import build_memory_context
from mltgnt.memory.episodes import append_turn_episodes
from mltgnt.memory.search import read_memory_by_relevance
from mltgnt.memory.semantic import SemanticStore
from mltgnt.memory.tools import (
    MEMORY_TOOL_SPECS,
    MemoryToolExecutor,
    MigrationGuardedMemoryToolExecutor,
    build_memory_gate,
)

__all__ = [
    "MEMORY_DEDUPE_SCAN_BYTES",
    "MEMORY_DEDUPE_SCAN_LINES",
    "MEMORY_TOOL_SPECS",
    "MemoryEntry",
    "MemoryFormatError",
    "MemoryRef",
    "MemoryToolExecutor",
    "MigrationGuardedMemoryToolExecutor",
    "SemanticStore",
    "append_memory_entry",
    "append_turn_episodes",
    "assemble_entries_text",
    "build_memory_context",
    "build_memory_gate",
    "entry_from_json",
    "entry_to_json",
    "memory_file_path",
    "parse_jsonl",
    "persona_memory_lock",
    "read_memory_by_relevance",
    "read_memory_tail_text",
    "serialize_entry",
    "tail_utf8_bytes",
]

"""mltgnt.memory — re-export hub.

``MemoryFormatError``, ``MemoryRef``, ``entry_to_json``, ``entry_from_json``,
``format_timestamp`` and ``read_memory_entries`` are importable from here;
``__all__`` is kept as pinned by ``tests/test_all_snapshot.py``.
"""
from mltgnt.memory._format import (
    MemoryEntry,
    MemoryFormatError,
    MemoryRef,
    assemble_entries_text,
    entry_from_json,
    entry_to_json,
    format_timestamp,
    parse_jsonl,
)
from mltgnt.memory.api import (
    MEMORY_DEDUPE_SCAN_BYTES,
    MEMORY_DEDUPE_SCAN_LINES,
    append_memory_entry,
    memory_file_path,
    persona_memory_lock,
    read_memory_entries,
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

serialize_entry = entry_to_json  # name pinned in __all__ (tests/test_all_snapshot.py)

__all__ = [
    "MEMORY_DEDUPE_SCAN_BYTES",
    "MEMORY_DEDUPE_SCAN_LINES",
    "MEMORY_TOOL_SPECS",
    "MemoryEntry",
    "MemoryToolExecutor",
    "MigrationGuardedMemoryToolExecutor",
    "SemanticStore",
    "append_memory_entry",
    "append_turn_episodes",
    "assemble_entries_text",
    "build_memory_context",
    "build_memory_gate",
    "memory_file_path",
    "parse_jsonl",
    "persona_memory_lock",
    "read_memory_by_relevance",
    "read_memory_tail_text",
    "serialize_entry",
    "tail_utf8_bytes",
]

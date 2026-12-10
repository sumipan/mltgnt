"""
tests/test_memory_public_api.py — mltgnt.memory public API (#1127, #8630).
"""
from __future__ import annotations

import importlib

import pytest

# ---------------------------------------------------------------------------
# Normal: import test
# ---------------------------------------------------------------------------

def test_import_memory_entry_from_mltgnt_memory() -> None:
    """`from mltgnt.memory import MemoryEntry` Home ImportError without success."""
    from mltgnt.memory import MemoryEntry  # noqa: F401


def test_import_parse_jsonl_from_mltgnt_memory() -> None:
    """`from mltgnt.memory import parse_jsonl` Home ImportError without success."""
    from mltgnt.memory import parse_jsonl  # noqa: F401


def test_import_serialize_entry_from_mltgnt_memory() -> None:
    """`from mltgnt.memory import serialize_entry` Home ImportError without success."""
    from mltgnt.memory import serialize_entry  # noqa: F401


def test_import_assemble_entries_text_from_mltgnt_memory() -> None:
    """`from mltgnt.memory import assemble_entries_text` Home ImportError without success."""
    from mltgnt.memory import assemble_entries_text  # noqa: F401


def test_import_tail_utf8_bytes_from_mltgnt_memory() -> None:
    """`from mltgnt.memory import tail_utf8_bytes` Home ImportError without success."""
    from mltgnt.memory import tail_utf8_bytes  # noqa: F401


def test_all_symbols_in_dunder_all() -> None:
    """MemoryEntry, parse_jsonl, serialize_entry, assemble_entries_text, tail_utf8_bytes Home __all__ Included."""
    import mltgnt.memory as m
    for symbol in ("MemoryEntry", "MemoryFormatError", "MemoryRef", "parse_jsonl", "serialize_entry", "assemble_entries_text", "tail_utf8_bytes", "entry_to_json", "entry_from_json"):
        assert symbol in m.__all__, f"{symbol!r} should be in mltgnt.memory.__all__"


# ---------------------------------------------------------------------------
# Normal: tail_utf8_bytes Check operation
# ---------------------------------------------------------------------------

def test_tail_utf8_bytes_equivalent_to_private() -> None:
    """`tail_utf8_bytes` Home api Inside `_tail_utf8_bytes` Returns the same results as#3023: package from private."""
    from mltgnt.memory import tail_utf8_bytes
    from mltgnt.memory.api import _tail_utf8_bytes
    assert tail_utf8_bytes("Home", 6) == _tail_utf8_bytes("Home", 6)


def test_private_tail_utf8_bytes_not_exported_from_package() -> None:
    """AC-3: `_tail_utf8_bytes` Home mltgnt.memory Home export Removed from."""
    import pytest

    import mltgnt.memory as m

    assert "_tail_utf8_bytes" not in m.__all__
    with pytest.raises(ImportError):
        from mltgnt.memory import _tail_utf8_bytes  # noqa: F401


@pytest.mark.parametrize(
    "name",
    [
        "_ensure_jsonl",
        "_resolve_memory_dir",
        "_scan_tail_for_dedupe_key",
        "_search_and_score",
    ],
)
def test_private_memory_names_not_exported_from_package(name: str) -> None:
    """Issue #8546: underscore-prefixed memory helpers are not in the package namespace."""
    import pytest

    import mltgnt.memory as m

    assert name not in m.__all__
    with pytest.raises(ImportError):
        exec(f"from mltgnt.memory import {name}")  # noqa: S102


# ---------------------------------------------------------------------------
# Abnormal/Boundary
# ---------------------------------------------------------------------------

def test_tail_utf8_bytes_empty_string() -> None:
    """`tail_utf8_bytes("", 0)` returns an empty string."""
    from mltgnt.memory import tail_utf8_bytes
    assert tail_utf8_bytes("", 0) == ""


def test_tail_utf8_bytes_max_bytes_larger_than_content() -> None:
    """`tail_utf8_bytes("abc", 100)` Home "abc" max_bytes > size)."""
    from mltgnt.memory import tail_utf8_bytes
    assert tail_utf8_bytes("abc", 100) == "abc"


def test_tail_utf8_bytes_truncates_correctly() -> None:
    """`tail_utf8_bytes` Home UTF-8 Cut the end correctly with the number of bytes."""
    from mltgnt.memory import tail_utf8_bytes
    # "a" Home UTF-8 Home 3 Byte × 5 English = 15 Byte
    # max_bytes=6 → Close 2 6 byte)= "Home"
    result = tail_utf8_bytes("Home", 6)
    assert result == "Home"


# ---------------------------------------------------------------------------
# Normal: MemoryEntry, parse_jsonl, serialize_entry, assemble_entries_text Check operation
# ---------------------------------------------------------------------------

def test_memory_entry_is_callable() -> None:
    """`mltgnt.memory.MemoryEntry` can be called as constructor."""
    from mltgnt.memory import MemoryEntry
    from mltgnt.memory._format import parse_timestamp
    entry = MemoryEntry(
        ts=parse_timestamp("2030-01-01T00:00:00+09:00"),
        role="user",
        content="test",
        source="file",
    )
    assert entry.content == "test"


def test_serialize_entry_returns_string() -> None:
    """`mltgnt.memory.serialize_entry` returns a string."""
    from mltgnt.memory import MemoryEntry, serialize_entry
    from mltgnt.memory._format import parse_timestamp
    entry = MemoryEntry(
        ts=parse_timestamp("2030-01-01T00:00:00+09:00"),
        role="user",
        content="test",
        source="file",
    )
    result = serialize_entry(entry)
    assert isinstance(result, str)


def test_parse_jsonl_returns_list(tmp_path) -> None:
    """`mltgnt.memory.parse_jsonl` returns a list."""
    from mltgnt.memory import MemoryEntry, serialize_entry, parse_jsonl
    from mltgnt.memory._format import parse_timestamp
    path = tmp_path / "test.jsonl"
    entry = MemoryEntry(
        ts=parse_timestamp("2030-01-01T00:00:00+09:00"),
        role="user",
        content="content",
        source="file",
    )
    path.write_text(serialize_entry(entry) + "\n", encoding="utf-8")
    entries = parse_jsonl(path)
    assert isinstance(entries, list)
    assert len(entries) == 1
    assert entries[0].content == "content"


def test_assemble_entries_text_returns_string() -> None:
    """`mltgnt.memory.assemble_entries_text` returns a string."""
    from mltgnt.memory import MemoryEntry, assemble_entries_text
    from mltgnt.memory._format import parse_timestamp
    entry = MemoryEntry(
        ts=parse_timestamp("2030-01-01T00:00:00+09:00"),
        role="user",
        content="Test",
        source="file",
    )
    result = assemble_entries_text([entry])
    assert isinstance(result, str)
    assert "Test" in result


# ---------------------------------------------------------------------------
# Issue #8630 — removed re-exports, submodule __all__, deleted defs, host paths
# ---------------------------------------------------------------------------

_REMOVED_MEMORY_REEXPORTS: tuple[str, ...] = (
    "flush_memory_commits",
    "get_collection",
    "query_similar",
    "upsert_entry",
    "MEMORY_CORRUPT_THRESHOLD_BYTES",
    "read_memory_preferences",
    "read_memory_iterative",
    "read_memory_with_sufficiency_check",
    "CompactionResult",
    "LlmCall",
    "LlmCallError",
    "compact",
    "needs_compaction",
    "recent_episodes_text",
    "thread_tail_text",
    "forced_memory_tool",
    "strip_trigger_words",
    "ApplyReport",
    "KINDS",
    "MemoryGate",
    "ReflectionAdd",
    "ReflectionParseError",
    "ReflectionResult",
    "SemanticEntry",
    "apply_reflection",
    "archive_episodes",
    "build_reflection_prompt",
    "parse_reflection",
    "render_core",
    "validate_entry",
    "COLLECT_VERSION",
    "LLM_VERSION",
    "apply_from_payloads",
    "build_collect_payload",
    "collect_new_episodes",
    "load_reflect_state",
    "save_reflect_state",
    "validate_llm_payload",
)

_REMOVED_DREAM_REEXPORTS: tuple[str, ...] = (
    "read_global",
    "write_global",
    "read_global_summary",
    "DreamSelector",
    "Synthesizer",
)

_SUBMODULE_ALL_EXPECTED: dict[str, list[str]] = {
    "mltgnt.memory._commit": [],
    "mltgnt.memory._format": sorted(
        [
            "MEMORY_FORMAT_MARKER",
            "STORE_VERSION",
            "MemoryEntry",
            "MemoryFormatError",
            "MemoryRef",
            "assemble_entries_text",
            "display_entry_minute",
            "entry_from_json",
            "entry_to_json",
            "ensure_store_version",
            "format_timestamp",
            "parse_jsonl",
            "parse_timestamp",
            "require_store_version",
            "serialize_entry",
        ]
    ),
    "mltgnt.memory._iterative": [],
    "mltgnt.memory._sufficiency": [],
    "mltgnt.memory.compaction": ["LlmCallError"],
    "mltgnt.memory.context": [],
    "mltgnt.memory.core_render": ["render_core"],
    "mltgnt.memory.dream": [
        "DreamSection",
        "DreamSummary",
        "read_dream",
        "write_dream",
    ],
    "mltgnt.memory.dream._format": [],
    "mltgnt.memory.dream.api": [],
    "mltgnt.memory.dream.selector": [],
    "mltgnt.memory.dream.synthesizer": [],
    "mltgnt.memory.reflect_job": [
        "COLLECT_VERSION",
        "LLM_VERSION",
        "apply_from_payloads",
        "build_collect_payload",
        "collect_new_episodes",
        "load_reflect_state",
        "validate_llm_payload",
    ],
    "mltgnt.memory.reflection": ["ReflectionParseError"],
    "mltgnt.memory.semantic": ["KINDS", "SemanticStore"],
    "mltgnt.memory.tools": ["MigrationGuardedMemoryToolExecutor", "build_memory_gate"],
}

_DELETED_DEFINITIONS: tuple[tuple[str, str], ...] = (
    ("mltgnt.memory.compaction", "CompactionResult"),
    ("mltgnt.memory.compaction", "PromoteCandidate"),
    ("mltgnt.memory.compaction", "extract_promote_candidates"),
    ("mltgnt.memory.compaction", "needs_compaction"),
    ("mltgnt.memory.compaction", "compact"),
    ("mltgnt.memory.compaction", "LlmCall"),
    ("mltgnt.memory._iterative", "SearchResult"),
    ("mltgnt.memory.dream.api", "read_dream_summary"),
    ("mltgnt.memory.dream.api", "write_global"),
    ("mltgnt.memory.dream.api", "read_global_summary"),
    ("mltgnt.memory.reflection", "build_reflection_prompt"),
)

_HOST_USED_IMPORTS: tuple[tuple[str, str], ...] = (
    ("mltgnt.memory", "MEMORY_DEDUPE_SCAN_BYTES"),
    ("mltgnt.memory", "MEMORY_DEDUPE_SCAN_LINES"),
    ("mltgnt.memory", "MEMORY_TOOL_SPECS"),
    ("mltgnt.memory", "MemoryEntry"),
    ("mltgnt.memory", "MemoryToolExecutor"),
    ("mltgnt.memory", "MigrationGuardedMemoryToolExecutor"),
    ("mltgnt.memory", "SemanticStore"),
    ("mltgnt.memory.api", ""),
    ("mltgnt.memory", "append_memory_entry"),
    ("mltgnt.memory", "append_turn_episodes"),
    ("mltgnt.memory", "assemble_entries_text"),
    ("mltgnt.memory", "build_memory_context"),
    ("mltgnt.memory", "build_memory_gate"),
    ("mltgnt.memory", "memory_file_path"),
    ("mltgnt.memory", "parse_jsonl"),
    ("mltgnt.memory", "persona_memory_lock"),
    ("mltgnt.memory", "read_memory_by_relevance"),
    ("mltgnt.memory", "read_memory_tail_text"),
    ("mltgnt.memory", "serialize_entry"),
    ("mltgnt.memory", "tail_utf8_bytes"),
    ("mltgnt.memory.turn_records", ""),
    ("mltgnt.memory.api", "_sync_chroma_entry"),
    ("mltgnt.memory.archive", "archive_episodes"),
    ("mltgnt.memory.core_render", "render_core"),
    ("mltgnt.memory.episodes", "append_turn_episodes"),
    ("mltgnt.memory.reflect_job", "COLLECT_VERSION"),
    ("mltgnt.memory.reflect_job", "LLM_VERSION"),
    ("mltgnt.memory.reflect_job", "apply_from_payloads"),
    ("mltgnt.memory.reflect_job", "build_collect_payload"),
    ("mltgnt.memory.reflect_job", "collect_new_episodes"),
    ("mltgnt.memory.reflect_job", "load_reflect_state"),
    ("mltgnt.memory.reflect_job", "validate_llm_payload"),
    ("mltgnt.memory.semantic", "KINDS"),
    ("mltgnt.memory.semantic", "SemanticStore"),
    ("mltgnt.memory.tools", "MigrationGuardedMemoryToolExecutor"),
    ("mltgnt.memory.tools", "build_memory_gate"),
    ("mltgnt.memory.triggers", "forced_memory_tool"),
    ("mltgnt.memory.triggers", "strip_trigger_words"),
    ("mltgnt.memory.turn_records", "DIRECT_DEDUPE_PREFIX"),
    ("mltgnt.memory.turn_records", "LEGACY_DIRECT_DEDUPE_PREFIX"),
    ("mltgnt.memory.turn_records", "LEGACY_OBSERVE_SOURCE_TAG"),
    ("mltgnt.memory.turn_records", "TOOL_TRACE_RESULT_MAX_CHARS"),
    ("mltgnt.memory.turn_records", "format_tool_trace_block"),
    ("mltgnt.memory.turn_records", "observe_dedupe_key"),
)


@pytest.mark.parametrize("name", _REMOVED_MEMORY_REEXPORTS)
def test_removed_memory_reexport_not_importable(name: str) -> None:
    """Issue #8630: names dropped from ``mltgnt.memory`` raise on import."""
    with pytest.raises(ImportError):
        exec(f"from mltgnt.memory import {name}")  # noqa: S102


@pytest.mark.parametrize("name", _REMOVED_DREAM_REEXPORTS)
def test_removed_dream_reexport_not_importable(name: str) -> None:
    """Issue #8630: names dropped from ``mltgnt.memory.dream`` raise on import."""
    with pytest.raises(ImportError):
        exec(f"from mltgnt.memory.dream import {name}")  # noqa: S102


@pytest.mark.parametrize(
    ("module_path", "expected"),
    list(_SUBMODULE_ALL_EXPECTED.items()),
)
def test_submodule_all_matches_design(module_path: str, expected: list[str]) -> None:
    """Issue #8630: submodule ``__all__`` matches the design table."""
    mod = importlib.import_module(module_path)
    assert sorted(getattr(mod, "__all__", [])) == sorted(expected)


@pytest.mark.parametrize(("module_path", "name"), _DELETED_DEFINITIONS)
def test_deleted_definitions_not_importable(module_path: str, name: str) -> None:
    """Issue #8630: removed defs are not importable from their defining module."""
    with pytest.raises(ImportError):
        exec(f"from {module_path} import {name}")  # noqa: S102


def test_compaction_llm_call_error_still_importable() -> None:
    """Issue #8630: ``LlmCallError`` remains on the compaction module."""
    from mltgnt.memory.compaction import LlmCallError  # noqa: F401


@pytest.mark.parametrize(("module_path", "attr_name"), _HOST_USED_IMPORTS)
def test_host_used_names_importable(module_path: str, attr_name: str) -> None:
    """Issue #8630: integration import paths used by downstream hosts stay valid."""
    mod = importlib.import_module(module_path)
    if not attr_name:
        return
    getattr(mod, attr_name)

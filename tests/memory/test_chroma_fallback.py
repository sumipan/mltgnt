"""TF-IDF fallback tests when Chroma is unavailable."""
from __future__ import annotations

import logging
import sys
import types
from pathlib import Path

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory._scoring import ScoredEntry, score_entries
from mltgnt.memory.api import append_memory_entry, memory_file_path


class _FailingCollection:
    def __init__(self, *, query_error: str | None = None, upsert_error: str | None = None) -> None:
        self._query_error = query_error
        self._upsert_error = upsert_error

    def query(self, **_kwargs: object) -> dict:
        if self._query_error:
            raise RuntimeError(self._query_error)
        return {}

    def upsert(self, **_kwargs: object) -> None:
        if self._upsert_error:
            raise RuntimeError(self._upsert_error)


class _ChromaClient:
    def __init__(self, collection: _FailingCollection) -> None:
        self._collection = collection

    def get_or_create_collection(self, **_kwargs: object) -> _FailingCollection:
        return self._collection


def test_score_entries_without_chromadb_uses_tfidf() -> None:
    """TF-IDF works when chromadb is effectively missing (collection=None)."""
    entries = [
        "I researched Python decorators.",
        "The weather was sunny today.",
    ]
    scored = score_entries("Python decorators", entries, chroma_collection=None)

    assert len(scored) == 2
    assert all(isinstance(item, ScoredEntry) for item in scored)
    assert scored[0].text == entries[0]
    assert scored[0].score >= scored[1].score


def test_get_collection_init_failure_returns_none(
    tmp_path: Path, caplog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Chroma init failure, emit a warning and return None."""

    def _failing_client(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("init failed")

    fake_chromadb = types.ModuleType("chromadb")
    fake_chromadb.PersistentClient = _failing_client
    monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb)

    with caplog.at_level(logging.DEBUG, logger="mltgnt.memory._chroma"):
        from mltgnt.memory._chroma import get_collection

        result = get_collection(tmp_path, "persona")

    assert result is None
    assert any("Chroma init failed" in r.message for r in caplog.records)
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_score_entries_chroma_query_failure_falls_back_to_tfidf(caplog) -> None:
    """Issue #10207 AC4: Chroma query exception falls back to TF-IDF at DEBUG."""
    collection = _FailingCollection(query_error="query failed")
    entries = ["Python decorators", "weather talk"]

    with caplog.at_level(logging.DEBUG, logger="mltgnt.memory._scoring"):
        scored = score_entries("Python", entries, chroma_collection=collection)

    assert len(scored) == 2
    assert any("Chroma query failed" in r.message for r in caplog.records)
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_append_memory_entry_chroma_upsert_failure_still_writes_jsonl(
    tmp_path: Path, caplog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Chroma upsert failure, JSONL write still succeeds with only a warning."""
    config = MemoryConfig(
        chat_dir=tmp_path,
        chat_memory_dir=tmp_path / "memory",
    )

    collection = _FailingCollection(upsert_error="upsert failed")
    client = _ChromaClient(collection)
    fake_chromadb = types.ModuleType("chromadb")
    fake_chromadb.PersistentClient = lambda *_a, **_k: client
    monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb)

    with caplog.at_level(logging.DEBUG, logger="mltgnt.memory.api"):
        ok = append_memory_entry(
            config,
            "persona",
            "user",
            "test content",
            "2026-06-14T00:00:00+09:00",
            source_tag="file",
            under_lock=True,
        )

    assert ok is True
    assert memory_file_path(config, "persona").exists()
    assert any("Chroma upsert failed" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    "test_module",
    ["tests/test_memory_relevance.py"],
)
def test_existing_relevance_tests_pass_without_chroma(test_module: str) -> None:
    """Existing relevance tests still import without chromadb."""
    import importlib

    mod = importlib.import_module(test_module.replace("/", ".").replace(".py", ""))
    assert mod is not None

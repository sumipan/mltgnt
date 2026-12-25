"""score_entries: ordering, bounds, degenerate inputs, Chroma branch."""
from __future__ import annotations

from typing import Any

from mltgnt.memory.scoring import ScoredEntry, score_entries

ENTRIES = [
    "weather forecast for tomorrow",
    "python unit testing with pytest fixtures",
    "grocery list: milk and eggs",
]


class _Collection:
    """Stand-in for chromadb.Collection.query."""

    def __init__(self, result: dict[str, Any] | None = None, error: Exception | None = None):
        self._result = result
        self._error = error

    def query(self, **kwargs: Any) -> dict[str, Any]:
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


def test_tfidf_order_and_bounds() -> None:
    out = score_entries("pytest fixtures for python testing", ENTRIES)
    assert all(isinstance(s, ScoredEntry) for s in out)
    assert sorted(s.text for s in out) == sorted(ENTRIES)
    scores = [s.score for s in out]
    assert scores == sorted(scores, reverse=True)
    assert all(isinstance(x, float) and 0.0 <= x <= 1.0 + 1e-9 for x in scores)
    assert out[0].text == ENTRIES[1]
    assert out[0].score > out[-1].score


def test_degenerate_inputs() -> None:
    assert score_entries("anything", []) == []
    unrelated = score_entries("\u3042\u3044\u3046\u3048\u304a", ENTRIES)
    assert [s.score for s in unrelated] == [0.0] * len(ENTRIES)
    empty_query = score_entries("", ENTRIES)
    assert sorted(s.text for s in empty_query) == sorted(ENTRIES)
    assert [s.score for s in empty_query] == [0.0] * len(ENTRIES)


def test_chroma_branch_filters_dedupes_and_sorts() -> None:
    col = _Collection({
        "documents": [[ENTRIES[0], "not an entry", ENTRIES[1], ENTRIES[0]]],
        "distances": [[0.6, 0.0, 0.1, 0.2]],
    })
    out = score_entries("q", ENTRIES, chroma_collection=col)  # type: ignore[arg-type]
    assert [s.text for s in out] == [ENTRIES[1], ENTRIES[0]]
    assert out[0].score > out[1].score


def test_chroma_error_falls_back_to_tfidf() -> None:
    col = _Collection(error=RuntimeError("down"))
    out = score_entries("pytest fixtures", ENTRIES, chroma_collection=col)  # type: ignore[arg-type]
    assert sorted(s.text for s in out) == sorted(ENTRIES)
    assert out[0].text == ENTRIES[1]


def test_chroma_without_matching_documents_falls_back() -> None:
    for result in (
        {"documents": [["unrelated"]], "distances": [[0.1]]},
        {"documents": [[]], "distances": [[]]},
    ):
        out = score_entries(
            "pytest fixtures", ENTRIES, chroma_collection=_Collection(result)  # type: ignore[arg-type]
        )
        assert sorted(s.text for s in out) == sorted(ENTRIES)
        assert out[0].text == ENTRIES[1]

"""call_llm forwards either one engine/model pair or a whole route."""

from __future__ import annotations

import ghdag.llm
import pytest

from mltgnt.bridges.llm_adapter import call_llm


@pytest.fixture
def calls(monkeypatch):
    recorded: list[tuple[tuple, dict]] = []

    def fake(*args, **kwargs):
        recorded.append((args, kwargs))
        return "result"

    monkeypatch.setattr(ghdag.llm, "call", fake)
    return recorded


def test_engine_and_model_become_single_route(calls):
    call_llm("p", engine="e", model="")
    assert calls == [(("p",), {"route": [("e", None)], "timeout": 120})]


def test_route_is_forwarded_with_timeout(calls):
    call_llm("p", route=[("a", "x"), ("b", None)], timeout=600)
    assert calls == [(("p",), {"route": [("a", "x"), ("b", None)], "timeout": 600})]


def test_route_with_engine_is_type_error(calls):
    with pytest.raises(TypeError):
        call_llm("p", engine="e", route=[("a", None)])
    assert calls == []

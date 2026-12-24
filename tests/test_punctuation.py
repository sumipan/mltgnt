import pytest

from mltgnt._punctuation import (
    is_close_bracket,
    is_comma,
    is_full_stop,
    is_middle_dot,
    is_open_bracket,
)
from mltgnt.agent.deterministic_gate import extract_artifact_references
from mltgnt.patrol.contract import Reply, parse_reply
from mltgnt.skill.catalog import _first_sentence
from mltgnt.skill.declarations import _match_declaration_line, declaration_line_re


@pytest.mark.parametrize(
    ("fn", "yes", "no"),
    [
        (is_comma, ",\u3001\u060c", "."),
        (is_full_stop, ".\u3002\u06d4", ","),
        (is_open_bracket, "\uff08", "\uff09"),
        (is_close_bracket, "\uff09", "\uff08"),
        (is_middle_dot, "\u30fb", "."),
    ],
)
def test_predicates(fn, yes, no):
    assert all(fn(c) for c in yes)
    assert not any(fn(c) for c in no)
    assert not fn("ab") and not fn("")


@pytest.mark.parametrize("sep", ["\u3001", "\u060c"])
def test_patrol_separator(sep):
    r = parse_reply(f"PATROL_TARGETS: a{sep}b\nbody", ("a", "b"), 100)
    assert isinstance(r, Reply) and r.targets == ("a", "b")


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("A\u3002B", "A\u3002"),
        ("A\u06d4B", "A\u06d4"),
        ("A b. C", "A b."),
    ],
)
def test_first_sentence(text, want):
    assert _first_sentence(text) == want


@pytest.mark.parametrize("tail", ["\uff08x", "\u300cx", "\u3002", "\u060c"])
def test_url_cut(tail):
    assert extract_artifact_references(f"see https://h/p{tail}") == ("https://h/p",)


def test_url_keeps_ascii_braces():
    assert extract_artifact_references("https://h/{id}/x") == ("https://h/{id}/x",)


@pytest.mark.parametrize(
    "line",
    ["\u30fb NAME\uff1a v", "1\u3001 NAME: v", "1\u060c NAME: v"],
)
def test_declaration_line(line):
    assert _match_declaration_line(declaration_line_re(["NAME"]), line) == ("NAME", "v")

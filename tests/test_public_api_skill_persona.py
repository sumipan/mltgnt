from __future__ import annotations

import importlib
import typing

import pytest

from mltgnt.persona.frontmatter import split_yaml_frontmatter
from mltgnt.routing import SpacePersonaEntry
from mltgnt.routing.channel_router import find_observers_in_space, resolve_persona

PUBLIC_NAMES = {
    "mltgnt.skill.signals": [
        "SignalSplit",
        "StatusSplit",
        "format_status_line",
        "split_signals",
        "split_status_lines",
    ],
    "mltgnt.conversation.migrate": ["MigrateReport", "migrate_stores"],
    "mltgnt.routing.channel_router": ["find_observers_in_space", "resolve_persona"],
    "mltgnt.persona.frontmatter": ["split_yaml_frontmatter"],
}


@pytest.mark.parametrize(
    ("module", "name"),
    [(m, n) for m, names in PUBLIC_NAMES.items() for n in names],
)
def test_name_in_all_and_reachable(module: str, name: str) -> None:
    mod = importlib.import_module(module)
    assert name in mod.__all__
    assert getattr(mod, name) is not None


def test_frontmatter_invalid_yaml_returns_none_meta() -> None:
    assert split_yaml_frontmatter("---\nkey: [\n---\nbody") == (None, "body")


def test_frontmatter_plain_text() -> None:
    assert split_yaml_frontmatter("plain") == ({}, "plain")


def test_frontmatter_return_annotation_admits_none() -> None:
    ret = typing.get_type_hints(split_yaml_frontmatter)["return"]
    first = typing.get_args(ret)[0]
    assert type(None) in typing.get_args(first)


PERSONA_MAP = {
    "s1": [
        SpacePersonaEntry(name="alice", role="primary", nickname="ally"),
        SpacePersonaEntry(name="bob", role="secondary", nickname="bobby"),
    ]
}


def _resolve(text: str, conversation_id: str | None = "c1", pinned: dict[str, str] | None = None):
    return resolve_persona(
        text,
        space_id="s1",
        conversation_id=conversation_id,
        persona_map=PERSONA_MAP,
        pinned_personas=pinned or {},
    )


def test_resolve_persona_nickname_wins_over_pin() -> None:
    assert _resolve("hi bobby", pinned={"c1": "alice"}) == "bob"


def test_resolve_persona_pinned() -> None:
    assert _resolve("hello", pinned={"c1": "bob"}) == "bob"


def test_resolve_persona_primary() -> None:
    assert _resolve("hello") == "alice"


def test_resolve_persona_unknown_space_is_none() -> None:
    assert (
        resolve_persona(
            "hello",
            space_id="other",
            conversation_id=None,
            persona_map=PERSONA_MAP,
            pinned_personas={},
        )
        is None
    )


def test_find_observers_excludes_responder() -> None:
    assert find_observers_in_space("s1", "alice", PERSONA_MAP) == ["bob"]
    assert find_observers_in_space("s1", None, PERSONA_MAP) == ["alice", "bob"]
    assert find_observers_in_space("missing", "alice", PERSONA_MAP) == []

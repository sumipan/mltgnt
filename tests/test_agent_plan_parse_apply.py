"""parse_plan rejections and defaults, and Plan.apply."""
from __future__ import annotations

import json

import pytest

from mltgnt.agent import parse_plan
from mltgnt.agent.plan import Plan, PlanItem


def _plan(*items: dict) -> str:
    return json.dumps({"items": list(items)})


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        ("no json here", "no JSON object"),
        ('{"items": [oops]}', "not valid JSON"),
        ("[1, 2]", "no JSON object|must be an object"),
        ('{"title": "x"}', "non-empty list"),
        ('{"items": "x"}', "non-empty list"),
        ('{"items": []}', "non-empty list"),
        (_plan("x"), "must be an object"),
        (_plan({"title": "t"}), "id must be"),
        (_plan({"id": "  ", "title": "t"}), "id must be"),
        (_plan({"id": 1, "title": "t"}), "id must be"),
        (_plan({"id": "a", "title": "t"}, {"id": "a", "title": "u"}), "duplicate plan item id"),
        (_plan({"id": "a"}), "title must be"),
        (_plan({"id": "a", "title": ""}), "title must be"),
        (_plan({"id": "a", "title": 3}), "title must be"),
        (_plan({"id": "a", "title": "t", "depends": "b"}), "depends must be"),
        (_plan({"id": "a", "title": "t", "depends": [1]}), "depends must be"),
        (_plan({"id": "a", "title": "t", "depends": ["a"]}), "depends on itself"),
        (_plan({"id": "a", "title": "t", "depends": ["zz"]}), "unknown id"),
        (
            _plan(
                {"id": "a", "title": "t", "depends": ["b"]},
                {"id": "b", "title": "u", "depends": ["a"]},
            ),
            "cycle",
        ),
        (
            _plan(
                {"id": "a", "title": "t", "depends": []},
                {"id": "b", "title": "u", "depends": ["c"]},
                {"id": "c", "title": "v", "depends": ["b"]},
            ),
            "cycle",
        ),
    ],
)
def test_parse_plan_rejects_contract_violations(raw: str, fragment: str) -> None:
    with pytest.raises(ValueError, match=fragment):
        parse_plan(raw)


def test_parse_plan_defaults_and_explicit_depends() -> None:
    plan = parse_plan(
        "Here is the plan:\n"
        + _plan(
            {"id": "a", "title": "first"},
            {"id": "b", "title": "second"},
            {"id": "c", "title": "third", "depends": ["d"]},
            {"id": "d", "title": "fourth", "depends": []},
        )
    )
    assert [i.id for i in plan.items] == ["a", "b", "c", "d"]
    assert [i.depends for i in plan.items] == [[], ["a"], ["d"], []]
    assert all(i.status == "pending" and i.note == "" for i in plan.items)
    assert plan.progress() == (0, 4)


def _fresh() -> Plan:
    return Plan(items=[PlanItem(id="a", title="A"), PlanItem(id="b", title="B")])


def test_apply_sets_status_and_note() -> None:
    plan = _fresh()
    plan.apply([{"id": "a", "status": "done", "note": "ok"}, {"id": "b", "status": "blocked"}])
    assert (plan.items[0].status, plan.items[0].note) == ("done", "ok")
    assert (plan.items[1].status, plan.items[1].note) == ("blocked", "")
    assert plan.progress() == (1, 2)


def test_apply_ignores_non_string_note_but_applies_status() -> None:
    plan = _fresh()
    plan.apply([{"id": "a", "status": "done", "note": 5}])
    assert (plan.items[0].status, plan.items[0].note) == ("done", "")


@pytest.mark.parametrize(
    "updates",
    [
        "not a list",
        {"id": "a", "status": "done"},
        None,
        ["a", 3, None],
        [{"id": "zz", "status": "done"}],
        [{"status": "done"}],
        [{"id": "a", "status": "finished"}],
        [{"id": "a"}],
        [{"id": "a", "status": 1, "note": "x"}],
    ],
)
def test_apply_leaves_plan_unchanged_for_invalid_updates(updates: object) -> None:
    plan = _fresh()
    plan.apply(updates)
    assert plan == _fresh()


def test_apply_skips_invalid_entry_and_continues() -> None:
    plan = _fresh()
    plan.apply([{"id": "zz", "status": "done"}, "x", {"id": "b", "status": "done"}])
    assert [i.status for i in plan.items] == ["pending", "done"]

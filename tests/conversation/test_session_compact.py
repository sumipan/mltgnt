"""Session log compaction behavior (#9380)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mltgnt.config import ConversationConfig


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    sessions_dir = tmp_path / "sessions"
    ledger_dir = tmp_path / "ledger"
    sessions_dir.mkdir()
    ledger_dir.mkdir()
    config = ConversationConfig(
        queue_dir=tmp_path / "queue",
        sessions_dir=sessions_dir,
        ledger_dir=ledger_dir,
        thread_index_dir=tmp_path / "thread-index",
        thread_persona_path=tmp_path / "thread-persona-map.jsonl",
        audit_path=tmp_path / "audit.jsonl",
    )
    import mltgnt.conversation as conversation
    import mltgnt.conversation.session_store as ss

    conversation.configure(config)
    prev_check = ss._resume_check
    ss.configure_resume_check(None)
    yield {"sessions": sessions_dir, "ledger": ledger_dir, "config": config}
    ss.configure_resume_check(prev_check)


def _turn(content: str, *, role: str = "user") -> dict:
    return {"kind": "turn", "role": role, "content": content, "ts": "2026-01-01T00:00:00+09:00"}


def _write_session(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
        encoding="utf-8",
    )


def test_compact_keeps_other_lines_in_order(isolated_store) -> None:
    from mltgnt.conversation import session_compact as sc
    from mltgnt.conversation import session_store as ss

    cid = "C1:1.0"
    entries = [
        _turn("t1"),
        _turn("t2"),
        _turn("t3"),
        {"role": "user", "content": "legacy"},
        _turn("t4"),
        _turn("t5"),
        _turn("t6"),
        {"kind": "note", "content": "x"},
        _turn("t7"),
        _turn("t8"),
    ]
    path = ss.session_path(cid)
    _write_session(path, entries)
    before = path.read_text(encoding="utf-8")

    llm_calls: list[str] = []

    def _llm(prompt: str) -> str:
        llm_calls.append(prompt)
        return "summary"

    result = sc.compact(cid, llm_call=_llm)
    assert llm_calls
    assert result.summary_chars == len("summary")

    loaded = ss.load_turns(cid)
    kinds_and_content = [
        (e.get("kind"), e.get("content"))
        for e in loaded
    ]
    assert kinds_and_content[0] == ("compacted", "summary")
    assert kinds_and_content[1] == (None, "legacy")
    assert [c for _, c in kinds_and_content[2:5]] == ["t4", "t5", "t6"]
    assert kinds_and_content[5] == ("note", "x")
    assert [c for _, c in kinds_and_content[6:]] == ["t7", "t8"]
    assert before != path.read_text(encoding="utf-8")


def test_append_compact_load_roundtrip(isolated_store) -> None:
    from mltgnt.conversation import session_compact as sc
    from mltgnt.conversation import session_store as ss

    cid = "C2:1.0"
    for i in range(9):
        ss.append_turn(cid, role="user", content=f"m{i + 1}")

    sc.compact(cid, llm_call=lambda _p: "S")
    loaded = ss.load_turns(cid)
    assert loaded[0]["kind"] == "compacted"
    assert loaded[0]["content"] == "S"
    assert loaded[0]["covered_turns"] == 4
    assert [t.get("content") for t in loaded[1:]] == [
        "m5",
        "m6",
        "m7",
        "m8",
        "m9",
    ]


def test_compact_skips_file_with_unreadable_lines(isolated_store) -> None:
    from mltgnt.conversation import session_compact as sc
    from mltgnt.conversation import session_store as ss

    cid = "C3:1.0"
    path = ss.session_path(cid)
    lines = [json.dumps(_turn(f"m{i}")) for i in range(1, 9)]
    lines.insert(4, "{broken")
    raw = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw, encoding="utf-8")

    called: list[str] = []

    def _llm(prompt: str) -> str:
        called.append(prompt)
        return "S"

    result = sc.compact(cid, llm_call=_llm)
    assert not called
    assert result.summary_chars == 0
    assert result.before_turns == result.after_turns
    assert path.read_text(encoding="utf-8") == raw
    audit = isolated_store["config"].audit_path
    assert not audit.exists()


def test_compact_audit_records_kept_other_lines(isolated_store) -> None:
    from mltgnt.conversation import session_compact as sc
    from mltgnt.conversation import session_store as ss

    cid = "C4:1.0"
    entries = [
        _turn("t1"),
        _turn("t2"),
        _turn("t3"),
        {"role": "user", "content": "legacy"},
        _turn("t4"),
        _turn("t5"),
        _turn("t6"),
        {"kind": "note", "content": "x"},
        _turn("t7"),
        _turn("t8"),
    ]
    _write_session(ss.session_path(cid), entries)

    sc.compact(cid, llm_call=lambda _p: "summary")

    audit = isolated_store["config"].audit_path
    records = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
    assert records[-1]["kept_other_lines"] == 2

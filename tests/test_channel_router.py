"""tests/test_channel_router.py

channel_router.py の移植テスト（Issue #284）。
detect_nickname 6 ケース + find_observers 4 ケース + resolve_responding_persona 11 ケース。
"""
from __future__ import annotations

from mltgnt.routing import ChannelPersonaEntry
from mltgnt.routing.channel_router import (
    detect_nickname,
    find_observers,
    resolve_responding_persona,
)

# ---------------------------------------------------------------------------
# テストフィクスチャ
# ---------------------------------------------------------------------------

CHANNEL = "C_TEST"

def _make_map(*entries: ChannelPersonaEntry) -> dict[str, list[ChannelPersonaEntry]]:
    return {CHANNEL: list(entries)}


PERSONA_T = ChannelPersonaEntry(name="persona_t", role="primary", nickname="persona_t")
PERSONA_L  = ChannelPersonaEntry(name="persona_l", role="secondary", nickname="persona_l")
PERSONA_F = ChannelPersonaEntry(name="persona_f", role="secondary", nickname="persona_f")

CHANNEL_MAP_MULTI = _make_map(PERSONA_T, PERSONA_L, PERSONA_F)
CHANNEL_MAP_PRIMARY_ONLY = _make_map(PERSONA_T)


# ---------------------------------------------------------------------------
# detect_nickname のテスト（6 ケース）
# ---------------------------------------------------------------------------

def test_detect_nickname_match():
    result = detect_nickname("persona_tお願い", [PERSONA_T, PERSONA_L])
    assert result == "persona_t"


def test_detect_nickname_first_wins():
    result = detect_nickname("persona_tpersona_l", [PERSONA_T, PERSONA_L])
    assert result == "persona_t"


def test_detect_nickname_no_match():
    result = detect_nickname("おはよう", [PERSONA_T, PERSONA_L])
    assert result is None


def test_detect_nickname_empty_text():
    result = detect_nickname("", [PERSONA_T])
    assert result is None


def test_detect_nickname_empty_entries():
    result = detect_nickname("persona_t", [])
    assert result is None


def test_detect_nickname_empty_nickname_entry():
    entry = ChannelPersonaEntry(name="X", role="primary", nickname="")
    result = detect_nickname("何か", [entry])
    assert result is None


# ---------------------------------------------------------------------------
# find_observers のテスト（4 ケース）
# ---------------------------------------------------------------------------

def test_find_observers_excludes_responder():
    result = find_observers("C_TEST", "persona_t", CHANNEL_MAP_MULTI)
    assert result == ["persona_l", "persona_f"]


def test_find_observers_none_responder_returns_all():
    result = find_observers("C_TEST", None, CHANNEL_MAP_MULTI)
    assert result == ["persona_t", "persona_l", "persona_f"]


def test_find_observers_unknown_channel_returns_empty():
    result = find_observers("C_UNKNOWN", "persona_t", CHANNEL_MAP_MULTI)
    assert result == []


def test_find_observers_single_responder_returns_empty():
    result = find_observers("C_TEST", "persona_t", CHANNEL_MAP_PRIMARY_ONLY)
    assert result == []


# ---------------------------------------------------------------------------
# resolve_responding_persona のテスト（AC#1〜#10, #12 の 11 ケース）
# ---------------------------------------------------------------------------

def test_nickname_overrides_thread_fixed():
    thread_ts = "1000.0000"
    thread_persona_map = {f"{CHANNEL}:{thread_ts}": "persona_t"}
    result = resolve_responding_persona(
        channel=CHANNEL,
        text="persona_l、これ調べて",
        thread_ts=thread_ts,
        channel_map=CHANNEL_MAP_MULTI,
        thread_persona_map=thread_persona_map,
    )
    assert result == "persona_l"


def test_thread_fixed_without_nickname():
    thread_ts = "1000.0000"
    thread_persona_map = {f"{CHANNEL}:{thread_ts}": "persona_t"}
    result = resolve_responding_persona(
        channel=CHANNEL,
        text="ありがとう",
        thread_ts=thread_ts,
        channel_map=CHANNEL_MAP_MULTI,
        thread_persona_map=thread_persona_map,
    )
    assert result == "persona_t"


def test_nickname_switch_updates_fixed():
    thread_ts = "1000.0000"
    thread_persona_map = {f"{CHANNEL}:{thread_ts}": "persona_l"}
    result = resolve_responding_persona(
        channel=CHANNEL,
        text="続きお願い",
        thread_ts=thread_ts,
        channel_map=CHANNEL_MAP_MULTI,
        thread_persona_map=thread_persona_map,
    )
    assert result == "persona_l"


def test_new_thread_nickname():
    result = resolve_responding_persona(
        channel=CHANNEL,
        text="persona_f、確認して",
        thread_ts="2000.0000",
        channel_map=CHANNEL_MAP_MULTI,
        thread_persona_map={},
    )
    assert result == "persona_f"


def test_new_thread_primary_fallback():
    result = resolve_responding_persona(
        channel=CHANNEL,
        text="おはよう",
        thread_ts="2000.0000",
        channel_map=CHANNEL_MAP_MULTI,
        thread_persona_map={},
    )
    assert result == "persona_t"


def test_unknown_nickname_fallback():
    thread_ts = "3000.0000"
    thread_persona_map = {f"{CHANNEL}:{thread_ts}": "persona_t"}
    result = resolve_responding_persona(
        channel=CHANNEL,
        text="ガチコマ、よろしく",
        thread_ts=thread_ts,
        channel_map=CHANNEL_MAP_MULTI,
        thread_persona_map=thread_persona_map,
    )
    assert result == "persona_t"


def test_unknown_nickname_fallback_no_thread():
    result = resolve_responding_persona(
        channel=CHANNEL,
        text="ガチコマ、よろしく",
        thread_ts=None,
        channel_map=CHANNEL_MAP_MULTI,
        thread_persona_map={},
    )
    assert result == "persona_t"


def test_partial_nickname_match():
    result = resolve_responding_persona(
        channel=CHANNEL,
        text="persona_tpersona_lの話",
        thread_ts=None,
        channel_map=CHANNEL_MAP_MULTI,
        thread_persona_map={},
    )
    assert result == "persona_t"


def test_unknown_channel():
    result = resolve_responding_persona(
        channel="C_UNKNOWN",
        text="persona_l、これ調べて",
        thread_ts=None,
        channel_map=CHANNEL_MAP_MULTI,
        thread_persona_map={},
    )
    assert result is None


def test_primary_only_channel_unchanged():
    result = resolve_responding_persona(
        channel=CHANNEL,
        text="おはよう",
        thread_ts=None,
        channel_map=CHANNEL_MAP_PRIMARY_ONLY,
        thread_persona_map={},
    )
    assert result == "persona_t"


def test_primary_only_channel_with_thread_fixed():
    thread_ts = "4000.0000"
    thread_persona_map = {f"{CHANNEL}:{thread_ts}": "persona_t"}
    result = resolve_responding_persona(
        channel=CHANNEL,
        text="続きよろしく",
        thread_ts=thread_ts,
        channel_map=CHANNEL_MAP_PRIMARY_ONLY,
        thread_persona_map=thread_persona_map,
    )
    assert result == "persona_t"


def test_thread_fixed_persona_not_in_channel_falls_through_to_primary():
    """thread_persona_map に記録された persona がそのチャンネルの entries にない場合は無視する。

    再現ケース: persona_gが別チャンネル(task-society)専属なのに C_TEST のスレッドに
    delegate 結果として書き込まれ、その後 C_TEST でpersona_gが応答してしまうバグ。
    """
    PERSONA_G = ChannelPersonaEntry(name="persona_g", role="primary", nickname="persona_g")
    persona_g_channel_map = {"C_TASK_SOCIETY": [PERSONA_G]}
    merged_map = {**CHANNEL_MAP_MULTI, **persona_g_channel_map}

    thread_ts = "5000.0000"
    # persona_gが C_TEST スレッドに誤って記録されたシナリオ
    thread_persona_map = {f"{CHANNEL}:{thread_ts}": "persona_g"}

    result = resolve_responding_persona(
        channel=CHANNEL,
        text="続きよろしく",
        thread_ts=thread_ts,
        channel_map=merged_map,
        thread_persona_map=thread_persona_map,
    )
    # persona_gは C_TEST の entries にいないので無視され、primary（persona_t）が返るべき
    assert result == "persona_t"

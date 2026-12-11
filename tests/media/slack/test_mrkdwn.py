"""mltgnt.media.slack.mrkdwn (#4029)."""

from __future__ import annotations

import re

from mltgnt.media.slack import mrkdwn

_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

# Issue #9560 — sample from a real Slack reply (bold, list, punctuation-adjacent code).
_REAL_REPLY_SAMPLE = (
    "**\u0444\u0438\u0436\u0433\u043c**\n"
    "- \u0447\u0439\u0443\n"
    "\u044b\u0434\u0436\u0445\u3002`--by human`\u043f\u0434\u0436\u0440\u0441\u3001"
    "\u0432\u043d\u3001`tools.gh`\u043f\u0441 `pr close` \u0430\u043e\u0431\u043a\u3001"
    "**#9531 \u0441\u0442\u0437\u044a\u0438\u043a\u0446**\u0445"
)


def _inline_code_neighbors_ok(text: str) -> bool:
    for m in _INLINE_CODE_RE.finditer(text):
        start, end = m.start(), m.end()
        before = text[start - 1] if start > 0 else None
        after = text[end] if end < len(text) else None
        for ch in (before, after):
            if ch is None:
                continue
            if ch.isspace() or ord(ch) < 128:
                continue
            return False
    return True


def test_basic_rules() -> None:
    text = "# Title\n**bold** and __under__ and ~~gone~~\n- item\n* star\n[site](https://example.test)"
    assert mrkdwn.markdown_to_mrkdwn(text) == (
        "*Title*\n*bold* and _under_ and ~gone~\n• item\n• star\n<https://example.test|site>"
    )


def test_code_is_preserved() -> None:
    text = "```python\n**x** [a](b)\n```\nuse `**y**` here"
    assert mrkdwn.markdown_to_mrkdwn(text) == "```\n**x** [a](b)\n```\nuse `**y**` here"


def test_table_becomes_bullets() -> None:
    text = "| a | b |\n|---|:-:|\n| 1 | 2 |\n|  |  |\nafter"
    assert mrkdwn.markdown_to_mrkdwn(text) == "• a / b\n• 1 / 2\nafter"


def test_wikilink_default_and_custom() -> None:
    assert mrkdwn.markdown_to_mrkdwn("see [[Note A|label]] and [[Note B]]") == "see label and Note B"
    got = mrkdwn.markdown_to_mrkdwn("[[Note A]]", wikilink=lambda target, label: f"<app://{target}|{label}>")
    assert got == "<app://Note A|Note A>"


def test_empty_and_empty_heading() -> None:
    assert mrkdwn.markdown_to_mrkdwn("   ") == ""
    assert mrkdwn.markdown_to_mrkdwn("#   \nx") == "#   \nx"


def test_normalize_markdown_residual() -> None:
    text = "## Head\n**b** *i* _u_\n- a\n1. one\n| x | y |\n|---|---|"
    assert mrkdwn.normalize_markdown_residual(text) == "Head\nb i u\n• a\n• one\n• x / y"
    assert mrkdwn.normalize_markdown_residual("") == ""
    assert mrkdwn.normalize_markdown_residual("#  \nz") == "#  \nz"


def test_code_pads_after_fullwidth_punctuation() -> None:
    """Issue #9560."""
    assert mrkdwn.markdown_to_mrkdwn("\u044b\u0434\u0436\u0445\u3002`--by human`\u043f\u0434\u0436") == (
        "\u044b\u0434\u0436\u0445\u3002 `--by human` \u043f\u0434\u0436"
    )
    assert mrkdwn.markdown_to_mrkdwn("\u0432\u043d\u3001`tools.gh`\u043f\u0441") == (
        "\u0432\u043d\u3001 `tools.gh` \u043f\u0441"
    )


def test_bold_close_pads_before_kana() -> None:
    """Issue #9560."""
    assert mrkdwn.markdown_to_mrkdwn("**\u044a\u0438\u043a\u0446**\u0445") == "*\u044a\u0438\u043a\u0446* \u0445"
    assert mrkdwn.markdown_to_mrkdwn("\u0442\u0437**\u044a\u0438\u043a\u0446**") == "\u0442\u0437 *\u044a\u0438\u043a\u0446*"


def test_italic_and_strike_pad_next_to_fullwidth() -> None:
    """Issue #9560."""
    assert mrkdwn.markdown_to_mrkdwn("~~\u044c\u0435~~\u3001") == "~\u044c\u0435~ \u3001"
    assert mrkdwn.markdown_to_mrkdwn("\u3002__\u0449\u044e__\u3001") == "\u3002 _\u0449\u044e_ \u3001"


def test_no_pad_next_to_space_edge_or_ascii() -> None:
    """Issue #9560."""
    assert mrkdwn.markdown_to_mrkdwn("a `x` b") == "a `x` b"
    assert mrkdwn.markdown_to_mrkdwn("(`x`)") == "(`x`)"
    assert mrkdwn.markdown_to_mrkdwn("`x`") == "`x`"
    assert mrkdwn.markdown_to_mrkdwn("**a**(b)") == "*a*(b)"
    unchanged = "\u043f\u3000`x`"
    assert mrkdwn.markdown_to_mrkdwn(unchanged) == unchanged


def test_code_block_content_unchanged() -> None:
    """Issue #9560."""
    text = "```\n**x**\u0441`y`\u3002\n```"
    assert mrkdwn.markdown_to_mrkdwn(text) == text


def test_idempotent() -> None:
    """Issue #9560."""
    once = mrkdwn.markdown_to_mrkdwn(_REAL_REPLY_SAMPLE)
    assert mrkdwn.markdown_to_mrkdwn(once) == once


def test_real_reply_sample() -> None:
    """Issue #9560."""
    got = mrkdwn.markdown_to_mrkdwn(_REAL_REPLY_SAMPLE)
    assert "**" not in got
    assert "\n- " not in got
    assert "\u2022 " in got
    assert _inline_code_neighbors_ok(got)

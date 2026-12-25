"""Behavior tests for Markdown -> Slack mrkdwn conversion."""

from __future__ import annotations

import pytest

from mltgnt.media.slack.mrkdwn import markdown_to_mrkdwn

A = "\u3042"


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        ("**b**", "*b*"),
        ("__i__", "_i_"),
        ("~~s~~", "~s~"),
        ("[t](http://x)", "<http://x|t>"),
        ("# H", "*H*"),
        ("### Deep heading", "*Deep heading*"),
        ("- a", "\u2022 a"),
        ("* a", "\u2022 a"),
        ("a\n  - nested", "a\n  \u2022 nested"),
    ],
)
def test_inline_formatting_headings_and_bullets(src, expected):
    assert markdown_to_mrkdwn(src) == expected


def test_multiple_bold_spans_on_one_line_are_all_converted():
    assert markdown_to_mrkdwn("**a** and **b**") == "*a* and *b*"


def test_formatting_inside_a_sentence_and_list_lines():
    src = "# Title\n\n- **x** item\n- ~~y~~ item"
    assert markdown_to_mrkdwn(src) == "*Title*\n\n\u2022 *x* item\n\u2022 ~y~ item"


def test_hash_without_space_is_not_a_heading():
    assert markdown_to_mrkdwn("#tag") == "#tag"


def test_dash_without_space_is_not_a_bullet():
    assert markdown_to_mrkdwn("-a") == "-a"


def test_inline_code_is_left_unconverted():
    assert markdown_to_mrkdwn("`**x**`") == "`**x**`"


def test_fenced_block_content_is_left_unconverted_and_language_dropped():
    src = "```py\n**y**\n```"
    assert markdown_to_mrkdwn(src) == "```\n**y**\n```"


def test_fenced_block_without_language_is_kept():
    assert markdown_to_mrkdwn("```\n# not heading\n```") == "```\n# not heading\n```"


def test_multiple_fenced_blocks_each_restored_in_place():
    src = "```py\n**a**\n```\n**b**\n```sh\n- c\n```"
    assert markdown_to_mrkdwn(src) == "```\n**a**\n```\n*b*\n```\n- c\n```"


def test_formatting_outside_code_converts_while_code_stays():
    assert markdown_to_mrkdwn("**b** `**c**`") == "*b* `**c**`"


def test_table_becomes_bullets_and_separator_row_is_dropped():
    src = "|a|b|\n|---|---|\n|1|2|"
    assert markdown_to_mrkdwn(src) == "\u2022 a / b\n\u2022 1 / 2"


def test_table_with_spaces_and_alignment_colons():
    src = "| a | b |\n| :--- | ---: |\n| 1 | 2 |"
    assert markdown_to_mrkdwn(src) == "\u2022 a / b\n\u2022 1 / 2"


def test_table_surrounded_by_text_keeps_the_text():
    src = "before\n\n|a|b|\n|---|---|\n|1|2|\n\nafter"
    assert markdown_to_mrkdwn(src) == "before\n\n\u2022 a / b\n\u2022 1 / 2\n\nafter"


def test_table_row_with_empty_cells_skips_them():
    assert markdown_to_mrkdwn("|a||b|") == "\u2022 a / b"


def test_table_row_with_only_empty_cells_is_dropped():
    assert markdown_to_mrkdwn("x\n|  |  |\ny") == "x\ny"


def test_single_pipe_line_is_not_a_table():
    assert markdown_to_mrkdwn("|a") == "|a"


def test_space_is_added_on_both_sides_of_bold_next_to_non_ascii():
    assert markdown_to_mrkdwn(f"{A}**b**{A}") == f"{A} *b* {A}"


def test_space_is_added_only_before_when_non_ascii_precedes_only():
    assert markdown_to_mrkdwn(f"{A}**b**.") == f"{A} *b*."


def test_space_is_added_only_after_when_non_ascii_follows_only():
    assert markdown_to_mrkdwn(f".**b**{A}") == f".*b* {A}"


def test_space_is_added_next_to_non_ascii_for_strike():
    assert markdown_to_mrkdwn(f"{A}~~s~~{A}") == f"{A} ~s~ {A}"


def test_inline_code_next_to_non_ascii_is_padded():
    assert markdown_to_mrkdwn(f"{A}`x`{A}") == f"{A} `x` {A}"


def test_inline_code_next_to_ascii_is_not_padded():
    assert markdown_to_mrkdwn("a`x`a") == "a`x`a"


def test_no_space_is_added_next_to_ascii():
    assert markdown_to_mrkdwn("a**b**a") == "a*b*a"


def test_no_extra_space_when_already_surrounded_by_spaces():
    assert markdown_to_mrkdwn("x **b** y") == "x *b* y"
    assert markdown_to_mrkdwn(f"{A} **b** {A}") == f"{A} *b* {A}"


def test_wikilink_callable_receives_target_and_label():
    calls = []

    def render(target, label):
        calls.append((target, label))
        return f"<{target}:{label}>"

    assert markdown_to_mrkdwn("[[T|L]]", wikilink=render) == "<T:L>"
    assert calls == [("T", "L")]


def test_wikilink_without_label_uses_target_as_label():
    def render(target, label):
        return f"{target}/{label}"

    assert markdown_to_mrkdwn("[[U]]", wikilink=render) == "U/U"


def test_wikilink_parts_are_stripped_before_the_call():
    def render(target, label):
        return f"{target}/{label}"

    assert markdown_to_mrkdwn("[[ T | L ]]", wikilink=render) == "T/L"


def test_wikilink_default_keeps_the_label():
    assert markdown_to_mrkdwn("[[T|L]]") == "L"


def test_wikilink_default_without_label_keeps_the_target():
    assert markdown_to_mrkdwn("see [[Page]] now") == "see Page now"


def test_wikilink_inside_code_is_not_rendered():
    out = markdown_to_mrkdwn("`[[T|L]]`", wikilink=lambda t, label: "X")
    assert out == "`[[T|L]]`"


@pytest.mark.parametrize("src", ["", " ", "\n\t \n"])
def test_empty_or_whitespace_input_returns_empty_string(src):
    assert markdown_to_mrkdwn(src) == ""


def test_none_input_returns_empty_string():
    assert markdown_to_mrkdwn(None) == ""  # type: ignore[arg-type]


def test_surrounding_whitespace_is_stripped():
    assert markdown_to_mrkdwn("\n\n  **b**  \n") == "*b*"

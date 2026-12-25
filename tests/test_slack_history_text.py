"""Tests for text extraction from Slack messages and blocks."""

from __future__ import annotations

from mltgnt.media.slack.history import (
    extract_text_from_blocks,
    extract_text_from_message,
    table_block_to_markdown,
)


def _raw(text: str) -> dict:
    return {"type": "raw_text", "text": text}


def _rich_cell(text: str) -> dict:
    return {
        "type": "rich_text",
        "elements": [{"type": "rich_text_section", "elements": [{"type": "text", "text": text}]}],
    }


def _table(rows: list) -> dict:
    return {"type": "table", "rows": rows}


# --- extract_text_from_blocks -------------------------------------------------


def test_blocks_rich_text_nested_with_link_url_only() -> None:
    blocks = [
        {
            "type": "rich_text",
            "elements": [
                {
                    "type": "rich_text_section",
                    "elements": [
                        {"type": "text", "text": "see "},
                        {"type": "link", "url": "https://example.com/a"},
                        {"type": "text", "text": " now"},
                    ],
                }
            ],
        }
    ]
    assert extract_text_from_blocks(blocks) == "see https://example.com/a now"


def test_blocks_link_text_preferred_over_url() -> None:
    blocks = [
        {
            "type": "rich_text",
            "elements": [{"type": "link", "text": "label", "url": "https://x.example"}],
        }
    ]
    assert extract_text_from_blocks(blocks) == "label"


def test_blocks_one_per_line_in_order_and_skips_unknown_and_empty() -> None:
    blocks = [
        {"type": "section", "text": {"type": "mrkdwn", "text": "first"}},
        {"type": "divider"},
        {"type": "section", "text": {"type": "mrkdwn", "text": "   "}},
        _table([[_raw("h")], [_raw("v")]]),
        {"type": "rich_text", "elements": [{"type": "text", "text": "last"}]},
    ]
    assert extract_text_from_blocks(blocks) == "first\n| h |\n| --- |\n| v |\nlast"


# --- table_block_to_markdown --------------------------------------------------


def test_table_header_separator_and_body() -> None:
    block = _table([[_raw("a"), _raw("b")], [_raw("1"), _raw("2")]])
    assert table_block_to_markdown(block) == "| a | b |\n| --- | --- |\n| 1 | 2 |"


def test_table_drops_empty_rows_and_pads_short_rows() -> None:
    block = _table(
        [
            [_raw("a"), _raw("b"), _raw("c")],
            [_raw(""), _raw("")],
            [_raw("1")],
        ]
    )
    assert table_block_to_markdown(block) == ("| a | b | c |\n| --- | --- | --- |\n| 1 |  |  |")


def test_table_escapes_pipe_and_newline() -> None:
    block = _table([[_raw("h")], [_raw("x|y\nz")]])
    assert table_block_to_markdown(block) == "| h |\n| --- |\n| x\\|y<br>z |"


def test_table_accepts_rich_text_cells() -> None:
    block = _table([[_rich_cell("h1"), _raw("h2")], [_raw("v1"), _rich_cell("v2")]])
    assert table_block_to_markdown(block) == "| h1 | h2 |\n| --- | --- |\n| v1 | v2 |"


def test_table_all_rows_empty_gives_empty_string() -> None:
    assert table_block_to_markdown(_table([[_raw("")], [_raw("")]])) == ""


# --- extract_text_from_message ------------------------------------------------

_BLOCKS = [{"type": "section", "text": {"text": "from blocks"}}]
_ATT_BLOCKS = [{"type": "section", "text": {"text": "from att blocks"}}]


def test_message_text_wins_over_lower_layers() -> None:
    msg = {
        "text": "plain",
        "blocks": _BLOCKS,
        "attachments": [{"blocks": _ATT_BLOCKS, "fallback": "fb"}],
    }
    assert extract_text_from_message(msg) == "plain"


def test_message_blocks_used_when_text_empty() -> None:
    msg = {
        "text": "  ",
        "blocks": _BLOCKS,
        "attachments": [{"blocks": _ATT_BLOCKS, "fallback": "fb"}],
    }
    assert extract_text_from_message(msg) == "from blocks"


def test_message_attachment_blocks_win_over_fallback() -> None:
    msg = {
        "text": "",
        "blocks": [{"type": "divider"}],
        "attachments": [{"blocks": _ATT_BLOCKS, "fallback": "fb"}],
    }
    assert extract_text_from_message(msg) == "from att blocks"


def test_message_attachment_fallback_text_pretext_order() -> None:
    assert extract_text_from_message({"attachments": [{"fallback": "fb", "text": "t", "pretext": "p"}]}) == "fb"
    assert extract_text_from_message({"attachments": [{"text": "t", "pretext": "p"}]}) == "t"
    assert extract_text_from_message({"attachments": [{"pretext": " p "}]}) == "p"


# --- malformed input ----------------------------------------------------------


def test_malformed_inputs_give_empty_string() -> None:
    assert extract_text_from_message("nope") == ""  # type: ignore[arg-type]
    assert extract_text_from_message(None) == ""  # type: ignore[arg-type]
    assert extract_text_from_message({"blocks": "x", "attachments": "y"}) == ""
    assert extract_text_from_message({"attachments": ["x", {"blocks": 3}]}) == ""
    assert extract_text_from_blocks("x") == ""
    assert extract_text_from_blocks(["x", 1, None]) == ""
    assert extract_text_from_blocks([{"type": "section", "text": "str"}]) == ""
    assert extract_text_from_blocks([{"type": "rich_text", "elements": "x"}]) == ""
    assert extract_text_from_blocks([{"type": "rich_text", "elements": ["x"]}]) == ""


def test_malformed_table_gives_empty_string() -> None:
    assert table_block_to_markdown("x") == ""  # type: ignore[arg-type]
    assert table_block_to_markdown({"type": "table", "rows": "x"}) == ""
    assert table_block_to_markdown({"type": "section", "rows": []}) == ""
    assert table_block_to_markdown(_table(["x", [None, {"type": "other"}]])) == ""
    assert extract_text_from_blocks([{"type": "table", "rows": {}}]) == ""

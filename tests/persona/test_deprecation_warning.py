"""v0.8.0: legacy FM keys are recorded in parse_fm unknown_keys."""

from mltgnt.persona.schema import parse_fm


def test_flat_chat_model_is_unknown_key():
    fm = parse_fm({"chat_model": "gpt-4", "persona": {"name": "t"}}, file_stem="t")
    assert any("chat_model" in key for key in fm.unknown_keys)


def test_flat_slack_is_unknown_key():
    fm = parse_fm({"slack": {"username": "bot"}, "persona": {"name": "t"}}, file_stem="t")
    assert any("slack" in key for key in fm.unknown_keys)


def test_ops_chat_model_is_unknown_key():
    fm = parse_fm(
        {"persona": {"name": "t"}, "ops": {"chat_model": "gpt-4"}},
        file_stem="t",
    )
    assert any("ops.chat_model" in key for key in fm.unknown_keys)


def test_clean_fm_validates():
    fm = parse_fm(
        {"persona": {"name": "t"}, "ops": {"engine": "claude", "model": "opus"}},
        file_stem="t",
    )
    assert fm.unknown_keys == []

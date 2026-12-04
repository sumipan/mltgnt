"""mltgnt.media._core.cancel (#4030)."""

from __future__ import annotations

from dataclasses import replace

from mltgnt.config.language import EN
from mltgnt.media._core.cancel import is_cancel_request


def test_is_cancel_request_uses_language_cancel_words() -> None:
    assert is_cancel_request("cancel")
    assert is_cancel_request("  STOP now")
    assert not is_cancel_request("please continue")
    assert not is_cancel_request("")
    pack = replace(EN, cancel_words=frozenset({"abort"}))
    assert is_cancel_request("Abort!", pack)
    assert not is_cancel_request("cancel", pack)

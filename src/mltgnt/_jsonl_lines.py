"""Split the text of a JSONL record file into numbered lines."""
from __future__ import annotations

__all__ = ["numbered_jsonl_lines"]


def numbered_jsonl_lines(text: str) -> list[tuple[int, str]]:
    """Return ``(line number from 1, line text)`` pairs of a JSONL record file.

    The newline character is the only separator. ``str.splitlines()`` must not
    be used on record files: it also splits on U+2028, U+2029, U+0085, a lone
    carriage return, form feed and other characters that ``json.dumps(...,
    ensure_ascii=False)`` writes raw inside a string, which would cut a valid
    record in two. One trailing carriage return is removed from each line so
    CRLF files read as before. Blank lines are kept so the numbers are the
    file line numbers.
    """
    pieces = text.split("\n")
    if pieces[-1] == "":
        pieces.pop()
    return [
        (number, piece[:-1] if piece.endswith("\r") else piece)
        for number, piece in enumerate(pieces, start=1)
    ]

"""Structured outcomes for skill and scheduler boundaries (Issue #9705)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from mltgnt.skill.declarations import DeclaredLine

_CODE_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_VALID_OUTCOMES = frozenset({"ok", "skipped", "failed"})


@dataclass(frozen=True)
class Outcome:
    outcome: str
    body: str = ""
    status: str | None = None
    code: str | None = None
    detail: str = ""
    declarations: tuple[DeclaredLine, ...] = ()

    def __post_init__(self) -> None:
        if self.outcome not in _VALID_OUTCOMES:
            raise ValueError(f"invalid outcome: {self.outcome!r}")
        if self.outcome == "ok":
            if self.code is not None:
                raise ValueError("ok outcome must not have code")
        else:
            if not self.code or not _CODE_RE.match(self.code):
                raise ValueError(f"invalid code for {self.outcome}: {self.code!r}")
            if self.body:
                raise ValueError(f"{self.outcome} outcome must not have body")

    @classmethod
    def ok(
        cls,
        body: str = "",
        *,
        status: str | None = None,
        declarations: tuple[DeclaredLine, ...] = (),
    ) -> Outcome:
        return cls(
            outcome="ok",
            body=body,
            status=status,
            declarations=declarations,
        )

    @classmethod
    def skipped(cls, code: str) -> Outcome:
        return cls(outcome="skipped", code=code)

    @classmethod
    def failed(cls, code: str, detail: str = "") -> Outcome:
        return cls(outcome="failed", code=code, detail=detail)

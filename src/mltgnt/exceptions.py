"""
mltgnt.exceptions — shared exception type hierarchy.

Design: diary Issue #1252
"""
from __future__ import annotations

__all__ = [
    "MltgntError",
    "ConfigError",
    "DependencyError",
]


class MltgntError(Exception):
    """mltgnt common base exception. Callers can catch MltgntError for all."""

    code = "MLTGNT_ERROR"

    def __init__(
        self,
        *args: object,
        code: str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(*args)
        self.code = code if code is not None else type(self).code
        self.hint = hint


class ConfigError(MltgntError):
    """Config file (YAML etc.) load / parse error."""

    code = "CONFIG_INVALID"


class DependencyError(MltgntError):
    """External dependency (callable, subprocess, API) call failure."""

    code = "DEPENDENCY_FAILED"

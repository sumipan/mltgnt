"""mltgnt.memory.compaction — LLM call errors retained for exception imports."""

from __future__ import annotations

from mltgnt.exceptions import MltgntError

__all__ = ["LlmCallError"]


class LlmCallError(MltgntError, RuntimeError):
    """Exception wrapping an error raised during llm_call."""

    code = "LLM_CALL_FAILED"

"""mltgnt.bridges.llm_adapter

L2 bridge: thin wrapper around ghdag.llm.call.
Isolates L3 (domain) from direct L0 (ghdag) dependency.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ghdag.llm import LLMResult


def call_llm(
    prompt: str,
    *,
    engine: str = "",
    model: str = "",
    timeout: int = 120,
    route: Sequence[tuple[str, str | None]] | None = None,
) -> "LLMResult":
    """Thin wrapper around ghdag.llm.call. L2 isolates the L0 dependency.

    Two forms:

    - ``engine=``/``model=``: forwards a single ``route`` candidate
      ``(engine, model or None)``; an empty ``model`` becomes ``None`` so ghdag
      selects the engine default.
    - ``route=``: a sequence of ``(engine, model or None)`` pairs tried in
      order, forwarded to ghdag as is. Mixing it with a non-empty ``engine`` or
      ``model`` raises ``TypeError``.

    Read the reply from ``.body``: the engine output adapter normalizes
    per-engine stdout formats there. Codex stdout is JSONL, so using
    ``.stdout`` as the reply would leak JSONL into Slack posts and persona
    memory.

    Returns:
        LLMResult. Body is .body (adapter-extracted); success is .ok.
        Use .stdout only when raw stdout is required.
    """
    from ghdag.llm import call

    if route is not None:
        if engine or model:
            raise TypeError("call_llm() takes route= or engine=/model=, not both")
        return call(prompt, route=list(route), timeout=timeout)
    return call(prompt, route=[(engine, model or None)], timeout=timeout)

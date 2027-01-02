"""
mltgnt.routing — space → persona routing (media-agnostic).

OSS split: receive persona_loader as a callable argument.

Design: Issue #118 §3 (T2) / #3285
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from typing import Callable, Literal

from mltgnt.exceptions import ConfigError, DependencyError

_log = logging.getLogger(__name__)

__all__ = [
    "SpacePersonaEntry",
    "load_channel_persona_map",
]


@dataclass
class SpacePersonaEntry:
    """Persona role within one space."""
    name: str
    role: Literal["primary", "secondary"]
    nickname: str  # call name (use persona.name when slack_nickname is None)

    def __post_init__(self) -> None:
        if self.role not in ("primary", "secondary"):
            raise ConfigError(
                f"unknown SpacePersonaEntry role: {self.role!r}",
                hint="role must be one of primary, secondary",
            )


def load_channel_persona_map(
    persona_loader: Callable[[], list],
) -> dict[str, list[SpacePersonaEntry]]:
    """
    Build a space map from the persona objects returned by persona_loader.
    Return {space_id: list[SpacePersonaEntry]}.
    Personas without a space (ops.slack.channel etc. in the definition) are omitted.
    Raise ConfigError when multiple primaries share one space.


    Keys are treated as space_id (routing does not know media-specific meaning).
    That persona defs may read Slack channel fields is a definition-side concern; this signature stays.

    persona_loader: () -> list of persona objects with attributes:
        - name: str
        - fm.slack_channel: str | None
        - fm.slack_secondary_channels: list[str]
        - fm.slack_nickname: str | None
    """
    result: dict[str, list[SpacePersonaEntry]] = {}
    try:
        personas = persona_loader()
    except Exception as e:
        _log.debug("load_channel_persona_map: persona_loader failed: %s", e)
        raise DependencyError(f"persona_loader failed: {e}") from e

    for persona in personas:
        try:
            nickname = persona.fm.slack_nickname or persona.name

            # primary spaces
            ch = persona.fm.slack_channel
            if ch:
                if ch not in result:
                    result[ch] = []
                result[ch].append(SpacePersonaEntry(
                    name=persona.name,
                    role="primary",
                    nickname=nickname,
                ))

            # secondary spaces
            for sec_ch in persona.fm.slack_secondary_channels:
                if sec_ch not in result:
                    result[sec_ch] = []
                result[sec_ch].append(SpacePersonaEntry(
                    name=persona.name,
                    role="secondary",
                    nickname=nickname,
                ))
        except Exception as e:
            _log.warning(
                "load_channel_persona_map: skip persona; fix persona frontmatter: %s",
                e,
            )

    # Duplicate primary check
    for ch, entries in result.items():
        primaries = [e.name for e in entries if e.role == "primary"]
        if len(primaries) > 1:
            raise ConfigError(
                f"Channel {ch} has multiple primaries configured: {primaries}"
            )

    return result

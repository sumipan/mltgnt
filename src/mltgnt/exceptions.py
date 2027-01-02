"""mltgnt.exceptions — shared exception type hierarchy."""
from __future__ import annotations

__all__ = [
    "MltgntError",
    "ConfigError",
    "EngineConfigError",
    "ScheduleConfigError",
    "MediaConfigError",
    "PatrolConfigError",
    "NotConfiguredError",
    "DependencyError",
    "HubMessageError",
    "PersonaNotFoundError",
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


class EngineConfigError(ConfigError, ValueError):
    """An engine setting is invalid, or the removed MLTGNT_DEFAULT_ENGINE variable is set."""

    code = "DEFAULT_ENGINE_INVALID"


class ScheduleConfigError(ConfigError, ValueError):
    """Schedule YAML (load_schedule_jobs / ScheduleJob.from_dict) is invalid."""

    code = "SCHEDULE_INVALID"


class MediaConfigError(ConfigError, ValueError):
    """A media config (``MediaConfig`` or a subclass such as Hub, WebChat or SlackMediaConfig) got an invalid field value, or SlackClient got unknown ``extra`` keys."""

    code = "MEDIA_CONFIG_INVALID"


class PatrolConfigError(ConfigError, ValueError):
    """Patrol quiet settings or an observation got an invalid value."""

    code = "PATROL_CONFIG_INVALID"


class NotConfiguredError(ConfigError, RuntimeError):
    """A conversation-layer helper ran before it was configured (mltgnt.conversation.configure() or session_compact.configure_llm_factory())."""

    code = "CONVERSATION_NOT_CONFIGURED"


class DependencyError(MltgntError):
    """External dependency (callable, subprocess, API) call failure."""

    code = "DEPENDENCY_FAILED"


class HubMessageError(MltgntError, ValueError):
    """A hub envelope field (identifier, address, display, message or revision body) is invalid."""

    code = "HUB_MESSAGE_INVALID"


class PersonaNotFoundError(MltgntError, FileNotFoundError):
    """A persona name, alias, file or persona directory could not be found."""

    code = "PERSONA_NOT_FOUND"

"""Single owner of process environment reads for ``src/mltgnt``."""
import os

from collections.abc import Mapping

__all__ = ["env_snapshot", "env_is_set", "read_env", "live_environ"]


def read_env(name: str, default: str = "") -> str:
    """Return the environment variable ``name``, or ``default`` when unset."""
    return os.environ.get(name, default)


def env_is_set(name: str) -> bool:
    """Return True when ``name`` is set, even to the empty string."""
    return name in os.environ


def env_snapshot() -> dict[str, str]:
    """Return a new copy of the current environment."""
    return dict(os.environ)


def live_environ() -> Mapping[str, str]:
    """Return the live process environment itself (not a copy)."""
    return os.environ

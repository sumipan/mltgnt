"""mltgnt — building blocks for persona agents that live in chat (persona, memory, skills, scheduler and loop, media)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mltgnt")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__: list[str] = []

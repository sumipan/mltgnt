"""mltgnt.memory.dream — dream.json synthesis API."""
from mltgnt.memory.dream._format import DreamSection, DreamSummary
from mltgnt.memory.dream.api import read_dream, write_dream

__all__ = [
    "DreamSection",
    "DreamSummary",
    "read_dream",
    "write_dream",
]

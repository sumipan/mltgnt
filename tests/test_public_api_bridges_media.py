"""Public names of bridges, hub, media and catalog modules are in ``__all__``."""

from __future__ import annotations

import importlib

import pytest

import mltgnt.config as config
import mltgnt.media
from mltgnt.bridges.permission import (
    assemble_job_permission_if_roots,
    persona_permission,
)
from mltgnt.config import HostRoots
from mltgnt.media._core import types as media_types

PUBLIC_NAMES = {
    "mltgnt.bridges.permission": ["assemble_job_permission_if_roots", "persona_permission"],
    "mltgnt.bridges.ghdag_bridge": ["run_job", "run_job_with_reply", "strip_reply_block"],
    "mltgnt.interfaces.hub": ["HUMAN_PERSONA_AUTHOR"],
    "mltgnt.media.slack.inbound": [
        "strip_mentions",
        "thread_ts_from_event",
        "to_media_event",
        "to_media_reaction",
    ],
    "mltgnt.media.slack.history": ["extract_text_from_message"],
    "mltgnt.media.slack.mrkdwn": ["markdown_to_mrkdwn"],
    "mltgnt.media.slack.media_store": [
        "SaveImagesResult",
        "SavedMedia",
        "SkippedMedia",
        "safe_filename",
        "save_images",
    ],
    "mltgnt.skill.catalog": ["CatalogEntry", "IssueRef", "build_catalog", "render_markdown"],
}


@pytest.mark.parametrize(
    ("module_name", "name"),
    [(m, n) for m, names in PUBLIC_NAMES.items() for n in names],
)
def test_public_name_in_all(module_name: str, name: str) -> None:
    module = importlib.import_module(module_name)
    assert name in module.__all__
    assert getattr(module, name) is not None


def test_media_reaction_is_reexported() -> None:
    assert mltgnt.media.MediaReaction is media_types.MediaReaction
    assert "MediaReaction" in mltgnt.media.__all__


def test_permission_none_without_host_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "_host_roots", None)
    assert assemble_job_permission_if_roots("claude", {}, None) is None


def test_permission_equals_persona_permission_with_host_roots(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir()
    host.mkdir()
    monkeypatch.setattr(config, "_host_roots", HostRoots(notes=notes, host=host))
    assert assemble_job_permission_if_roots("claude", {}, None) == persona_permission(
        "claude", {}, None
    )

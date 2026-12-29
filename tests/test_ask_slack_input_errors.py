from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mltgnt.ask import AskInputError, AskOption, AskStore, AskStoreError, post_ask
from mltgnt.ask.store import Ask
from mltgnt.exceptions import MediaConfigError, MltgntError
from mltgnt.media.slack.client import POST_EXTRA_KEYS, SlackClient
from mltgnt.media.slack.config import SlackMediaConfig

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
LATER = NOW + timedelta(hours=1)
NAIVE = datetime(2026, 1, 1)
OPT = AskOption("a", "A")


def _post(options=(OPT,), now=NOW, expires_at=LATER):
    return post_ask(
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        space="C1",
        thread=None,
        text="q",
        options=options,
        now=now,
        expires_at=expires_at,
    )


POST_CASES = [
    (dict(now=NAIVE), "now and expires_at must be timezone-aware"),
    (dict(expires_at=NAIVE), "now and expires_at must be timezone-aware"),
    (dict(options=()), "options must contain between 1 and 5 items"),
    (dict(options=tuple(AskOption(str(i), "x") for i in range(6))), "options must contain between 1 and 5 items"),
    (dict(options=(AskOption("", "x"),)), "option key must be a non-empty string"),
    (dict(options=(AskOption("cancel", "x"),)), 'option key must not be "cancel"'),
    (dict(options=(AskOption("a", "x"), AskOption("a", "y"))), "option keys must be unique"),
    (dict(expires_at=NOW), "expires_at must be after now"),
]


@pytest.mark.parametrize("kwargs,message", POST_CASES)
def test_post_ask_errors(kwargs, message):
    with pytest.raises(AskInputError) as info:
        _post(**kwargs)
    _check(info.value, message)


def _check(exc, message=None):
    assert exc.code in ("ASK_INPUT_INVALID", "MEDIA_CONFIG_INVALID", "MEDIA_EXTRA_UNKNOWN_KEY")
    assert exc.hint
    if message is not None:
        assert message in str(exc)
    assert isinstance(exc, ValueError)
    assert isinstance(exc, MltgntError)
    assert not isinstance(exc, AskStoreError)


def _ask(message_id="m1", created_at=NOW, expires_at=LATER) -> Ask:
    return Ask(
        message_id=message_id,
        space="C1",
        thread=None,
        text="q",
        options=(OPT,),
        stamps=("a",),
        audience=(),
        created_at=created_at,
        expires_at=expires_at,
    )


def test_store_errors(tmp_path: Path):
    store = AskStore(tmp_path)
    calls = [
        lambda: store.add(_ask(created_at=NAIVE)),
        lambda: store.add(_ask(expires_at=NAIVE)),
        lambda: store.load(NAIVE),
        lambda: store.answer("m1", "a", "U1", NAIVE),
        lambda: store.expire(NAIVE),
    ]
    for call in calls:
        with pytest.raises(AskInputError) as info:
            call()
        assert info.value.code == "ASK_INPUT_INVALID"
        _check(info.value, "must be timezone-aware")


def test_store_duplicate(tmp_path: Path):
    store = AskStore(tmp_path)
    store.add(_ask())
    with pytest.raises(AskInputError) as info:
        store.add(_ask())
    assert info.value.code == "ASK_INPUT_INVALID"
    _check(info.value, "ask already exists: m1")


def test_chunk_max_chars(tmp_path: Path):
    with pytest.raises(MediaConfigError) as info:
        SlackMediaConfig(
            state_dir=tmp_path, pending_dir=tmp_path, events_dir=tmp_path, chunk_max_chars=0
        )
    assert info.value.code == "MEDIA_CONFIG_INVALID"
    assert "chunk_max_chars" in info.value.hint
    _check(info.value)


def _client(tmp_path: Path) -> SlackClient:
    config = SlackMediaConfig(
        state_dir=tmp_path / "s", pending_dir=tmp_path / "p", events_dir=tmp_path / "e"
    )
    return SlackClient(object(), config)


def test_post_unknown_extra(tmp_path: Path):
    with pytest.raises(MediaConfigError) as info:
        _client(tmp_path).post("x", "C1", extra={"bogus": 1})
    assert info.value.code == "MEDIA_EXTRA_UNKNOWN_KEY"
    for key in POST_EXTRA_KEYS:
        assert key in info.value.hint
    _check(info.value, "invalid extra keys: bogus")


def test_update_unknown_extra(tmp_path: Path):
    with pytest.raises(MediaConfigError) as info:
        _client(tmp_path).update("C1:1.0", "x", extra={"username": "u"})
    assert info.value.code == "MEDIA_EXTRA_UNKNOWN_KEY"
    assert "blocks" in info.value.hint
    _check(info.value)


class _PostClient:
    def __init__(self, with_extra):
        self.calls = []
        self._with_extra = with_extra

    def react(self, message_id, name):
        return True

    def update(self, message_id, text):
        return True


def _fake_client(accepts_extra):
    class C(_PostClient):
        if accepts_extra:
            def post(self, text, space, thread=None, *, extra=None):
                self.calls.append((space, thread, extra))
                return "m1"
        else:
            def post(self, text, space, thread=None):
                self.calls.append((space, thread))
                return "m1"

    return C(accepts_extra)


def _post_with(client, tmp_path, **kw):
    return post_ask(
        client, AskStore(tmp_path / "asks"), space="C1", thread=None, text="q",
        options=(OPT,), now=NOW, expires_at=LATER, **kw,
    )


def test_post_ask_passes_extra(tmp_path):
    client = _fake_client(True)
    assert _post_with(client, tmp_path, extra={"username": "p"}) is not None
    assert client.calls == [("C1", None, {"username": "p"})]


def test_post_ask_without_extra_uses_three_arguments(tmp_path):
    client = _fake_client(False)
    assert _post_with(client, tmp_path) is not None
    assert client.calls == [("C1", None)]

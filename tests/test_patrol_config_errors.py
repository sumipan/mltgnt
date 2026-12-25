from __future__ import annotations

from zoneinfo import ZoneInfo

import pytest

from mltgnt.exceptions import ConfigError, PatrolConfigError
from mltgnt.patrol.rules import Observation, QuietConfig

QUIET_CASES = [
    (["x"], "quiet must be a mapping", "quiet"),
    ({"bogus": 1}, "unknown quiet keys: ['bogus']", "quiet"),
    ({"active_hours": [5, 30]}, "active_hours out of range", "quiet.active_hours"),
    (
        {"after_user_min": -1},
        "after_user_min must be a non-negative integer",
        "quiet.after_user_min",
    ),
    (
        {"speak_windows": ["25:00"]},
        "speak_windows entries must be HH:MM",
        "quiet.speak_windows",
    ),
]


@pytest.mark.parametrize("value,message,field", QUIET_CASES)
def test_quiet_config_errors(value, message, field):
    with pytest.raises(PatrolConfigError) as info:
        QuietConfig.from_mapping(value)
    err = info.value
    assert isinstance(err, ConfigError)
    assert isinstance(err, ValueError)
    assert err.code == "PATROL_CONFIG_INVALID"
    assert f"field: {field}" in err.hint
    assert str(err) == message


OBS_CASES = [
    ("not json", "observation is not valid JSON", "observation"),
    ({"busy": "yes", "candidates": []}, "busy must be a bool", "observation.busy"),
    (
        {"busy": False, "candidates": [], "last_user_at": "2026-01-01T09:00:00"},
        "last_user_at must include timezone",
        "observation.last_user_at",
    ),
]


@pytest.mark.parametrize("value,message,field", OBS_CASES)
def test_observation_errors(value, message, field):
    with pytest.raises(PatrolConfigError) as info:
        Observation.from_json(value, tz=ZoneInfo("Asia/Tokyo"))
    err = info.value
    assert isinstance(err, ValueError)
    assert err.code == "PATROL_CONFIG_INVALID"
    assert field in err.hint
    assert str(err) == message

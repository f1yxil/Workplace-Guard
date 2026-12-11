import pytest
from workplace_guard.performance import AdaptivePolicy
from workplace_guard.settings import defaults, validate_settings, SettingsError


@pytest.mark.parametrize("fps,expected", [(30, 3), (60, 3), (15, 2), (8, 1), (0, 3), (None, 3), (float('nan'), 3)])
def test_slow_camera_stride_remains_bounded_by_inference_cap(fps, expected):
    policy = AdaptivePolicy(3, 10)
    assert policy.stride_for_capture(fps) == expected
    assert policy.interval == .1
    policy.level = 2
    assert policy.stride_for_capture(fps) == expected + 2
    assert policy.interval >= .1


def test_default_continuity_does_not_silently_increase_biometric_trust():
    settings = defaults()
    assert settings["identity_hold_seconds"] == 2.
    assert "owner_continuity_seconds" not in settings
    assert settings["owner_continuity_enabled"] is True
    with pytest.raises(SettingsError):
        validate_settings({"owner_continuity_seconds": 5.})
    assert validate_settings({"owner_continuity_enabled": False})["owner_continuity_enabled"] is False
    from workplace_guard.pipeline import make_identity
    identity = make_identity(settings | {"identity_hold_seconds": .5})
    assert identity.continuity_config.max_seconds == .5

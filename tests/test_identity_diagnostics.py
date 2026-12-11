import json
import logging
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.settings import SettingsStore, defaults
from workplace_guard.pipeline import make_identity
from workplace_guard.tracking import TrackedDetection


@pytest.fixture
def engine(tmp_path):
    basis = np.eye(128, dtype=np.float32)
    profile = OwnerProfile(tmp_path/'owner')
    profile.enroll([basis[0] + basis[i]*.2 for i in (1,2,3)])
    clock = Mock(return_value=10.0)
    identity = FaceIdentity(profile, confirm_frames=4, interval_seconds=.3, clock=clock, debug=True)
    identity.inspect = Mock(return_value=[FaceSample((20,10,40,40), basis[0], .98)])
    return identity


def update(engine, now):
    engine.clock.return_value = now
    track = TrackedDetection(1, Detection((0,0,100,140), .8), 'confirmed', 'test', True)
    return engine.update(np.zeros((160,120,3), dtype=np.uint8), [track])[0]


def test_wall_clock_checks_ignore_low_yolo_fps_and_legacy_frame_interval(engine):
    engine.interval_frames = 12  # Old adaptive load policy would wait 1.5+ seconds.
    results = [update(engine, 10+i/8) for i in range(41)]
    assert 13 <= engine.inspect.call_count <= 17
    assert results[-1].status == 'owner'
    assert results[-1].debug['state'] == 'CONFIRMED_OWNER'


def test_bad_quality_is_visible_in_diagnostics_but_excluded_from_median(engine):
    for i in range(5):
        previous = update(engine, 10+i*.4)
    engine.inspect.return_value = [FaceSample((20,10,40,40), None, .97, quality_reason='face_blurred')]
    result = update(engine, 12)
    assert result.status == 'owner'
    assert result.debug['holding']
    assert result.debug['outcome'] == 'low_quality_face'
    assert result.debug['face_found'] is True
    assert result.debug['face_confidence'] == .97
    assert result.debug['face_crop'] == [40,40]
    assert result.debug['similarity'] is None
    assert result.debug['similarity_median'] == previous.debug['similarity_median']
    engine.inspect.return_value = []
    result = update(engine, 12.4)
    assert result.debug['outcome'] == 'face_not_found'
    assert result.debug['face_found'] is False
    assert result.debug['unknown_count'] == 2


def test_debug_logs_one_record_per_check_without_vectors(engine, caplog):
    with caplog.at_level(logging.INFO):
        result = update(engine, 10)
        update(engine, 10.1)
    records = [r.message for r in caplog.records if r.message.startswith('Identity check:')]
    assert len(records) == 1
    for key in ('face_found', 'face_confidence', 'face_crop', 'similarity', 'threshold',
                'state', 'owner_matches', 'unknown_count', 'mismatch_count', 'reason'):
        assert key in records[0]
    assert 'embedding' not in records[0] and 'array(' not in records[0]
    assert result.debug['calibration']['positive_min'] > .9
    caplog.clear()
    engine.debug_enabled = False
    with caplog.at_level(logging.INFO):
        result = update(engine, 10.4)
    assert not result.debug
    assert not any(r.message.startswith('Identity check:') for r in caplog.records)


def test_legacy_settings_upgrade_hold_and_cadence_without_touching_threshold_or_file(tmp_path):
    path = tmp_path/'settings.json'
    previous = json.dumps({'identity_hold_seconds': .8, 'identity_confirm_frames': 3,
                           'identity_threshold': .67, 'identity_interval_frames': 5})
    path.write_text(previous, encoding='utf-8')
    settings = SettingsStore(path).load()
    assert settings['identity_hold_seconds'] == 2
    assert settings['identity_confirm_frames'] == 4
    assert settings['identity_interval_seconds'] == .3
    assert settings['identity_threshold'] == .67
    assert path.read_text(encoding='utf-8') == previous


def test_explicit_new_policy_short_hold_is_not_migrated(tmp_path):
    store = SettingsStore(tmp_path/'settings.json')
    store.save({'identity_hold_seconds': .8, 'identity_policy_version': 2})
    assert store.load()['identity_hold_seconds'] == .8


def test_production_identity_never_confirms_from_one_configured_frame():
    settings = defaults() | {'identity_confirm_frames': 1}
    engine = make_identity(settings)
    assert engine.confirm_frames == 4 and engine.window_size == 6
    assert engine.interval_seconds == .3


def test_normal_log_explains_distinct_quality_failures_without_debug_or_biometrics(engine, caplog):
    engine.debug_enabled = False
    for i in range(5):
        update(engine, 10 + i*.4)
    caplog.clear()  # Earlier tests may configure the application logger at INFO.
    with caplog.at_level(logging.INFO):
        for at, reason in ((12., "face_blurred"), (12.4, "face_blurred"),
                           (12.8, "face_too_dark")):
            engine.inspect.return_value = [FaceSample((20, 10, 40, 40), None, .97,
                quality_reason=reason, quality_outcome="LOW_QUALITY")]
            result = update(engine, at)
            assert result.debug == {}
    messages = [r.message for r in caplog.records if r.message.startswith("Identity state changed:")]
    assert len(messages) == 2  # A repeat of the same cause does not spam.
    assert "face_outcome=low_quality_face quality_reason=face_blurred" in messages[0]
    assert "quality_reason=face_too_dark" in messages[1]
    text = "\n".join(messages)
    assert "similarity" not in text and "face_confidence" not in text
    assert "array(" not in text and "template" not in text and "0.97" not in text


def test_normal_log_does_not_copy_arbitrary_quality_backend_text(engine, caplog):
    engine.debug_enabled = False
    engine.inspect.return_value = [FaceSample((20, 10, 40, 40), None, .97,
        quality_reason="PRIVATE PERSON OR INTERNAL PATH", quality_outcome="LOW_QUALITY")]
    with caplog.at_level(logging.INFO):
        update(engine, 10.)
    assert "PRIVATE PERSON OR INTERNAL PATH" not in caplog.text
    assert "face_outcome=low_quality_face quality_reason=none" in caplog.text

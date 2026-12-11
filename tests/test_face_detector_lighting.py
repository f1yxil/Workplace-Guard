"""Detection-only recovery keeps unmodified BGR biometric inputs and gates.

Synthetic examples validate safety and allocation contracts, not face accuracy.
Real video spot checks are recorded separately in the iteration report.
"""
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from workplace_guard.identity import FaceIdentity, OwnerProfile
from workplace_guard.detection import Detection
from workplace_guard.tracking import TrackedDetection


FACE = np.array([90, 90, 120, 150, 120, 138, 180, 138,
    150, 172, 125, 206, 175, 206, .99], dtype=np.float32)


@pytest.fixture
def setup(tmp_path):
    frame = np.random.default_rng(24).integers(60, 190, (720, 1280, 3), dtype=np.uint8)
    engine = FaceIdentity(OwnerProfile(tmp_path / "owner"), refine_faces=True, lighting_retry=True)
    engine._detector, engine._recognizer = Mock(), Mock()
    engine._detector.detect.return_value = (1, np.array([FACE]))
    engine._recognizer.alignCrop.return_value = np.zeros((112, 112, 3), dtype=np.uint8)
    engine._recognizer.feature.return_value = np.ones((1, 128), dtype=np.float32)
    return engine, frame


def test_contrast_only_changes_bounded_detector_input_not_quality_or_sface_pixels(setup):
    engine, frame = setup
    original = frame.copy()
    samples = engine.inspect(frame, detector_contrast=True)
    detector_input = engine._detector.detect.call_args.args[0]
    plain_input = cv2.resize(frame, (640, 360))
    assert detector_input.shape == (360, 640, 3)
    assert not np.array_equal(detector_input, plain_input)
    np.testing.assert_array_equal(frame, original)
    aligned_source, aligned_face = engine._recognizer.alignCrop.call_args.args
    assert aligned_source is frame
    np.testing.assert_allclose(aligned_face[:14], FACE[:14]*2)
    assert samples[0].embedding is not None
    assert not samples[0].negative_evidence_allowed
    assert samples[0].quality_metrics["detector_contrast"] is True


def test_regular_detection_keeps_normal_detector_input_and_negative_quality_contract(setup):
    engine, frame = setup
    engine.inspect(frame)
    np.testing.assert_array_equal(engine._detector.detect.call_args.args[0], cv2.resize(frame, (640, 360)))


def test_recovery_never_makes_a_dark_source_pass_quality(setup):
    engine, frame = setup
    frame[:] = 10
    sample = engine.inspect(frame, detector_contrast=True)[0]
    assert sample.quality_reason == "face_too_dark"
    assert sample.embedding is None and not sample.negative_evidence_allowed
    engine._recognizer.alignCrop.assert_not_called()
    engine._recognizer.feature.assert_not_called()


@pytest.mark.parametrize("reason", ["confidence", "pose", "blur"])
def test_recovery_preserves_existing_quality_gates(setup, reason):
    engine, frame = setup
    detected = FACE.copy()
    if reason == "confidence":
        detected[-1] = .89
        expected = "low_detection_confidence"
    elif reason == "pose":
        detected[8] = 100
        expected = "extreme_head_pose"
    else:
        frame[:] = 120
        expected = "face_blurred"
    engine._detector.detect.return_value = (1, np.array([detected]))
    sample = engine.inspect(frame, detector_contrast=True)[0]
    assert sample.quality_reason == expected
    assert sample.embedding is None and not sample.negative_evidence_allowed
    engine._recognizer.feature.assert_not_called()


def test_recovery_only_replaces_existing_roi_pass_and_never_primary_pass(setup):
    engine, frame = setup
    track = TrackedDetection(1, Detection((200, 100, 400, 600), .9), "confirmed", "test", True)
    engine._refine_person_faces(frame, [track], [])
    assert engine._detector.detect.call_count == 1
    assert engine._recognizer.feature.call_count == 1
    assert engine._detector.detect.call_args.args[0].shape == (438, 304, 3)


def test_normal_acceptable_face_does_not_run_recovery(setup):
    engine, frame = setup
    from workplace_guard.identity import FaceSample
    good = FaceSample((338, 142, 120, 150), np.ones(128), .99)
    track = TrackedDetection(1, Detection((200, 100, 400, 600), .9), "confirmed", "test", True)
    assert engine._refine_person_faces(frame, [track], [good]) == [good]
    engine._detector.detect.assert_not_called()


def test_enrollment_never_uses_detector_photometric_recovery(setup):
    engine, frame = setup
    with pytest.raises(ValueError):
        engine.inspect(frame, enrollment=True, detector_contrast=True)
    engine._detector.detect.assert_not_called()


@pytest.mark.parametrize("value", [None, 1, "yes"])
def test_lighting_retry_flag_requires_boolean(tmp_path, value):
    with pytest.raises(ValueError):
        FaceIdentity(OwnerProfile(tmp_path / "owner"), lighting_retry=value)


def test_photometric_recovery_cannot_vote_with_duplicate_or_stale_camera_frames(tmp_path):
    from workplace_guard.identity import FaceSample
    unit = np.eye(128, dtype=np.float32)
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([unit[0]+.1*unit[i] for i in (1, 2, 3)])
    clock = Mock(return_value=10.)
    engine = FaceIdentity(profile, confirm_frames=4, interval_frames=1,
        interval_seconds=.3, hold_seconds=2., clock=clock, refine_faces=True,
        lighting_retry=True, continuity_enabled=True)
    engine.inspect = Mock(return_value=[])
    engine._refine_person_faces = Mock(return_value=[FaceSample((55, 20, 50, 65),
        unit[0], .99, negative_evidence_allowed=False,
        quality_metrics={"detector_contrast": True})])
    frame = np.full((260, 320, 3), (190, 60, 20), dtype=np.uint8)
    body = TrackedDetection(1, Detection((20, 10, 160, 220), .9), "confirmed", "test", True)
    for index in range(3):
        clock.return_value = 10.+.31*index
        current = engine.update(frame, [body], captured_at=clock.return_value)[0]
    assert current.evidence["owner_votes"] == 3 and current.status != "owner"
    calls = engine.inspect.call_count
    clock.return_value = 10.93
    rejected = engine.update(frame, [body], captured_at=10.62)[0]
    assert engine.inspect.call_count == calls
    assert rejected.status != "owner" and rejected.evidence["owner_votes"] == 0
    assert not rejected.ever_owner_confirmed
    for index in range(4):
        clock.return_value = 11.24+.31*index
        current = engine.update(frame, [body], captured_at=clock.return_value)[0]
        assert (current.status == "owner") is (index == 3)

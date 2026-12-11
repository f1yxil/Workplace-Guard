"""Real regression risks: occlusion, ambiguous overlapping bodies and lifecycle.

Native detector/embedding outputs are controlled, but the production quality
gate and per-track association/state machine are exercised together.
"""

from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.face_association import associate_faces
from workplace_guard.face_quality import assess_face
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.security import SecurityStateMachine
from workplace_guard.tracking import TrackedDetection


def basis(axis=0):
    return np.eye(128, dtype=np.float32)[axis]


def track(identifier=1, box=(0, 0, 180, 240), visible=True):
    return TrackedDetection(identifier, Detection(box, .9), "confirmed", "test", visible)


def native_face(x=40, confidence=.99):
    return np.array([x, 20, 80, 100, x+20, 50, x+60, 50, x+40, 75,
                     x+22, 100, x+58, 100, confidence], dtype=np.float32)


@pytest.fixture
def frame():
    return np.random.default_rng(25).integers(65, 195, (280, 360, 3), dtype=np.uint8)


@pytest.fixture
def engine(tmp_path):
    profile = OwnerProfile(tmp_path/"owner")
    profile.enroll([basis()+basis(i)*.2 for i in (1, 2, 3)])
    identity = FaceIdentity(profile, confirm_frames=4, interval_frames=1,
                            clock=Mock(return_value=1.), debug=True)
    identity._detector, identity._recognizer = Mock(), Mock()
    identity._recognizer.alignCrop.return_value = np.zeros((112, 112, 3), dtype=np.uint8)
    identity._detector.detect.return_value = (1, np.array([native_face()]))
    identity._recognizer.feature.return_value = basis()
    return identity


def check(engine, frame, *, tracks=None, elapsed=.3):
    engine.clock.return_value += elapsed
    return engine.update(frame, [track()] if tracks is None else tracks)


@pytest.mark.parametrize("problem, expected", [
    ("confidence", "low_detection_confidence"), ("small", "face_too_small"),
    ("dark", "face_too_dark"), ("bright", "face_too_bright"),
    ("blur", "face_blurred"), ("landmarks", "landmarks_outside_face"),
    ("turn", "extreme_head_pose"), ("eye_occlusion", "eye_region_not_visible"),
    ("clipped", "face_partially_outside_frame"),
])
def test_bad_native_crop_is_rejected_before_sface(engine, frame, problem, expected):
    face = native_face()
    if problem == "confidence":
        face[-1] = .87
    elif problem == "small":
        face[2] = 30
    elif problem == "dark":
        frame[:] = 10
    elif problem == "bright":
        frame[:] = 250
    elif problem == "blur":
        frame[:] = 120
    elif problem == "landmarks":
        face[4] = 10
    elif problem == "turn":
        face[8] = 115
    elif problem == "eye_occlusion":
        frame[35:65, 45:75] = 120
    elif problem == "clipped":
        face[0] = -30
    engine._detector.detect.return_value = (1, np.array([face]))
    samples = engine.inspect(frame)
    assert len(samples) == 1 and samples[0].embedding is None
    assert samples[0].quality_reason == expected
    assert not samples[0].negative_evidence_allowed
    engine._recognizer.alignCrop.assert_not_called()
    engine._recognizer.feature.assert_not_called()


def test_owner_then_partial_occlusion_never_alerts_and_recovers(engine, frame):
    security = SecurityStateMachine(confirm_frames=1, cooldown=0, clock=engine.clock)
    for _ in range(5):
        result = check(engine, frame)
        decision = security.update([track()], result)
    assert decision.state == "SAFE"
    calls = engine._recognizer.feature.call_count
    damaged = frame.copy()
    damaged[35:65, 45:75] = 120
    states = []
    for _ in range(10):
        result = check(engine, damaged)
        states.append(security.update([track()], result).state)
        assert result[0].debug["identity_outcome"] == "OCCLUDED"
        assert result[0].debug["mismatch_count"] == 0
    assert engine._recognizer.feature.call_count == calls
    assert "ALERT" not in states and states[-1] == "UNKNOWN"
    for _ in range(4):
        result = check(engine, frame)
        decision = security.update([track()], result).state
    assert decision == "SAFE"


def test_quality_insufficient_for_negative_does_not_accuse_other_identity(engine, frame):
    engine._detector.detect.return_value = (1, np.array([native_face(confidence=.93)]))
    engine._recognizer.feature.return_value = basis(90)
    for _ in range(10):
        result = check(engine, frame)[0]
        assert result.status == "unknown"
        assert result.debug["identity_outcome"] == "UNCERTAIN"
        assert result.debug["mismatch_count"] == 0
    assert engine._recognizer.feature.call_count == 10


def test_three_clear_different_faces_revoke_owner(engine, frame):
    for _ in range(5):
        assert check(engine, frame)
    engine._recognizer.feature.return_value = basis(90)
    results = [check(engine, frame)[0] for _ in range(3)]
    assert [result.status for result in results] == ["owner", "owner", "stranger"]
    assert results[-1].debug["state"] == "CONFIRMED_NON_OWNER"
    assert results[-1].debug["consecutive_mismatches"] == 3
    assert results[-1].debug["negative_evidence_allowed"]


def test_invalid_native_embedding_is_uncertainty_not_stranger(engine, frame):
    engine._recognizer.feature.return_value = np.zeros(128, dtype=np.float32)
    for _ in range(5):
        result = check(engine, frame)[0]
        assert result.status == "unknown"
        assert result.debug["identity_outcome"] == "LOW_QUALITY"
        assert result.debug["mismatch_count"] == 0


def test_overlapping_people_have_independent_one_to_one_face_assignment(engine, frame):
    # Both faces are geometrically inside both person boxes.
    tracks = [track(1, (0, 0, 220, 240)), track(2, (100, 0, 220, 240))]
    owner = FaceSample((105, 30, 40, 50), basis(), .99)
    other = FaceSample((170, 30, 40, 50), basis(90), .99)
    engine.inspect = Mock(return_value=[owner])
    for _ in range(5):
        assert check(engine, frame, tracks=[tracks[0]])
    engine.inspect.return_value = [other, owner]  # Detection order is not identity.
    for _ in range(5):
        result = check(engine, frame, tracks=tracks)
        assert result[0].status == "owner"
    assert [item.status for item in result] == ["owner", "stranger"]
    assert result[0].debug["owner_matches"] == 6
    assert result[1].debug["owner_matches"] == 0


def test_ambiguous_second_body_cannot_copy_owner_and_does_not_erase_owner(engine, frame):
    owner = FaceSample((60, 25, 70, 100), basis(), .99)
    engine.inspect = Mock(return_value=[owner])
    for _ in range(5):
        check(engine, frame)
    result = check(engine, frame, tracks=[track(), track(2)])
    assert result[0].status == "owner"  # Existing spatial history is decisive.
    assert result[1].status == "unknown"
    assert result[1].debug["owner_matches"] == 0
    # When both tracks have equal geometry/history, withhold all new evidence.
    engine._states[2].face_box = engine._states[1].face_box
    engine._states[2].face_box_at = engine._states[1].face_box_at
    result = check(engine, frame, tracks=[track(), track(2)])
    assert result[0].status == "owner"
    assert result[0].debug["holding"]
    assert result[0].debug["outcome"] == "ambiguous_face_association"


def test_one_face_never_assigned_to_two_tracks():
    samples = [FaceSample((60, 25, 70, 100), basis())]
    matches, ambiguous = associate_faces([track(), track(2)], samples)
    assert matches == {} and ambiguous == {1, 2}


def test_invisible_diagnostic_state_expires_and_never_returns_owner(engine, frame):
    for _ in range(5):
        check(engine, frame)
    assert check(engine, frame, tracks=[track(visible=False)])[0].status == "unknown"
    assert 1 in engine._states
    assert check(engine, frame, tracks=[track(visible=False)], elapsed=3.1)[0].status == "unknown"
    assert 1 not in engine._states


def test_shared_model_cache_loads_once_but_never_shares_identity_history(tmp_path, monkeypatch, frame):
    detector_path, recognizer_path = tmp_path/"detector.onnx", tmp_path/"recognizer.onnx"
    detector_path.write_bytes(b"detector")
    recognizer_path.write_bytes(b"recognizer")
    detector, recognizer = Mock(), Mock()
    detector.detect.return_value = (0, None)
    recognizer.feature.return_value = basis()
    detector_factory, recognizer_factory = Mock(return_value=detector), Mock(return_value=recognizer)
    monkeypatch.setattr(cv2.FaceDetectorYN, "create", detector_factory)
    monkeypatch.setattr(cv2.FaceRecognizerSF, "create", recognizer_factory)
    cache = {}
    first = FaceIdentity(OwnerProfile(tmp_path), face_model=detector_path,
                         recognition_model=recognizer_path, model_cache=cache)
    first.validate_models()
    first.warmup()
    second = FaceIdentity(first.profile, face_model=detector_path,
                          recognition_model=recognizer_path, model_cache=cache)
    second.validate_models()
    second.warmup()
    assert first._detector is second._detector and first._recognizer is second._recognizer
    assert first._states is not second._states
    assert first.timings is not second.timings
    detector_factory.assert_called_once()
    recognizer_factory.assert_called_once()
    recognizer.feature.assert_called_once()  # Warmup did not run twice.
    second.inspect(frame)
    detector_factory.assert_called_once()


def test_missing_landmarks_cannot_supply_negative_evidence(frame):
    quality = assess_face(frame, (40, 20, 80, 100), .99, None)
    assert quality.outcome == "OCCLUDED"
    assert quality.reason == "landmarks_unavailable"
    assert not quality.negative_allowed

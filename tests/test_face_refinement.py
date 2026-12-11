"""ROI retries recover detector detail without lowering biometric/quality gates.

Detector/recognizer outputs are controlled here. These tests validate coordinate,
reuse and authorization contracts, not real owner accuracy or camera FPS.
"""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.face_association import associate_faces
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.tracking import TrackedDetection
from workplace_guard.detection import Detection


UNIT = np.eye(128, dtype=np.float32)
BODY = (200, 100, 400, 600)
# Missing-face head ROI for BODY: x=248..552, y=52..490.
LOCAL_FACE = np.array([90, 90, 120, 150, 120, 138, 180, 138,
    150, 172, 125, 206, 175, 206, .99], dtype=np.float32)


def person(track_id=1, box=BODY):
    return TrackedDetection(track_id, Detection(box, .9), "confirmed", "test", True)


@pytest.fixture
def engine(tmp_path):
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([UNIT[0]+.1*UNIT[i] for i in (1, 2, 3)])
    result = FaceIdentity(profile, confirm_frames=4, interval_frames=1,
        refine_faces=True, continuity_enabled=True, debug=True)
    result._detector = Mock()
    result._recognizer = Mock()
    result._recognizer.alignCrop.return_value = np.zeros((112, 112, 3), dtype=np.uint8)
    result._recognizer.feature.return_value = UNIT[0][None, :]
    return result


@pytest.fixture
def frame():
    return np.random.default_rng(172).integers(60, 190, (720, 1280, 3), dtype=np.uint8)


def test_roi_inspect_uses_local_bgr_alignment_and_maps_face_landmarks_to_global(engine, frame):
    engine._detector.detect.return_value = (1, np.array([LOCAL_FACE]))
    samples = engine._refine_person_faces(frame, [person()], [])
    assert len(samples) == 1
    refined = samples[0]
    assert refined.box == (338, 142, 120, 150)
    np.testing.assert_array_equal(refined.landmarks,
        LOCAL_FACE[4:14].reshape(5, 2)+np.array([248, 52]))
    assert refined.quality_reason is None and refined.embedding is not None
    assert refined.negative_evidence_allowed is False
    assert refined.quality_metrics["detection_source"] == "person_roi"
    assert np.linalg.norm(refined.embedding) == pytest.approx(1.)
    aligned_input, aligned_face = engine._recognizer.alignCrop.call_args.args
    assert np.shares_memory(aligned_input, frame)
    np.testing.assert_array_equal(aligned_input, frame[52:490, 248:552])
    np.testing.assert_array_equal(aligned_face, LOCAL_FACE)
    aligned_global = aligned_face.copy()
    aligned_global[[0, 4, 6, 8, 10, 12]] += 248
    aligned_global[[1, 5, 7, 9, 11, 13]] += 52
    np.testing.assert_array_equal(aligned_global[4:14].reshape(5, 2), refined.landmarks)
    assert associate_faces([person()], samples) == ({1: 0}, set())


def test_acceptable_primary_never_runs_roi_retry(engine, frame):
    good = FaceSample((338, 142, 120, 150), UNIT[0], .99)
    engine.inspect = Mock()
    result = engine._refine_person_faces(frame, [person()], [good])
    assert result == [good]
    engine.inspect.assert_not_called()


def test_bad_primary_is_replaced_only_when_retry_passes_same_quality_gate(engine, frame):
    primary = FaceSample((338, 142, 120, 150), None, .88,
        quality_reason="low_detection_confidence", quality_outcome="LOW_QUALITY")
    # Bad-primary refinement has a different ROI than the missing-face ROI.
    # Return the corresponding translated local box from an inspector double.
    engine.inspect = Mock(return_value=[FaceSample((84, 75, 120, 150), UNIT[0], .99)])
    result = engine._refine_person_faces(frame, [person()], [primary])
    assert len(result) == 1 and result[0].embedding is not None
    assert result[0].box == primary.box
    assert result[0].quality_metrics["initial_face_confidence"] == .88
    assert not result[0].negative_evidence_allowed


@pytest.mark.parametrize("failure", ["confidence", "blur", "pose"])
def test_roi_does_not_bypass_original_confidence_blur_or_pose_gate(engine, frame, failure):
    detected = LOCAL_FACE.copy()
    if failure == "confidence":
        detected[-1] = .89
        expected = "low_detection_confidence"
    elif failure == "blur":
        frame = np.full_like(frame, 120)
        expected = "face_blurred"
    else:
        detected[8] = detected[4] - 2  # Nose implausibly left of both eyes.
        expected = "extreme_head_pose"
    engine._detector.detect.return_value = (1, np.array([detected]))
    result = engine._refine_person_faces(frame, [person()], [])
    assert len(result) == 1 and result[0].quality_reason == expected
    assert result[0].embedding is None and not result[0].negative_evidence_allowed
    engine._recognizer.alignCrop.assert_not_called()
    engine._recognizer.feature.assert_not_called()


def test_roi_retry_budget_is_two_for_three_missing_faces(engine, frame):
    tracks = [person(index+1, (index*400, 100, 300, 600)) for index in range(3)]
    engine.inspect = Mock(return_value=[])
    assert engine._refine_person_faces(frame, tracks, []) == []
    assert engine.inspect.call_count == 2


def test_crop_outside_its_person_is_not_attached_to_that_track(engine, frame):
    engine.inspect = Mock(return_value=[FaceSample((1000, 10, 100, 120), UNIT[0], .99)])
    assert engine._refine_person_faces(frame, [person()], []) == []


def test_two_roi_faces_return_to_independent_person_association(engine, frame):
    tracks = [person(1, (100, 100, 350, 600)), person(2, (700, 100, 350, 600))]
    left = FaceSample((60, 70, 90, 120), UNIT[0], .99)
    right = replace(left, embedding=UNIT[100])
    engine.inspect = Mock(side_effect=[[left], [right]])
    result = engine._refine_person_faces(frame, tracks, [])
    assert [sample.box for sample in result] == [(202, 122, 90, 120), (802, 122, 90, 120)]
    matches, ambiguous = associate_faces(tracks, result)
    assert matches == {1: 0, 2: 1} and not ambiguous
    np.testing.assert_array_equal(result[matches[1]].embedding, UNIT[0])
    np.testing.assert_array_equal(result[matches[2]].embedding, UNIT[100])
    assert all(not sample.negative_evidence_allowed for sample in result)


def test_ambiguous_primary_face_cannot_be_resolved_by_selectively_retrying_one_person(engine, frame):
    tracks = [person(), person(2)]  # Exact overlap is deliberately ambiguous.
    bad = FaceSample((338, 142, 120, 150), None, .88,
        quality_reason="low_detection_confidence", quality_outcome="LOW_QUALITY")
    engine.inspect = Mock()
    matches, ambiguous = associate_faces(tracks, [bad])
    assert matches == {} and ambiguous == {1, 2}
    assert engine._refine_person_faces(frame, tracks, [bad]) == [bad]
    engine.inspect.assert_not_called()


def test_identical_missing_person_regions_do_not_run_duplicate_roi_inference(engine, frame):
    engine.inspect = Mock(return_value=[])
    engine._refine_person_faces(frame, [person(), person(2)], [])
    engine.inspect.assert_called_once()


def test_low_similarity_from_roi_is_uncertainty_never_non_owner(engine, frame):
    engine.inspect = Mock(side_effect=lambda image: [] if image.shape == frame.shape
        else [FaceSample((90, 90, 120, 150), UNIT[100], .99)])
    engine.clock = Mock(return_value=10.)
    for _ in range(8):
        engine.clock.return_value += .31
        identity = engine.update(frame, [person()], captured_at=engine.clock.return_value)[0]
        assert identity.status == "unknown"
        assert identity.evidence["outcome"] == "uncertain_match"
        assert identity.evidence["negative_evidence_allowed"] is False
        assert identity.evidence["non_owner_votes"] == 0
    assert identity.identity_state != "NON_OWNER_CONFIRMED"


def test_multiple_roi_retries_are_one_biometric_vote_per_check_and_no_track_inheritance(engine, frame):
    clock = Mock(return_value=10.)
    engine.clock = clock
    engine.inspect = Mock(side_effect=lambda image: [] if image.shape == frame.shape
        else [FaceSample((90, 90, 120, 150), UNIT[0], .99)])
    for index in range(4):
        clock.return_value += .31
        current = engine.update(frame, [person()], captured_at=clock.return_value)[0]
        assert current.evidence["owner_votes"] == index+1
        if index < 3:
            assert current.status != "owner"
    assert current.status == "owner"
    assert engine.threshold == .45 and engine.hold_seconds == 2.
    old_epoch = current.identity_epoch
    # A replacement in identical pixels/clothing and the same body position
    # has a new track and must earn its own four independent face checks.
    engine.inspect.side_effect = lambda image: [] if image.shape == frame.shape else [
        FaceSample((90, 90, 120, 150), UNIT[100], .99)]
    clock.return_value += .31
    replacement = engine.update(frame, [person(2)], captured_at=clock.return_value)[0]
    assert replacement.status == "unknown" and not replacement.ever_owner_confirmed
    assert replacement.identity_epoch != old_epoch
    assert replacement.evidence["owner_votes"] == 0
    assert replacement.owner_basis != "OWNER_TRACK_CONTINUITY"


def test_refinement_reuses_yunet_sface_objects_across_checks_and_sessions(tmp_path, frame, monkeypatch):
    from workplace_guard import identity as module
    model = tmp_path / "model.onnx"
    model.write_bytes(b"mock-local-model")
    monkeypatch.setattr(module, "resolve_model_path", lambda path: model)
    detector, recognizer = Mock(), Mock()
    detector.detect.side_effect = lambda image: (1, None) if image.shape[1] == 640 else (
        1, np.array([LOCAL_FACE]))
    recognizer.alignCrop.return_value = np.zeros((112, 112, 3), dtype=np.uint8)
    recognizer.feature.return_value = UNIT[0][None, :]
    create_detector = Mock(return_value=detector)
    create_recognizer = Mock(return_value=recognizer)
    monkeypatch.setattr(module.cv2.FaceDetectorYN, "create", create_detector)
    monkeypatch.setattr(module.cv2.FaceRecognizerSF, "create", create_recognizer)
    cache = {}
    profile = OwnerProfile(tmp_path / "owner")
    for _ in range(2):
        current = FaceIdentity(profile, model_cache=cache, refine_faces=True)
        for _ in range(3):
            assert current.inspect(frame) == []
            refined = current._refine_person_faces(frame, [person()], [])
            assert refined[0].embedding is not None
        assert current._detector is detector and current._recognizer is recognizer
    create_detector.assert_called_once()
    create_recognizer.assert_called_once()
    assert current.models_reused


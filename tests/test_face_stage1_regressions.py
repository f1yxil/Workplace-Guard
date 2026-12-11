"""Stage-one regressions for clipped faces and truthful profile diagnostics."""

import json

import numpy as np
import pytest

from workplace_guard.face_quality import assess_face
from workplace_guard.identity_calibration import audit_calibration
from test_face_quality_stabilization import face_fixture


def test_subpixel_detector_rounding_never_reports_more_than_one_hundred_percent_visible():
    frame, box, landmarks = face_fixture(2)
    original = (box[0] + .1, box[1] + .1, box[2] - .4, box[3] - .4)
    quality = assess_face(frame, box, .99, landmarks, original_box=original)
    assert quality.reason is None
    assert quality.metrics["visible_fraction"] == 1.0
    assert quality.negative_allowed


def test_sharp_border_face_can_support_owner_match_but_not_negative_evidence():
    frame, box, landmarks = face_fixture(2)
    x, y, width, height = box
    frame = frame[:, x:]
    landmarks = landmarks.copy()
    landmarks[:, 0] -= x
    box = (0, y, width, height)
    original = (-width * (1 / .92 - 1), y, width / .92, height)
    quality = assess_face(frame, box, .99, landmarks, original_box=original)
    assert quality.reason is None and quality.outcome == "VALID"
    assert quality.metrics["visible_fraction"] == pytest.approx(.92)
    assert not quality.negative_allowed


def test_direct_enrollment_checker_measures_actual_crop_instead_of_nominal_box():
    frame, box, landmarks = face_fixture(2)
    frame = frame[:, 70:]
    landmarks = landmarks.copy()
    landmarks[:, 0] -= 70
    box = (box[0] - 70, box[1], box[2], box[3])
    quality = assess_face(frame, box, .99, landmarks, enrollment=True)
    assert quality.reason is None
    assert quality.metrics["face_width"] == 202
    assert quality.metrics["visible_fraction"] == pytest.approx(202 / 224)
    assert not quality.negative_allowed


@pytest.mark.parametrize("box", [None, (1, 2, 3), (0, 0, float("nan"), 200),
                                 (float("inf"), 0, 200, 200), (0, 0, -1, 100),
                                 (1000, 1000, 200, 200), (0, 0, "invalid", 200)])
def test_invalid_or_outside_face_box_cannot_crash_or_supply_identity_evidence(box):
    frame, _, landmarks = face_fixture(2)
    quality = assess_face(frame, box, .99, landmarks)
    assert quality.reason == "face_crop_empty"
    assert quality.outcome == "OCCLUDED"
    assert not quality.negative_allowed


def test_fractional_box_uses_clamped_pixel_origin_for_eye_patches():
    frame, box, landmarks = face_fixture(2)
    fractional = (box[0] + .2, box[1] + .2, box[2] - .4, box[3] - .4)
    quality = assess_face(frame, fractional, .99, landmarks)
    assert quality.reason is None
    assert 0 <= quality.metrics["visible_fraction"] <= 1


@pytest.mark.parametrize("confidence", [None, "unavailable", float("nan"), 1.5])
def test_invalid_model_confidence_becomes_quality_failure_not_gui_exception(confidence):
    frame, box, landmarks = face_fixture(2)
    quality = assess_face(frame, box, confidence, landmarks)
    assert quality.reason == "low_detection_confidence"
    assert not quality.negative_allowed
    json.dumps(quality.metrics, allow_nan=False)


@pytest.mark.parametrize("landmarks", [[["invalid", 0]] * 5, [[0, 0]] * 4,
                                       [[float("nan"), 0]] * 5])
def test_invalid_landmark_payload_is_uncertainty_and_never_negative_evidence(landmarks):
    frame, box, _ = face_fixture(2)
    quality = assess_face(frame, box, .99, landmarks)
    assert quality.reason == "landmarks_invalid" and quality.outcome == "OCCLUDED"
    assert not quality.negative_allowed


@pytest.mark.parametrize("enrollment", [False, True])
@pytest.mark.parametrize("nose_fraction", [.3, .7])
def test_small_head_turn_remains_usable_without_relaxing_owner_threshold(enrollment, nose_fraction):
    frame, box, landmarks = face_fixture(2)
    landmarks[2, 0] = landmarks[0, 0] + nose_fraction * (landmarks[1, 0] - landmarks[0, 0])
    quality = assess_face(frame, box, .99, landmarks, enrollment=enrollment)
    assert quality.reason is None
    assert quality.metrics["nose_position"] == pytest.approx(nose_fraction)


def test_unknown_future_quality_policy_is_not_reported_as_locally_validated():
    templates = np.zeros((3, 128), np.float32)
    templates[:, 0] = 1
    templates[np.arange(3), np.arange(1, 4)] = .2
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    metadata = {"threshold": .7, "quality_policy_version": 999}
    before = templates.copy()
    audit = audit_calibration(templates, metadata)
    assert audit["legacy_quality_unknown"]
    assert audit["quality_policy_version"] is None
    assert audit["threshold"] == .7 and not audit["threshold_changed"]
    np.testing.assert_array_equal(templates, before)
    assert metadata == {"threshold": .7, "quality_policy_version": 999}
    json.dumps(audit, allow_nan=False)

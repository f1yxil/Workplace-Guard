"""Quality gates must measure usable face detail, not capture resolution.

These fixtures contain gradients, soft skin contours, eyes and mouth features.
They reproduce the high-resolution false-blur regression without depending on
private photographs or embedding an owner's biometric data in the test suite.
"""

import cv2
import numpy as np
import pytest

from workplace_guard.face_quality import assess_face, enrollment_quality_score


def face_fixture(scale=1, *, blur=0.8):
    face = np.full((128, 112, 3), 130, np.uint8)
    cv2.ellipse(face, (56, 65), (43, 58), 0, 0, 360, (138, 159, 183), -1)
    for x in (35, 77):
        cv2.ellipse(face, (x, 45), (13, 6), 0, 0, 360, (190, 205, 215), -1)
        cv2.circle(face, (x, 45), 4, (38, 42, 47), -1)
        cv2.line(face, (x - 12, 33), (x + 10, 32), (45, 52, 65), 3)
    cv2.line(face, (56, 55), (49, 79), (95, 108, 123), 2)
    cv2.ellipse(face, (56, 94), (20, 6), 0, 0, 180, (65, 77, 112), 3)
    face = cv2.GaussianBlur(face, (0, 0), blur)
    face = cv2.resize(face, (112 * scale, 128 * scale), interpolation=cv2.INTER_CUBIC)
    frame = np.full((176 * scale, 160 * scale, 3), 130, np.uint8)
    frame[24 * scale:152 * scale, 24 * scale:136 * scale] = face
    box = (24 * scale, 24 * scale, 112 * scale, 128 * scale)
    landmarks = np.array([(35, 45), (77, 45), (56, 68), (42, 94), (70, 94)],
                         dtype=np.float32) * scale + 24 * scale
    return frame, box, landmarks


@pytest.mark.parametrize("scale", [1, 2, 3, 4])
def test_good_face_is_not_rejected_when_camera_resolution_increases(scale):
    frame, box, landmarks = face_fixture(scale)
    quality = assess_face(frame, box, .99, landmarks, enrollment=True)
    assert quality.reason is None
    assert quality.negative_allowed
    assert quality.metrics["normalized_sharpness"] >= 35
    assert quality.metrics["quality_height"] == 128
    if scale > 1:
        # The old native-resolution threshold would have rejected these frames.
        assert quality.metrics["raw_sharpness"] < 35


def test_blur_score_has_comparable_units_at_different_capture_sizes():
    scores = []
    for scale in (1, 2, 3, 4):
        frame, box, landmarks = face_fixture(scale)
        scores.append(assess_face(frame, box, .99, landmarks).metrics["normalized_sharpness"])
    assert min(scores) / max(scores) > .8


@pytest.mark.parametrize("scale", [1, 2, 3, 4])
@pytest.mark.parametrize("enrollment", [False, True])
def test_actual_blur_still_fails_and_cannot_provide_non_owner_evidence(scale, enrollment):
    frame, box, landmarks = face_fixture(scale, blur=3)
    quality = assess_face(frame, box, .99, landmarks, enrollment=enrollment)
    assert quality.reason == "face_blurred"
    assert not quality.negative_allowed
    assert quality.metrics["normalized_sharpness"] < 20


@pytest.mark.parametrize("problem, expected", [
    ("dark", "face_too_dark"), ("bright", "face_too_bright"),
    ("eye_hidden", "eye_region_not_visible"), ("landmarks", "landmarks_unavailable"),
    ("head_turn", "extreme_head_pose"),
])
@pytest.mark.parametrize("enrollment", [False, True])
def test_shared_gate_keeps_other_quality_failures_distinct(problem, expected, enrollment):
    frame, box, landmarks = face_fixture(3)
    if problem in {"dark", "bright"}:
        frame[:] = 15 if problem == "dark" else 250
    elif problem == "eye_hidden":
        frame[35 * 3 + 24 * 3:55 * 3 + 24 * 3, 23 * 3 + 24 * 3:47 * 3 + 24 * 3] = 130
    elif problem == "landmarks":
        landmarks = None
    else:
        landmarks[2, 0] = landmarks[1, 0] + 8
    quality = assess_face(frame, box, .99, landmarks, enrollment=enrollment)
    assert quality.reason == expected
    assert not quality.negative_allowed


def test_registration_and_monitoring_keep_same_canonical_sharpness_measurement():
    frame, box, landmarks = face_fixture(3)
    enrollment = assess_face(frame, box, .99, landmarks, enrollment=True)
    monitoring = assess_face(frame, box, .99, landmarks)
    assert enrollment.metrics["normalized_sharpness"] == monitoring.metrics["normalized_sharpness"]
    assert enrollment.metrics["raw_sharpness"] == monitoring.metrics["raw_sharpness"]
    assert enrollment.metrics["sharpness_threshold"] == 35
    assert monitoring.metrics["sharpness_threshold"] == 20


@pytest.mark.parametrize('blur', [.8, 3.])
def test_omitting_native_sharpness_diagnostics_preserves_quality_decision(blur):
    frame, box, landmarks = face_fixture(4, blur=blur)
    full = assess_face(frame, box, .99, landmarks)
    monitoring = assess_face(frame, box, .99, landmarks, raw_diagnostics=False)
    assert (monitoring.reason, monitoring.outcome, monitoring.negative_allowed) == (
        full.reason, full.outcome, full.negative_allowed)
    assert monitoring.metrics == {key: value for key, value in full.metrics.items()
                                  if key not in {'raw_sharpness', 'sharpness'}}


def test_enrollment_does_not_accept_a_cropped_face_even_if_sharp():
    frame, box, landmarks = face_fixture(2)
    quality = assess_face(frame, box, .99, landmarks, enrollment=True,
                          original_box=(box[0], box[1], box[2] * 1.3, box[3]))
    assert quality.reason == "face_partially_outside_frame"
    assert quality.outcome == "OCCLUDED"
    assert not quality.negative_allowed


def test_quality_burst_ranking_prefers_clearer_accepted_face_without_unbounded_noise_bonus():
    baseline = {"normalized_sharpness": 40, "brightness": 128, "face_confidence": .99}
    assert enrollment_quality_score(baseline | {"normalized_sharpness": 100}) > enrollment_quality_score(baseline)
    assert enrollment_quality_score(baseline | {"normalized_sharpness": 1000000}) == enrollment_quality_score(
        baseline | {"normalized_sharpness": 300})
    assert enrollment_quality_score(baseline | {"brightness": 180}) < enrollment_quality_score(baseline)


@pytest.mark.parametrize("metrics", [{}, {"normalized_sharpness": float("nan"), "brightness": 128,
                                        "face_confidence": .99},
                                    {"normalized_sharpness": 90, "brightness": "invalid",
                                     "face_confidence": .99}])
def test_invalid_diagnostic_metrics_cannot_become_best_burst_candidate(metrics):
    assert enrollment_quality_score(metrics) == 0

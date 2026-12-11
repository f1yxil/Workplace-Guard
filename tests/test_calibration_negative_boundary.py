"""Owner acceptance and strong rejection must not share an unsafe boundary."""
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.identity_calibration import non_owner_cutoff
from workplace_guard.tracking import TrackedDetection


def _profile(tmp_path):
    # Three similar frontal views and one legitimate different view. Its
    # independent top-two similarity is below the existing positive threshold.
    samples = []
    for axis in (1, 2, 3):
        value = np.zeros(128, np.float32)
        value[0], value[axis] = 1., .2
        samples.append(value)
    variation = np.zeros(128, np.float32)
    variation[0], variation[4] = .6, .8
    samples.append(variation)
    profile = OwnerProfile(tmp_path)
    profile.enroll(samples, _previous_calibration={"threshold": .75})
    return profile, variation


def test_owner_view_below_acceptance_is_uncertain_not_proof_of_another_person(tmp_path):
    profile, variation = _profile(tmp_path)
    original = profile.path.read_bytes()
    # A separate view, not the stored sample's self-similarity of one.
    variation = variation.copy()
    variation[4], variation[5] = 0., .8
    now = [10.]
    identity = FaceIdentity(profile, threshold=.45, use_calibration=True,
                            interval_frames=1, debug=True, clock=lambda: now[0])
    identity.inspect = Mock(return_value=[FaceSample((20, 10, 40, 40), variation)])
    person = TrackedDetection(1, Detection((0, 0, 100, 160), .9), "confirmed", "test", True)
    frame = np.zeros((200, 200, 3), np.uint8)
    for _ in range(8):
        now[0] += .25
        result = identity.update(frame, [person])[0]
        assert result.status == "unknown"
        assert result.debug["mismatch_count"] == 0
        assert result.debug["outcome"] == "uncertain_match"
    assert identity.threshold == .75
    assert identity.non_owner_threshold < .55
    assert profile.path.read_bytes() == original


def test_conservative_negative_boundary_still_confirms_quality_non_owner(tmp_path):
    profile, _ = _profile(tmp_path)
    query = np.zeros(128, np.float32)
    query[10] = 1
    now = [10.]
    identity = FaceIdentity(profile, use_calibration=True, interval_frames=1, clock=lambda: now[0])
    identity.inspect = Mock(return_value=[FaceSample((20, 10, 40, 40), query)])
    person = TrackedDetection(1, Detection((0, 0, 100, 160), .9), "confirmed", "test", True)
    states = []
    for _ in range(3):
        now[0] += .25
        states.append(identity.update(np.zeros((200, 200, 3), np.uint8), [person])[0].status)
    assert states == ["unknown", "unknown", "stranger"]


@pytest.mark.parametrize("audit", [{}, {"leave_one_out_min": None}, {"leave_one_out_min": float("nan")},
                                   {"leave_one_out_min": True}])
def test_missing_or_invalid_independent_audit_keeps_original_negative_boundary(audit):
    assert non_owner_cutoff(.7, audit) == pytest.approx(.62)


def test_personal_audit_cannot_make_negative_boundary_less_conservative():
    assert non_owner_cutoff(.45, {"leave_one_out_min": .9}) == pytest.approx(.37)
    assert non_owner_cutoff(.7, {"leave_one_out_min": .6}) == pytest.approx(.52)


def test_large_custom_margin_keeps_temporal_margin_valid():
    cutoff = non_owner_cutoff(.45, {"leave_one_out_min": .25}, margin=.4)
    assert 0 < cutoff < .45

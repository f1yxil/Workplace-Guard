"""Fresh pose proof survives score jitter; body/identity trust never becomes permanent.

These regressions use the production person tracker, identity and security
state machines with controlled face outputs. They are not webcam accuracy tests.
"""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.pose_validator import PoseDecision
from workplace_guard.security import SecurityStateMachine
from workplace_guard.tracking import PersonTracker, TrackingConfig


@pytest.fixture
def sequence(tmp_path):
    clock = Mock(return_value=10.)
    pose = Mock()
    pose.validate.return_value = PoseDecision(True, "pose: head and shoulders")
    tracker = PersonTracker(TrackingConfig(confirm_frames=2, pose_confirmations=2,
        pose_cache_seconds=.6, pose_recheck_frames=8), pose, clock)
    basis = np.eye(128, dtype=np.float32)
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([basis[0] + .15*basis[i] for i in (1, 2, 3)])
    identity = FaceIdentity(profile, confirm_frames=4, interval_frames=1, clock=clock)
    identity.inspect = Mock(return_value=[FaceSample((50, 20, 60, 70), basis[0], .99)])
    security = SecurityStateMachine(confirm_frames=1, clock=clock)
    frame = np.zeros((240, 320, 3), np.uint8)
    body = Detection((20, 0, 160, 220), .69)

    def step(score=.69, *, dt=.05, people=None):
        clock.return_value += dt
        tracks = tracker.update(frame, people if people is not None else [replace(body, score=score)])
        identities = identity.update(frame, tracks)
        return tracks, identities, security.update(tracks, identities)

    return step, clock, pose, identity, body


def test_visible_owner_does_not_lose_identity_when_yolo_score_crosses_pose_cutoff(sequence):
    step, _, pose, identity, _ = sequence
    for _ in range(8):
        tracks, identities, decision = step()
    assert decision.state == "SAFE"
    assert pose.validate.call_count == 2
    epoch = identities[0].identity_epoch
    # Previously every .71 frame erased the two accepted poses, and .69 then
    # became candidate/UNKNOWN despite an unchanged body and good owner face.
    for score in [.71, .69] * 3:
        tracks, identities, decision = step(score)
        assert tracks[0].state == "confirmed"
        assert identities[0].status == "owner"
        assert identities[0].identity_epoch == epoch
        assert decision.state == "SAFE"
    assert identity.threshold == .45 and identity.hold_seconds == 2.


def test_expired_anatomy_cannot_be_refreshed_by_high_scores(sequence):
    step, _, pose, _, _ = sequence
    for _ in range(8):
        step()
    step(.71, dt=.7)
    before = pose.validate.call_count
    tracks, identities, decision = step(.69)
    assert pose.validate.call_count == before + 1
    # The high score did not refresh anatomy. A NEW accepted check did, so an
    # already admitted continuous body need not become candidate again.
    assert tracks[0].state == "confirmed"
    assert identities[0].status == "owner"
    assert decision.state == "SAFE"
    assert step(.69)[0][0].state == "confirmed"


def test_rejected_pose_immediately_revokes_person_confirmation(sequence):
    step, _, pose, _, _ = sequence
    for _ in range(8):
        step()
    step(.71, dt=.7)
    pose.validate.return_value = PoseDecision(False, "pose: no keypoints")
    tracks, identities, decision = step(.69)
    assert tracks[0].state == "candidate"
    assert identities[0].status == "unknown"
    assert decision.state == "UNKNOWN"


def test_a_new_doubtful_chair_cannot_inherit_pose_or_owner_history(sequence):
    step, _, pose, _, _ = sequence
    for _ in range(8):
        _, previous, _ = step()
    step(people=[], dt=.7)
    pose.validate.return_value = PoseDecision(False, "pose: no keypoints")
    tracks, identities, decision = step(.69)
    assert tracks[-1].track_id != previous[0].track_id
    assert tracks[-1].state == "candidate"
    assert identities[-1].status == "unknown"
    assert not identities[-1].ever_owner_confirmed
    assert decision.state == "UNKNOWN"


def test_protection_evidence_available_without_debug_and_has_no_biometric_vectors(sequence):
    step, _, _, identity, _ = sequence
    for _ in range(8):
        _, identities, _ = step()
    result = identities[0]
    assert result.debug == {}
    assert result.evidence["outcome"] == "owner_match"
    assert result.evidence["face_quality"] == "VALID"
    assert result.evidence["person_confirmed"]
    assert result.evidence["identity_state"] == "OWNER_CONFIRMED"
    assert result.evidence["owner_votes"] >= 4
    assert "embedding" not in result.evidence
    assert "landmarks" not in result.evidence
    assert "template_similarities" not in result.evidence
    assert all(not isinstance(value, np.ndarray) for value in result.evidence.values())
    identity.inspect.return_value = [FaceSample((50, 20, 60, 70), None, .99,
        quality_reason="eye_region_not_visible", quality_outcome="OCCLUDED")]
    _, identities, decision = step()
    evidence = identities[0].evidence
    assert decision.state == "OWNER_TRACKED"
    assert evidence["face_quality"] == "OCCLUDED"
    assert not evidence["negative_evidence_allowed"]
    assert evidence["consecutive_mismatches"] == 0
    assert evidence["similarity"] is None


def test_protection_evidence_cannot_authorize_a_candidate_body(sequence):
    step, _, pose, _, _ = sequence
    for _ in range(8):
        step()
    step(.71, dt=.7)
    pose.validate.return_value = PoseDecision(False, "pose: no keypoints")
    _, identities, _ = step(.69)
    assert identities[0].evidence["person_confirmed"] is False
    assert identities[0].evidence["negative_evidence_allowed"] is False
    assert identities[0].evidence["identity_state"] == "IDENTITY_UNCERTAIN"


def test_retained_non_owner_status_does_not_fabricate_fresh_negative_evidence(sequence):
    step, _, _, identity, _ = sequence
    for _ in range(8):
        step()
    other = np.eye(128, dtype=np.float32)[100]
    identity.inspect.return_value = [FaceSample((50, 20, 60, 70), other, .99)]
    for _ in range(3):
        _, identities, _ = step()
    confirmed = identities[0]
    evidence = confirmed.evidence
    assert confirmed.status == "stranger"
    assert evidence["outcome"] == "strong_non_owner_match"
    assert evidence["face_quality"] == "VALID"
    assert evidence["negative_evidence_allowed"]
    assert evidence["non_owner_votes"] == evidence["consecutive_mismatches"] == 3
    assert evidence["similarity"] <= evidence["non_owner_threshold"]
    identity.inspect.return_value = []
    _, identities, _ = step()
    # A bounded retained identity may keep the incident visible, but must not
    # allow OS-lock policy to treat a missing face as a fourth negative check.
    retained = identities[0]
    assert retained.status == "stranger"
    assert retained.evidence["outcome"] == "face_not_found"
    assert not retained.evidence["negative_evidence_allowed"]
    assert retained.evidence["consecutive_mismatches"] == 0
    assert retained.evidence["similarity"] is None
    assert retained.evidence["checked_at"] > evidence["checked_at"]
    assert evidence["outcome"] == "strong_non_owner_match"  # Prior snapshot is immutable in time.

"""Exercise the evidence boundaries seen in the five-minute owner replay."""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.identity import FaceIdentity, FaceSample, IdentityResult, OwnerProfile
from workplace_guard.identity_continuity import TrackContinuity
from workplace_guard.security import SecurityStateMachine
from workplace_guard.tracking import TrackedDetection


BODY = TrackedDetection(1, Detection((10, 10, 180, 210), .95), "confirmed", "test", True)


def test_frontal_glimpse_requires_four_distinct_frames_and_a_unique_body(tmp_path):
    basis = np.eye(128, dtype=np.float32)
    profile = OwnerProfile(tmp_path/"profile")
    profile.enroll([basis[0]+.1*basis[i] for i in (1, 2, 3)])
    clock = Mock(return_value=0.)
    engine = FaceIdentity(profile, clock=clock, interval_seconds=.3, confirm_frames=4,
                          continuity_enabled=True)
    engine.inspect = Mock(return_value=[FaceSample((50, 25, 65, 90), basis[0], .99)])
    frame = np.full((240, 240, 3), 95, np.uint8)
    # At startup there is no previous owner to anchor the track. A single
    # positive schedules new checks while the short frontal view lasts.
    for i, t in enumerate((0., .15, .30, .45)):
        clock.return_value = t
        result, = engine.update(frame, [BODY], captured_at=t)
        assert result.evidence["owner_votes"] == i+1
        assert (result.status == "owner") == (i == 3)
    clock.return_value = 1.24
    crossing = replace(BODY, track_id=2, state="candidate")
    a, b = engine.update(frame, [BODY, crossing], captured_at=1.24)
    assert a.evidence["outcome"] == "ambiguous_face_association"
    assert a.evidence["owner_votes"] == 0
    assert a.status == b.status == "unknown"
    for i, t in enumerate((1.55, 1.70, 1.85, 2.0)):
        clock.return_value = t
        result, = engine.update(frame, [BODY], captured_at=t)
        assert result.evidence["owner_votes"] == i+1
        assert (result.status == "owner") == (i == 3)


def test_two_failed_views_of_one_head_cannot_produce_an_embedding():
    points = np.float32([[12, 20], [30, 21], [32, 48], [24, 69], [39, 68]])
    first = FaceSample((1, 2, 90, 110), None, .87, points, "low_detection_confidence")
    retry = replace(first, landmarks=points+4)
    assert FaceIdentity._same_unusable_face(first, retry)
    assert not FaceIdentity._same_unusable_face(first, replace(retry, landmarks=points+20))
    assert not FaceIdentity._same_unusable_face(first, replace(retry, box=(41, 2, 90, 110)))
    assert not FaceIdentity._same_unusable_face(first, replace(retry, embedding=np.ones(128)))


def test_neutral_clothing_tolerates_sensor_tint_but_rejects_dark_replacement():
    tracker = TrackContinuity(1, 1)
    def measure(t, color, **face):
        image = np.full((250, 250, 3), color, np.uint8)
        return tracker.observe(image, BODY.detection.box, now=t, track_id=1, identity_epoch=1, **face)
    measure(1., (199, 202, 200), face_confirmed=True, face_checked_at=1., face_outcome="owner_match")
    assert measure(1.2, (202, 199, 200)).tracking_retained
    replacement = measure(1.4, (26, 26, 26))
    assert not replacement.owner_authorized and not replacement.tracking_retained


@pytest.mark.parametrize("fresh_first", [True, False])
def test_real_inference_latency_does_not_discard_first_fresh_solo_vote(fresh_first):
    now = Mock(return_value=10.08)
    policy = SecurityStateMachine(3, clock=now)
    first = IdentityResult(1, "unknown", None, "", identity_epoch=1, evidence={
        "owner_window_started_at": 10., "checked_at": 10., "owner_votes": 1,
        "first_solo_vote_at": 10. if fresh_first else None})
    assert policy.update([BODY], [first]).state == "UNKNOWN"
    now.return_value = 11.
    final = replace(first, status="owner", owner_basis="OWNER_FACE_CONFIRMED", evidence={
        "outcome": "owner_match", "face_quality": "VALID", "non_owner_votes": 0,
        "owner_window_started_at": 10., "checked_at": 10.94, "biometric_at": 10.94,
        "owner_votes": 4, "biometric_new": True})
    assert policy.update([BODY], [final]).state == ("SAFE" if fresh_first else "UNKNOWN")


@pytest.mark.parametrize("disruption", [None, "competing_body", "new_epoch", "cached", "old_result"])
def test_security_counts_only_fresh_votes_during_uninterrupted_solo_presence(disruption):
    now = Mock(return_value=10.)
    machine = SecurityStateMachine(confirm_frames=3, clock=now)
    ident = IdentityResult(1, "unknown", None, "", identity_epoch=1)
    machine.update([BODY], [ident])
    now.return_value = 10.4
    if disruption == "competing_body":
        machine.update([BODY, replace(BODY, track_id=2, state="candidate")], [ident])
    if disruption == "new_epoch":
        ident = replace(ident, identity_epoch=2)
    now.return_value = 11.
    checked = 10.45 if disruption == "old_result" else 11.
    owner = replace(ident, status="owner", owner_basis="OWNER_FACE_CONFIRMED", evidence={
        "owner_votes": 4, "biometric_new": disruption != "cached", "outcome": "owner_match",
        "face_quality": "VALID", "non_owner_votes": 0, "owner_window_started_at": 10.1,
        "checked_at": checked, "biometric_at": checked})
    decision = machine.update([BODY], [owner])
    assert decision.state == ("SAFE" if disruption is None else "UNKNOWN")

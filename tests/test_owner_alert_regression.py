"""Policy boundary observed on the laptop: partial positive evidence at the alert deadline."""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np

from workplace_guard.detection import Detection
from workplace_guard.identity import FaceIdentity, FaceSample, IdentityResult, OwnerProfile
from workplace_guard.security import SecurityStateMachine
from workplace_guard.tracking import TrackedDetection


def test_recent_owner_vote_gets_one_bounded_opportunity_to_finish():
    clock = Mock(return_value=0.)
    machine = SecurityStateMachine(1, clock=clock)
    track = TrackedDetection(1, Detection((0, 0, 100, 150), .95), "confirmed", "test", True)
    identity = IdentityResult(1, "unknown", None, "", track_appeared_at=0., identity_epoch=1)

    def step(at, count, votes, until):
        clock.return_value = at
        item = replace(identity, checked_at=at, identity_checks=count,
                       evidence={"owner_votes": votes, "candidate_until": until})
        return machine.update([track], [item])

    assert step(0., 1, 0, None).state == "UNKNOWN"
    assert step(4., 2, 0, None).state == "UNKNOWN"
    assert step(10.063, 3, 1, 13.063).state == "UNKNOWN"
    assert step(10.878, 4, 1, 13.063).state == "UNKNOWN"
    # An isolated accidental match cannot indefinitely defer a genuine event.
    assert step(13.1, 6, 1, 16.).kind == "UNVERIFIED_PERSON"
    stranger = replace(identity, status="stranger")
    assert machine.update([track], [stranger]).kind == "NON_OWNER"


def test_disagreement_between_registered_views_is_not_a_strong_negative(tmp_path):
    profile = OwnerProfile(tmp_path/"profile")
    basis = np.eye(128, dtype=np.float32)
    profile.enroll([basis[0], .65*basis[0]+.76*basis[1],
                    .65*basis[0]+.72*basis[1]+.22*basis[2]])
    clock = Mock(return_value=0.)
    engine = FaceIdentity(profile, clock=clock, interval_frames=1)
    track = TrackedDetection(1, Detection((0, 0, 120, 180), .95), "confirmed", "test", True)
    # Best registered view matches, but top-two mean is below the negative cutoff.
    probe = .50*basis[0] - .5*basis[1] + np.sqrt(.5)*basis[3]
    engine.inspect = Mock(return_value=[FaceSample((25, 20, 60, 80), probe, .99)])
    for i in range(6):
        clock.return_value = i*.3
        result = engine.update(np.zeros((200,160,3), np.uint8), [track])[0]
        assert result.evidence["outcome"] == "uncertain_match"
        assert result.status == "unknown"


def test_one_unstable_mouth_landmark_only_merges_in_single_face_retry():
    points = np.array([(30,35),(70,35),(50,55),(35,75),(65,75)], dtype=float)
    retry_points = points.copy()
    retry_points[-1,0] += 20
    original = FaceSample((10,10,80,90), None, .95, points)
    retry = replace(original, landmarks=retry_points)
    assert FaceIdentity._same_face_hypothesis(original, retry, single_view_retry=True)
    assert not FaceIdentity._same_face_hypothesis(original, retry)
    retry_points[1,0] += 14
    assert not FaceIdentity._same_face_hypothesis(original, retry, single_view_retry=True)


def test_reverification_after_brief_crossing_has_no_authority_and_expires():
    clock = Mock(return_value=0.)
    machine = SecurityStateMachine(1, clock=clock)
    track = TrackedDetection(1, Detection((0, 0, 100, 150), .95), "confirmed", "test", True)
    identity = IdentityResult(1, "unknown", None, "", track_appeared_at=0., identity_epoch=1)
    machine.update([track], [identity])
    for now, age in [(5.1, 8.36), (5.8, 9.06), (7., 10.26)]:
        clock.return_value = now
        item = replace(identity, checked_at=now, identity_checks=8,
                       evidence={"outcome":"face_not_found","last_owner_confirmation_age":age})
        result = machine.update([track], [item])
        assert result.state == ("UNKNOWN" if age < 10 else "ALERT")
        assert result.owner_present is None


def test_cached_owner_face_during_candidate_crossing_cannot_confirm_replacement(tmp_path):
    basis = np.eye(128, dtype=np.float32)
    profile = OwnerProfile(tmp_path/"profile")
    profile.enroll([basis[0]+.1*basis[i] for i in range(1,4)])
    clock = Mock(return_value=0.)
    engine = FaceIdentity(profile, clock=clock, interval_frames=1,
                          interval_seconds=.3, continuity_enabled=True, confirm_frames=4)
    track = TrackedDetection(1, Detection((10, 10, 180, 200), .95), "confirmed", "test", True)
    crossing = replace(track, track_id=2, state="candidate")
    frame = np.full((230,220,3), 90, np.uint8)
    engine.inspect = Mock(return_value=[FaceSample((35, 20, 80, 90), basis[0], .99)])
    for i in range(4):
        clock.return_value = i*.31
        item = engine.update(frame, [track], captured_at=clock.return_value)[0]
    assert item.status == "owner"
    clock.return_value += .05
    crossed = engine.update(frame,[track,crossing],captured_at=clock.return_value)[0]
    assert crossed.status == "unknown" and crossed.evidence["owner_votes"] == 0
    clock.return_value += .31
    assert engine.update(frame,[track],captured_at=clock.return_value)[0].status == "unknown"

"""Actual FaceIdentity + Security sequences; fake faces, never claimed accuracy."""
from dataclasses import replace
from unittest.mock import Mock
import numpy as np
import pytest
from workplace_guard.detection import Detection
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.security import SecurityStateMachine
from workplace_guard.tracking import TrackedDetection
from workplace_guard.protection import ProtectionConfig, ProtectionPolicy, ProtectionObservation, ProtectionTrack


@pytest.fixture
def scene(tmp_path):
    basis = np.eye(128, dtype=np.float32)
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([basis[0] + .1*basis[index] for index in (1, 2, 3)])
    clock = Mock(return_value=10.)
    engine = FaceIdentity(profile, confirm_frames=4, interval_frames=1, hold_seconds=2,
                          clock=clock, continuity_enabled=True, continuity_seconds=5, debug=True)
    engine.inspect = Mock()
    security = SecurityStateMachine(confirm_frames=1, clock=clock)
    frame = np.full((360, 640, 3), (70, 150, 210), dtype=np.uint8)
    track = TrackedDetection(1, Detection((10, 10, 180, 320), .9), "confirmed", "test", True)
    face = FaceSample((65, 25, 70, 80), basis[0], .99)
    def step(faces=None, tracks=None, *, elapsed=.25, image=None, generation=0):
        clock.return_value += elapsed
        engine.inspect.return_value = [face] if faces is None else faces
        current = [track] if tracks is None else tracks
        identities = engine.update(frame if image is None else image, current,
                                   captured_at=clock.return_value, camera_generation=generation)
        return security.update(current, identities), identities
    for _ in range(5):
        decision, identities = step()
    assert decision.state == "SAFE" and identities[0].owner_basis == "OWNER_FACE_CONFIRMED"
    return step, engine, clock, frame, track, face


@pytest.mark.parametrize("outcome", ["missing", "occluded", "blur", "head_pose"])
def test_continuous_head_turn_does_not_claim_new_biometry_or_alert(scene, outcome):
    step, engine, clock, frame, track, face = scene
    faces = [] if outcome == "missing" else [replace(face, embedding=None,
        quality_reason="extreme_head_pose" if outcome == "head_pose" else "face_blurred",
        quality_outcome="OCCLUDED" if outcome == "occluded" else "LOW_QUALITY")]
    for _ in range(12):
        decision, identities = step(faces)
        assert decision.state == "OWNER_TRACKED"
        assert identities[0].owner_basis == "OWNER_TRACK_CONTINUITY"
        assert identities[0].evidence["biometric_new"] is False
    for _ in range(10):
        decision, identities = step(faces)
        assert decision.state != "ALERT"
    assert decision.state == "UNKNOWN"
    assert identities[0].owner_basis == "OWNER_REVERIFICATION_REQUIRED"
    for index in range(4):
        decision, identities = step()
        if index < 3:
            assert decision.state != "SAFE"
    assert decision.state == "SAFE"


@pytest.mark.parametrize("new_id", [1, 2])
def test_body_absence_then_replacement_in_same_clothes_does_not_inherit_safe(scene, new_id):
    step, engine, clock, frame, track, face = scene
    step([], [replace(track, visible=False)])
    replacement = replace(track, track_id=new_id)
    for _ in range(8):
        decision, identities = step([], [replacement])
        assert decision.state != "SAFE"
        assert identities[0].status != "owner"


def test_crossing_discards_old_face_votes_and_requires_fresh_window(scene):
    step, engine, clock, frame, track, face = scene
    other = replace(track, track_id=2, detection=Detection((60, 10, 180, 320), .9))
    decision, _ = step([], [track, other])
    assert decision.state != "SAFE"
    for index in range(4):
        decision, identities = step()
        if index < 3:
            assert identities[0].status != "owner"
    assert decision.state == "SAFE"


def test_owner_with_clearly_separate_second_person_then_return_to_safe(scene):
    step, engine, clock, frame, track, face = scene
    other = replace(track, track_id=2, detection=Detection((330, 10, 180, 320), .9))
    for _ in range(7):
        decision, identities = step([face], [track, other])
        assert decision.state == "WARNING"
        assert identities[0].status == "owner"
        assert identities[1].status == "unknown"
    decision, _ = step()
    assert decision.state == "SAFE"


def test_generation_change_and_appearance_replacement_need_fresh_biometry(scene):
    step, engine, clock, frame, track, face = scene
    decision, identities = step([], generation=1)
    assert decision.state != "SAFE"
    for _ in range(4):
        decision, identities = step(generation=1)
    assert decision.state == "SAFE"
    replacement = np.full_like(frame, (210, 30, 20))
    decision, identities = step([], image=replacement, generation=1)
    assert decision.state != "SAFE"
    assert identities[0].evidence["continuity_reason"] == "appearance_discontinuity"


def test_one_bad_score_not_non_owner_but_three_qualified_scores_are(scene):
    step, engine, clock, frame, track, face = scene
    stranger = replace(face, embedding=np.eye(128, dtype=np.float32)[100])
    decision, identities = step([stranger])
    assert decision.state == "OWNER_TRACKED"
    assert identities[0].status == "owner"
    for _ in range(2):
        decision, identities = step([stranger])
    assert decision.state == "ALERT"
    assert identities[0].owner_basis == "CONFIRMED_NON_OWNER"


@pytest.mark.parametrize("basis", ["OWNER_TRACK_CONTINUITY", "OWNER_FACE_CONFIRMED", "OWNER_REVERIFICATION_REQUIRED", "UNKNOWN_PERSON"])
def test_conflicting_continuity_proof_never_authorizes_native_lock(basis):
    policy = ProtectionPolicy(ProtectionConfig(enabled=True, mode="windows_lock", delay_seconds=3))
    for i in range(28):
        now = i*.25
        track = ProtectionTrack(1, 1, "CONFIRMED_NON_OWNER", now, "VALID", 5, 5,
            False, True, True, "strong_non_owner_match", True, .1, .37, 5, .99, basis)
        result = policy.evaluate(ProtectionObservation(now, "ALERT", "NON_OWNER", "episode",
            (track,), True, True, now, True))
        assert result.action != "lock"

"""Visible candidate demotion must suspend, not renew or transfer, owner proof.

This reproduces the log sequence at 23:30:32 on 24 October: a continuously
visible track4 briefly became candidate while its temporal owner was valid.
These are controlled regression sequences, not measured webcam accuracy.
"""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.identity_continuity import TrackContinuity
from workplace_guard.identity_recorder import safe_identity_detail
from workplace_guard.tracking import TrackedDetection


BOX = (20, 10, 160, 220)


def image(color=(190, 60, 20)):
    return np.full((260, 320, 3), color, dtype=np.uint8)


def observe(engine, at, *, frame=None, **kwargs):
    return engine.observe(image() if frame is None else frame, BOX,
        now=at, frame_at=at, track_id=kwargs.pop("track_id", 1),
        identity_epoch=kwargs.pop("identity_epoch", 1), **kwargs)


def anchored():
    engine = TrackContinuity(1, 1)
    result = observe(engine, 10., face_confirmed=True, face_checked_at=10.,
                     face_outcome="owner_match")
    assert result.owner_authorized
    return engine


def test_visible_candidate_suspends_authorization_then_resumes_same_absolute_deadline():
    engine = anchored()
    candidate = observe(engine, 10.2, person_confirmed=False)
    assert not candidate.owner_authorized
    assert candidate.reason == "person_confirmation_suspended"
    assert candidate.biometric_at == 10.
    assert candidate.remaining_seconds == pytest.approx(1.8)
    resumed = observe(engine, 10.4, face_outcome="face_not_found")
    assert resumed.owner_authorized
    assert resumed.state == "OWNER_TRACK_CONTINUITY"
    assert resumed.biometric_at == 10. and not resumed.biometric_new
    assert resumed.remaining_seconds == pytest.approx(1.6)


def test_candidates_cannot_renew_face_anchor_or_extend_deadline_even_with_positive_flag():
    engine = anchored()
    for at in (10.3, 10.6, 10.9, 11.2, 11.5, 11.8):
        result = observe(engine, at, person_confirmed=False,
            face_confirmed=True, face_checked_at=at, face_outcome="owner_match")
        assert not result.owner_authorized and not result.biometric_new
        assert result.biometric_at == 10.
    expired = observe(engine, 12.)
    assert not expired.owner_authorized
    assert expired.reason == "biometric_reverification_deadline"
    assert not observe(engine, 12.2).owner_authorized


def test_never_face_confirmed_candidate_does_not_anchor_on_appearance_or_positive_flag():
    engine = TrackContinuity(1, 1)
    result = observe(engine, 10., person_confirmed=False,
        face_confirmed=True, face_checked_at=10., face_outcome="owner_match")
    assert not result.owner_authorized and not result.biometric_new
    assert not observe(engine, 10.2).owner_authorized


@pytest.mark.parametrize("disruption,reason", [
    ({"visible": False}, "person_observation_unreliable"),
    ({"association_reliable": False}, "face_person_association_ambiguous"),
    ({"other_boxes": [(30, 15, 160, 220)]}, "person_crossing_or_occlusion"),
    ({"frame": image((20, 70, 220))}, "appearance_discontinuity"),
    ({"track_id": 2}, "track_epoch_or_camera_changed"),
    ({"identity_epoch": 2}, "track_epoch_or_camera_changed"),
    ({"generation": 1}, "track_epoch_or_camera_changed"),
])
def test_candidate_cannot_hide_camera_identity_crossing_or_replacement_veto(disruption, reason):
    engine = anchored()
    result = observe(engine, 10.2, person_confirmed=False, **disruption)
    assert not result.owner_authorized and result.reason == reason
    assert not observe(engine, 10.4,
        **{key: value for key, value in disruption.items()
           if key in {"track_id", "identity_epoch", "generation"}}).owner_authorized


def test_candidate_observation_gap_is_still_destructive():
    engine = anchored()
    assert not observe(engine, 10.8, person_confirmed=False).owner_authorized
    assert not observe(engine, 11.).owner_authorized


def test_candidate_suspend_reason_survives_diagnostic_allowlist():
    assert safe_identity_detail({"continuity_reason": "person_confirmation_suspended"}) == {
        "continuity_reason": "person_confirmation_suspended"}


def test_face_identity_visible_candidate_keeps_reference_but_never_authorizes_candidate(tmp_path):
    unit = np.eye(128, dtype=np.float32)
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([unit[0]+.1*unit[i] for i in (1, 2, 3)])
    clock = Mock(return_value=10.)
    identity = FaceIdentity(profile, confirm_frames=4, interval_frames=1,
        interval_seconds=.3, hold_seconds=2., clock=clock,
        continuity_enabled=True, debug=True)
    face = FaceSample((55, 20, 50, 65), unit[0], .99)
    identity.inspect = Mock(return_value=[face])
    confirmed = TrackedDetection(1, Detection(BOX, .9), "confirmed", "test", True)
    for _ in range(5):
        clock.return_value += .31
        previous = identity.update(image(), [confirmed], captured_at=clock.return_value)[0]
    assert previous.status == "owner"
    biometric_at = previous.evidence["biometric_at"]
    owner_votes = previous.evidence["owner_votes"]
    clock.return_value += .1
    candidate = identity.update(image(), [replace(confirmed, state="candidate")],
        captured_at=clock.return_value)[0]
    assert candidate.status == "unknown"
    assert candidate.debug["continuity_reason"] == "person_confirmation_suspended"
    assert candidate.evidence["owner_votes"] == owner_votes
    identity.inspect.return_value = []
    clock.return_value += .31
    resumed = identity.update(image(), [confirmed], captured_at=clock.return_value)[0]
    assert resumed.status == "owner"
    assert resumed.owner_basis == "OWNER_TRACK_CONTINUITY"
    assert resumed.evidence["biometric_at"] == biometric_at
    assert not resumed.evidence["biometric_new"]
    assert resumed.debug["continuity_reason"] == "same_visible_face_anchored_person"


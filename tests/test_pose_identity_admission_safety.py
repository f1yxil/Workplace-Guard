"""Pose continuity cannot quietly bypass initial anatomy admission.

This uses controlled classifier responses; no camera or real biometrics.
"""
from unittest.mock import Mock

import numpy as np

from workplace_guard.detection import Detection
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.pose_validator import PoseDecision
from workplace_guard.security import SecurityStateMachine
from workplace_guard.tracking import PersonTracker, TrackingConfig


def test_high_only_track_must_earn_full_pose_window_before_low_confidence_can_authorize_owner(tmp_path):
    clock = Mock(return_value=10.)
    validator = Mock()
    validator.validate.return_value = PoseDecision(True, "pose: head and shoulders")
    tracker = PersonTracker(TrackingConfig(confirm_frames=4, pose_threshold=.7,
        pose_confirmations=2, pose_recheck_frames=1), validator, clock=clock)
    unit = np.eye(128, dtype=np.float32)
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([unit[0]+.1*unit[i] for i in (1, 2, 3)])
    identity = FaceIdentity(profile, confirm_frames=4, interval_frames=1,
        hold_seconds=2., clock=clock, continuity_enabled=True, refine_faces=True,
        lighting_retry=True)
    identity.inspect = Mock(return_value=[FaceSample((55, 20, 50, 65), unit[0], .99)])
    identity._refine_person_faces = Mock(side_effect=lambda frame, tracks, samples, *, single_person_scene: samples)
    security = SecurityStateMachine(confirm_frames=1, cooldown=0., clock=clock)
    frame = np.full((260, 320, 3), (190, 60, 20), dtype=np.uint8)
    for index in range(7):
        clock.return_value = 10.+index*.1
        tracks = tracker.update(frame, [Detection((20, 10, 160, 220), .9)])
        matches = identity.update(frame, tracks, captured_at=clock.return_value)
        state = security.update(tracks, matches)
    assert state.state == "SAFE" and matches[0].status == "owner"
    validator.validate.assert_not_called()
    clock.return_value += .1
    tracks = tracker.update(frame, [Detection((20, 10, 160, 220), .6)])
    matches = identity.update(frame, tracks, captured_at=clock.return_value)
    assert tracks[0].state == "candidate"
    assert matches[0].status == "unknown"
    assert security.update(tracks, matches).state != "SAFE"
    assert validator.validate.call_count == 1
    # Only the second independent positive can complete initial anatomy proof.
    clock.return_value += .1
    tracks = tracker.update(frame, [Detection((20, 10, 160, 220), .6)])
    assert tracks[0].state == "confirmed"
    assert validator.validate.call_count == 2

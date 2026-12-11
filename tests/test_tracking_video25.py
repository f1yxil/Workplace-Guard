"""Person evidence must not restart admission after a fresh positive pose.

No identity or SAFE is granted here. Negative/missing/budget anatomy results
still fail closed, and a discontinuous body must earn its own confirmation.
"""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.pose_validator import PoseDecision
from workplace_guard.tracking import PersonTracker, TrackingConfig

FRAME = np.zeros((240, 320, 3), dtype=np.uint8)
PERSON = Detection((20, 20, 100, 180), .85)


def make():
    clock = [1.]
    validator = Mock()
    validator.validate.return_value = PoseDecision(True, "pose: head and shoulders")
    tracker = PersonTracker(TrackingConfig(confirm_frames=2, pose_confirmations=2),
                            validator, lambda: clock[0])
    for _ in range(2):
        tracker.update(FRAME, [replace(PERSON, score=.69)])
        clock[0] += .1
    assert tracker._tracks[1].pose_admitted
    tracker.update(FRAME, [PERSON])
    validator.validate.reset_mock()
    return tracker, validator, clock


def test_continuous_confirmed_body_with_new_positive_pose_does_not_become_candidate():
    tracker, validator, clock = make()
    for _ in range(10):
        # Anatomy cache has expired. Each new low score performs a real check.
        clock[0] += .7
        low, = tracker.update(FRAME, [replace(PERSON, score=.69)])
        assert low.state == "confirmed" and low.visible
        tracker.update(FRAME, [PERSON])
    assert validator.validate.call_count == 10


@pytest.mark.parametrize("decision", [PoseDecision(False, "pose: no keypoints"),
                                      PoseDecision(False, "pose: insufficient coherent keypoints")])
def test_bad_pose_never_preserves_person_even_for_previous_confirmed_body(decision):
    tracker, validator, clock = make()
    validator.validate.return_value = decision
    clock[0] += .7
    item, = tracker.update(FRAME, [replace(PERSON, score=.69)])
    assert item.state == "candidate" and item.reason == decision.reason


@pytest.mark.parametrize("change", ["miss", "geometry_jump", "new_track"])
def test_positive_pose_after_discontinuity_must_reconfirm(change):
    tracker, _, clock = make()
    low = replace(PERSON, score=.69)
    if change == "miss":
        tracker.update(FRAME, [])
    elif change == "geometry_jump":
        low = replace(low, box=(50, 20, 100, 180))  # IoU .54 < continuity .65.
    else:
        tracker.update(FRAME, [])
        clock[0] += .7
    items = tracker.update(FRAME, [low])
    assert not any(item.state == "confirmed" for item in items)


def test_budget_wait_cannot_preserve_previous_confirmed_body():
    tracker, _, clock = make()
    # An older pending check consumes the single-frame budget.
    tracker.config = replace(tracker.config, pose_max_per_frame=1)
    tracker.update(FRAME, [PERSON, Detection((200, 20, 80, 180), .6)])
    clock[0] += .7
    items = tracker.update(FRAME, [replace(PERSON, score=.69),
                                  Detection((200, 20, 80, 180), .6)])
    # The oldest pose is track1 here; deliberately defer it in the next update.
    clock[0] += .7
    tracker._tracks[1].pose_frame = tracker._frame + 100
    items = tracker.update(FRAME, [replace(PERSON, score=.69),
                                  Detection((200, 20, 80, 180), .6)])
    first = next(item for item in items if item.track_id == 1)
    assert first.state == "candidate" and "budget" in first.reason


def test_tracking_diagnostics_distinguish_candidate_from_miss_and_are_bounded():
    tracker, validator, clock = make()
    validator.validate.return_value = PoseDecision(False, "pose: no keypoints")
    clock[0] += .7
    tracker.update(FRAME, [replace(PERSON, score=.69)])
    summary = tracker.last_diagnostics
    assert summary["detections_after_filtering"] == 1
    assert summary["candidate_tracks"] == 1 and summary["confirmed_tracks"] == 0
    assert summary["tracks"][0]["pose_reason"] == "pose: no keypoints"
    clock[0] += .1
    tracker.update(FRAME, [])
    assert tracker.last_diagnostics["tracks"][0]["missed_updates"] == 1
    assert summary["tracks"][0]["missed_updates"] == 0  # Snapshot is independent.
    tracker.reset()
    assert tracker.last_diagnostics == {}


def test_high_only_confirmation_cannot_skip_original_anatomy_admission():
    validator = Mock()
    validator.validate.return_value = PoseDecision(True, "pose: face keypoints")
    clock = [1.]
    tracker = PersonTracker(TrackingConfig(confirm_frames=1, pose_confirmations=2),
                            validator, lambda: clock[0])
    assert tracker.update(FRAME, [PERSON])[0].state == "confirmed"
    assert not tracker._tracks[1].pose_admitted
    assert tracker.update(FRAME, [replace(PERSON, score=.69)])[0].state == "candidate"
    assert tracker.update(FRAME, [replace(PERSON, score=.69)])[0].state == "confirmed"
    assert tracker._tracks[1].pose_admitted

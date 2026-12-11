"""Temporal и false-positive регрессии без камеры, весов и сети."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection, DetectorError
from workplace_guard.pose_validator import PoseDecision
from workplace_guard.tracking import PersonTracker, TrackingConfig, box_iou


FRAME = np.zeros((240, 320, 3), dtype=np.uint8)
PERSON = Detection((20, 20, 100, 180), 0.85)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def tick(self, seconds=0.03):
        self.now += seconds


def step(tracker, clock, detections, seconds=0.03):
    clock.tick(seconds)
    return tracker.update(FRAME, detections)


def count(items):
    return sum(item.state == "confirmed" for item in items)


def test_four_consecutive_frames_confirm_and_high_confidence_bypasses_pose():
    clock, validator = Clock(), Mock()
    tracker = PersonTracker(TrackingConfig(), validator, clock)
    snapshots = [step(tracker, clock, [PERSON])[0] for _ in range(4)]
    assert [item.state for item in snapshots] == ["candidate"] * 3 + ["confirmed"]
    assert len({item.track_id for item in snapshots}) == 1
    assert snapshots[0].state == "candidate"  # Снимок не мутирует задним числом.
    validator.validate.assert_not_called()


def test_candidate_miss_resets_consecutive_confirmation():
    clock = Clock()
    tracker = PersonTracker(TrackingConfig(confirm_frames=3), clock=clock)
    step(tracker, clock, [PERSON])
    step(tracker, clock, [PERSON])
    missing = step(tracker, clock, [])[0]
    assert missing.state == "candidate" and not missing.visible
    assert "interrupted" in missing.reason
    assert count(step(tracker, clock, [PERSON])) == 0
    assert count(step(tracker, clock, [PERSON])) == 0
    assert count(step(tracker, clock, [PERSON])) == 1


def test_confirmed_survives_two_missing_frames_then_lost_and_reconfirmation():
    clock = Clock()
    tracker = PersonTracker(TrackingConfig(confirm_frames=2, lost_timeout=0.5), clock=clock)
    step(tracker, clock, [PERSON])
    confirmed = step(tracker, clock, [PERSON])[0]
    for _ in range(2):
        held = step(tracker, clock, [], seconds=0.1)[0]
        assert held.state == "confirmed" and not held.visible
    recovered = step(tracker, clock, [PERSON])[0]
    assert recovered.state == "confirmed" and recovered.track_id == confirmed.track_id
    lost = step(tracker, clock, [], seconds=0.51)[0]
    assert lost.state == "lost" and not lost.visible
    new = step(tracker, clock, [PERSON])[0]
    assert new.state == "candidate" and new.track_id != confirmed.track_id
    assert len(tracker._tracks) == 1


def test_new_detection_after_expired_missing_track_has_new_id():
    clock = Clock()
    tracker = PersonTracker(TrackingConfig(confirm_frames=1), clock=clock)
    first = step(tracker, clock, [PERSON])[0]
    step(tracker, clock, [])
    items = step(tracker, clock, [PERSON], seconds=0.7)
    assert [item.state for item in items] == ["lost", "confirmed"]
    assert items[1].track_id != first.track_id
    assert len(step(tracker, clock, [PERSON])) == 1


def test_slow_frames_do_not_look_like_disappearance_when_box_remains_visible():
    clock = Clock()
    tracker = PersonTracker(TrackingConfig(confirm_frames=3, lost_timeout=0.2), clock=clock)
    items = [step(tracker, clock, [PERSON], seconds=0.5)[0] for _ in range(3)]
    assert len({item.track_id for item in items}) == 1
    assert items[-1].state == "confirmed"


def test_greedy_iou_matches_one_to_one_even_if_detection_order_changes():
    clock = Clock()
    tracker = PersonTracker(TrackingConfig(confirm_frames=2), clock=clock)
    left, right = PERSON, replace(PERSON, box=(80, 20, 100, 180))
    first = step(tracker, clock, [left, right])
    second = step(tracker, clock, [replace(right, box=(75, 20, 100, 180)),
                                    replace(left, box=(25, 20, 100, 180))])
    assert [(t.track_id, t.detection.box[0]) for t in second] == [
        (first[0].track_id, 25), (first[1].track_id, 75),
    ]
    assert count(second) == 2
    third = step(tracker, clock, [replace(left, box=(35, 20, 100, 180))])
    assert sum(t.visible for t in third) == 1


def test_persistent_chair_is_rejected_while_similar_confidence_person_is_confirmed():
    clock = Clock()
    chair = Detection((170, 30, 100, 170), 0.47)
    human = replace(PERSON, score=0.52)
    validator = Mock()
    validator.validate.side_effect = lambda frame, detection: PoseDecision(
        detection.box[0] == 20,
        "pose: head and shoulders" if detection.box[0] == 20 else "pose: no keypoints",
    )
    tracker = PersonTracker(TrackingConfig(), validator, clock)
    for index in range(40):
        items = step(tracker, clock, [chair, human])
        assert items[0].state == "candidate"
        assert "no keypoints" in items[0].reason
        assert count(items) == (1 if index >= 3 else 0)
    # Обе проверки кэшируются, устойчивый стул не вызывает pose каждый кадр.
    assert validator.validate.call_count == 10


@pytest.mark.parametrize("seconds, frames", [(0.21, 1), (0.01, 3)])
def test_pose_cache_expires_on_either_time_or_frame_limit(seconds, frames):
    clock, validator = Clock(), Mock()
    validator.validate.side_effect = [PoseDecision(True, "pose: face keypoints"),
                                     PoseDecision(False, "pose: no keypoints")]
    tracker = PersonTracker(TrackingConfig(confirm_frames=1, pose_recheck_frames=3,
                                          pose_cache_seconds=0.2), validator, clock)
    low = replace(PERSON, score=0.5)
    assert count(step(tracker, clock, [low])) == 1
    for _ in range(frames):
        items = step(tracker, clock, [low], seconds)
    assert validator.validate.call_count == 2
    assert count(items) == 0


@pytest.mark.parametrize("invalidation", ["miss", "jump", "expired_high_to_low"])
def test_pose_cache_invalidated_after_miss_movement_or_high_to_low(invalidation):
    clock, validator = Clock(), Mock()
    validator.validate.side_effect = [PoseDecision(True, "pose: face keypoints"),
                                     PoseDecision(False, "pose: no keypoints")]
    tracker = PersonTracker(TrackingConfig(confirm_frames=1), validator, clock)
    low = replace(PERSON, score=0.5)
    assert count(step(tracker, clock, [low])) == 1
    if invalidation == "miss":
        step(tracker, clock, [])
    elif invalidation == "expired_high_to_low":
        step(tracker, clock, [PERSON])
        clock.tick(tracker.config.pose_cache_seconds)
    else:
        low = replace(low, box=(50, 20, 100, 180))  # IoU .54: тот же track, новый crop.
    items = step(tracker, clock, [low])
    assert validator.validate.call_count == 2
    assert items[0].track_id == 1 and count(items) == 0


def test_pose_budget_is_bounded_and_waiting_is_never_confirmation():
    clock, validator = Clock(), Mock()
    validator.validate.return_value = PoseDecision(True, "pose: face keypoints")
    tracker = PersonTracker(TrackingConfig(confirm_frames=1, pose_max_per_frame=1), validator, clock)
    detections = [Detection((x, 20, 60, 160), 0.5) for x in (10, 110, 210)]
    for frame_index in range(3):
        items = step(tracker, clock, detections)
        assert validator.validate.call_count == frame_index + 1
        assert count(items) == frame_index + 1
        assert all(item.reason == "pose: waiting for budget"
                   for item in items if item.state == "candidate")


def test_expired_positive_with_exhausted_budget_no_longer_counts():
    clock, validator = Clock(), Mock()
    validator.validate.return_value = PoseDecision(True, "pose: face keypoints")
    tracker = PersonTracker(TrackingConfig(confirm_frames=1, pose_max_per_frame=1,
                                          pose_recheck_frames=1), validator, clock)
    low = replace(PERSON, score=0.5)
    assert count(step(tracker, clock, [low])) == 1
    items = step(tracker, clock, [low, Detection((200, 20, 80, 160), 0.5)])
    assert items[0].state == "candidate" and "budget" in items[0].reason


def test_missing_validator_fails_closed_and_hog_can_bypass_pose():
    clock = Clock()
    tracker = PersonTracker(TrackingConfig(confirm_frames=1), clock=clock)
    assert count(step(tracker, clock, [replace(PERSON, score=0.5)])) == 0
    hog = PersonTracker(TrackingConfig(confirm_frames=1, pose_threshold=0), clock=clock)
    assert count(step(hog, clock, [replace(PERSON, score=0.5)])) == 1


def test_pose_error_propagates_instead_of_silent_acceptance():
    validator = Mock()
    validator.validate.side_effect = DetectorError("pose unavailable")
    tracker = PersonTracker(TrackingConfig(confirm_frames=1), validator)
    with pytest.raises(DetectorError, match="pose unavailable"):
        tracker.update(FRAME, [replace(PERSON, score=0.5)])


def test_lost_tracks_are_removed_and_track_capacity_is_bounded():
    clock = Clock()
    tracker = PersonTracker(TrackingConfig(max_tracks=2), clock=clock)
    detections = [replace(PERSON, box=(x, 0, 10, 10)) for x in (0, 20, 40)]
    assert len(step(tracker, clock, detections)) == 2
    assert len(step(tracker, clock, [], seconds=1)) == 2
    assert step(tracker, clock, []) == [] and tracker._tracks == {}


@pytest.mark.parametrize("options", [
    {"confirm_frames": 0}, {"confirm_frames": 1.5}, {"lost_timeout": 0},
    {"lost_timeout": float("nan")}, {"match_iou": 0}, {"match_iou": 1.1},
    {"pose_threshold": -0.1}, {"pose_cache_seconds": -1},
    {"pose_recheck_frames": 0}, {"pose_max_per_frame": 0}, {"max_tracks": 0},
])
def test_config_rejects_invalid_parameters(options):
    with pytest.raises(ValueError):
        TrackingConfig(**options)


def test_iou_degenerate_boxes_are_safe():
    assert box_iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1


def test_doubtful_person_needs_two_fresh_pose_checks_not_two_cache_reads():
    clock, validator = Clock(), Mock()
    validator.validate.return_value = PoseDecision(True, "pose: face keypoints")
    tracker = PersonTracker(TrackingConfig(confirm_frames=3, pose_confirmations=2), validator, clock)
    low = replace(PERSON, score=.5)
    assert count(step(tracker, clock, [low])) == 0
    assert count(step(tracker, clock, [low])) == 0
    assert validator.validate.call_count == 1
    assert count(step(tracker, clock, [low])) == 1
    assert validator.validate.call_count == 2


def test_high_confidence_track_cannot_skip_second_pose_check_after_confidence_drop():
    clock, validator = Clock(), Mock()
    validator.validate.return_value = PoseDecision(True, "pose: face keypoints")
    tracker = PersonTracker(TrackingConfig(confirm_frames=1, pose_confirmations=2,
                                          preserve_confirmed_pose=False), validator, clock)
    low = replace(PERSON, score=.5)
    assert count(step(tracker, clock, [PERSON])) == 1
    assert count(step(tracker, clock, [low])) == 0
    assert count(step(tracker, clock, [low])) == 1
    assert count(step(tracker, clock, [PERSON])) == 1
    # An intervening high score must not erase *fresh* independent anatomy
    # evidence for the same visible body, or owner identity flickers with it.
    assert count(step(tracker, clock, [low])) == 1
    assert validator.validate.call_count == 2
    # High-confidence frames cannot refresh the age of that anatomy proof.
    step(tracker, clock, [PERSON], seconds=.7)
    assert count(step(tracker, clock, [low])) == 0
    assert count(step(tracker, clock, [low])) == 1
    assert validator.validate.call_count == 4


def test_bbox_jump_restarts_independent_pose_confirmation():
    clock, validator = Clock(), Mock()
    validator.validate.return_value = PoseDecision(True, "pose: head and shoulders")
    tracker = PersonTracker(TrackingConfig(confirm_frames=1, pose_confirmations=2), validator, clock)
    low = replace(PERSON, score=.5)
    assert count(step(tracker, clock, [low])) == 0
    assert count(step(tracker, clock, [low])) == 1
    shifted = replace(low, box=(50, 20, 100, 180))
    assert count(step(tracker, clock, [shifted])) == 0
    assert count(step(tracker, clock, [shifted])) == 1

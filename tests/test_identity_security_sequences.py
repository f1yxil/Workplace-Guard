"""Identity evidence must preserve a present owner, never a replacement person.

These integration sequences exercise the public FaceIdentity and security APIs
with synthetic embeddings, a real local profile, and no camera or model loading.
"""

from dataclasses import dataclass
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.security import SecurityStateMachine
from workplace_guard.tracking import TrackedDetection


def _feature(axis=0):
    result = np.zeros(128, dtype=np.float32)
    result[axis] = 1
    return result


def _track(track_id=1, *, visible=True, box=(0, 0, 120, 180)):
    return TrackedDetection(track_id, Detection(box, .9), "confirmed", "test", visible)


@dataclass
class Clock:
    now: float = 10.0

    def __call__(self):
        return self.now


class Scenario:
    def __init__(self, identity, clock, inspect):
        self.identity, self.clock, self.inspect = identity, clock, inspect
        self.security = SecurityStateMachine(confirm_frames=1, clock=clock)
        self.frame = np.zeros((240, 320, 3), dtype=np.uint8)

    def step(self, faces=None, *, tracks=None, elapsed=.3):
        self.clock.now += elapsed
        self.inspect.return_value = [] if faces is None else faces
        tracks = [_track()] if tracks is None else tracks
        identities = self.identity.update(self.frame, tracks)
        return self.security.update(tracks, identities), identities

    def owner(self, similarity=1.0):
        # Stored templates have norm sqrt(1.01); compensate so the test score
        # means the actual similarity against each of those templates.
        component = min(1.0, similarity * np.sqrt(1.01))
        embedding = _feature() * component + _feature(100) * np.sqrt(1-component**2)
        return [FaceSample((70, 20, 40, 40), embedding, .98)]

    def confirm_owner(self):
        decisions = [self.step(self.owner())[0] for _ in range(5)]
        assert [item.state for item in decisions[:3]] == ["UNKNOWN"] * 3
        assert all(item.state == "SAFE" for item in decisions[3:])


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([_feature() + _feature(axis) * .1 for axis in (1, 2, 3)])
    clock = Clock()
    identity = FaceIdentity(profile, confirm_frames=4, interval_frames=1,
                            hold_seconds=2, clock=clock, debug=True)
    inspect = Mock()
    monkeypatch.setattr(identity, "inspect", inspect)
    return Scenario(identity, clock, inspect)


@pytest.mark.parametrize("failure", ["missing", "blur"])
def test_one_unusable_face_after_five_owner_checks_is_tracked_without_new_biometry(scenario, failure):
    scenario.confirm_owner()
    faces = [] if failure == "missing" else [
        FaceSample((70, 20, 40, 40), None, .98, quality_reason="blur")]
    decision, identities = scenario.step(faces)
    assert decision.state == "OWNER_TRACKED"
    assert identities[0].status == "owner"
    assert identities[0].debug["holding"]
    assert identities[0].debug["unknown_count"] == 1
    assert identities[0].debug["mismatch_count"] == 0


def test_face_absent_for_one_second_holds_but_two_seconds_expires(scenario):
    scenario.confirm_owner()
    decision, identities = scenario.step([], elapsed=1.0)
    assert decision.state == "OWNER_TRACKED"
    assert identities[0].status == "owner"
    decision, identities = scenario.step([], elapsed=1.1)
    assert decision.state == "UNKNOWN"
    assert identities[0].status == "unknown"


def test_hold_expires_even_when_no_new_identity_inference_is_due(scenario):
    scenario.confirm_owner()
    before = scenario.inspect.call_count
    scenario.identity.interval_frames = 1000
    decision, identities = scenario.step(scenario.owner(), elapsed=2.01)
    assert scenario.inspect.call_count == before
    assert decision.state == "UNKNOWN"
    assert identities[0].status == "unknown"


def test_similarity_jitter_near_threshold_does_not_flash_unknown(scenario):
    scenario.confirm_owner()
    states = [scenario.step(scenario.owner(score))[0].state
              for score in [.46, .44] * 15]
    assert set(states) == {"SAFE", "OWNER_TRACKED"}
    # It must not remain SAFE indefinitely on only sub-threshold evidence.
    for _ in range(10):
        decision, _ = scenario.step(scenario.owner(.44))
    assert decision.state == "UNKNOWN"


def test_one_bad_similarity_keeps_safe_but_three_strong_mismatches_revoke_it(scenario):
    scenario.confirm_owner()
    outsider = [FaceSample((70, 20, 40, 40), _feature(100), .98)]
    decisions = [scenario.step(outsider)[0] for _ in range(3)]
    assert [item.state for item in decisions] == ["OWNER_TRACKED", "OWNER_TRACKED", "ALERT"]
    # A single subsequent accidental match must not restore the former owner.
    assert scenario.step(scenario.owner())[0].state != "SAFE"


def test_new_track_requires_its_own_identity_even_when_face_matches_owner(scenario):
    scenario.confirm_owner()
    decisions = [scenario.step(scenario.owner(), tracks=[_track(2)])[0]
                 for _ in range(4)]
    assert [item.state for item in decisions] == ["UNKNOWN"] * 3 + ["SAFE"]


def test_lost_track_returning_with_same_id_requires_fresh_confirmation(scenario):
    scenario.confirm_owner()
    decision, identities = scenario.step([], tracks=[_track(visible=False)])
    assert decision.state == "UNKNOWN"
    assert identities[0].status == "unknown"
    states = [scenario.step(scenario.owner())[0].state for _ in range(4)]
    assert states == ["UNKNOWN"] * 3 + ["SAFE"]


@pytest.mark.parametrize("replacement_track", [1, 2])
def test_other_person_after_owner_leaves_never_inherits_safe(scenario, replacement_track):
    scenario.confirm_owner()
    assert scenario.step([], tracks=[])[0].state == "NO_PERSON"
    outsider = [FaceSample((70, 20, 40, 40), _feature(100), .98)]
    decisions = [scenario.step(outsider, tracks=[_track(replacement_track)])[0]
                 for _ in range(5)]
    assert all(item.state != "SAFE" for item in decisions)
    assert decisions[-1].state == "ALERT"


def test_moderate_person_box_jitter_preserves_owner_association(scenario):
    scenario.confirm_owner()
    for offset in [60, 0, 55, 5] * 3:
        decision, identities = scenario.step(
            scenario.owner(), tracks=[_track(box=(offset, 0, 120, 180))])
        assert decision.state == "SAFE"
        assert identities[0].status == "owner"

"""Production FaceIdentity contracts after crossing/replacement safety review.

Scores are controlled synthetic embeddings, not a measured biometric FAR/FRR.
No camera, model loading or OS protection action is performed.
"""
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.security import SecurityStateMachine
from workplace_guard.tracking import TrackedDetection


def vector(axis=0):
    result = np.zeros(128, np.float32)
    result[axis] = 1.
    return result


class Scene:
    def __init__(self, profile, *, interval=None):
        self.now = 10.
        self.engine = FaceIdentity(profile, confirm_frames=4, interval_frames=1,
            interval_seconds=interval, hold_seconds=2., clock=lambda: self.now,
            continuity_enabled=True, debug=True)
        self.inspect = Mock()
        self.engine.inspect = self.inspect
        self.security = SecurityStateMachine(confirm_frames=1, clock=lambda: self.now)
        self.frame = np.full((240, 320, 3), (200, 60, 30), np.uint8)
        self.tracks = [TrackedDetection(1, Detection((0, 0, 120, 180), .9), "confirmed", "test", True)]
    def face(self, owner=True):
        return [FaceSample((70, 20, 40, 40), vector(0 if owner else 100), .99)]
    def step(self, faces=None, *, elapsed=.31, replacement_clothes=False, crossing=False):
        self.now += elapsed
        self.inspect.return_value = faces or []
        image = np.full_like(self.frame, (20, 50, 220)) if replacement_clothes else self.frame
        tracks = list(self.tracks)
        if crossing:
            tracks.append(TrackedDetection(2, Detection((60, 0, 120, 180), .9), "confirmed", "test", True))
        identities = self.engine.update(image, tracks, captured_at=self.now)
        decision = self.security.update(tracks, identities)
        return identities[0], decision
    def confirm(self):
        for _ in range(5):
            identity, decision = self.step(self.face())
        assert identity.status == "owner" and decision.state == "SAFE"


@pytest.fixture
def scene(tmp_path):
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([vector()+vector(i)*.1 for i in (1, 2, 3)])
    return Scene(profile)


def test_replacement_clothes_and_negative_face_do_not_use_single_bad_score_hold(scene):
    scene.confirm()
    result, decision = scene.step(scene.face(False), replacement_clothes=True)
    assert result.status == "unknown" and decision.state == "UNKNOWN"
    assert result.debug["continuity_reason"] == "appearance_discontinuity"
    assert result.debug["owner_matches"] == 0
    assert result.ever_owner_confirmed  # Uncertainty is not an accusation.
    for _ in range(3):
        result, decision = scene.step(scene.face(False), replacement_clothes=True)
    assert result.status == "stranger" and decision.state == "ALERT"


def test_one_false_positive_on_changed_body_cannot_reanchor_prior_owner(scene):
    scene.confirm()
    # This deliberately injects one erroneous high score for a replacement.
    # Old votes and body context must not make it a new owner window.
    result, decision = scene.step(scene.face(), replacement_clothes=True)
    assert result.status == "unknown" and decision.state == "UNKNOWN"
    assert result.debug["continuity_reason"] == "appearance_discontinuity"
    assert result.debug["owner_matches"] == 0
    for _ in range(3):
        result, decision = scene.step(scene.face(False), replacement_clothes=True)
        assert result.status != "owner" and decision.state != "SAFE"
    assert result.status == "stranger" and decision.state == "ALERT"


def test_crossing_without_face_ends_old_votes_and_requires_four_new_matches(scene):
    scene.confirm()
    result, decision = scene.step(crossing=True)
    assert result.status == "unknown" and decision.state != "ALERT"
    assert result.debug["continuity_reason"] == "person_crossing_or_occlusion"
    assert result.debug["owner_matches"] == 0
    for index in range(4):
        result, decision = scene.step(scene.face())
        if index < 3:
            assert result.status == "unknown" and decision.state != "SAFE"
    assert result.status == "owner" and decision.state == "SAFE"


def test_same_body_single_mismatch_does_not_flicker_between_sparse_face_checks(tmp_path):
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([vector()+vector(i)*.1 for i in (1, 2, 3)])
    scene = Scene(profile, interval=.3)
    scene.confirm()
    result, decision = scene.step(scene.face(False))
    assert result.status == "owner" and decision.state == "OWNER_TRACKED"
    for _ in range(2):
        result, decision = scene.step(elapsed=.1)
        assert result.status == "owner" and decision.state == "OWNER_TRACKED"
        assert result.evidence["continuity_authorized"] is False
    result, decision = scene.step(scene.face(), elapsed=.11)
    assert result.status == "owner" and decision.state == "SAFE"


def test_body_change_after_single_mismatch_overrides_cached_negative_exception(scene):
    scene.confirm()
    result, _ = scene.step(scene.face(False))
    assert result.status == "owner"
    result, decision = scene.step(scene.face(False), replacement_clothes=True, elapsed=.1)
    assert result.status == "unknown" and decision.state == "UNKNOWN"
    assert result.debug["continuity_reason"] == "appearance_discontinuity"

"""Non-authorizing continuity on controlled observations, not biometric accuracy."""
from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.face_quality import assess_face, head_pose_metrics
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.identity_continuity import ContinuityConfig, TrackContinuity
from workplace_guard.notifications import NotificationPolicy
from workplace_guard.pipeline import make_identity
from workplace_guard.protection import ProtectionConfig, ProtectionPolicy, ProtectionObservation
from workplace_guard.security import SecurityStateMachine
from workplace_guard.settings import defaults
from workplace_guard.tracking import TrackedDetection


UNIT = np.eye(128, dtype=np.float32)


class Scene:
    def __init__(self, tmp_path):
        self.now = 10.
        self.profile = OwnerProfile(tmp_path / "owner")
        self.profile.enroll([UNIT[0]+.1*UNIT[i] for i in (1, 2, 3)])
        self.identity = FaceIdentity(self.profile, confirm_frames=4, interval_frames=1,
            interval_seconds=.3, continuity_enabled=True, tracking_memory_seconds=8.,
            debug=True, clock=lambda: self.now)
        self.identity.inspect = Mock(return_value=[])
        self.security = SecurityStateMachine(confirm_frames=1, cooldown=0., clock=lambda: self.now)
        self.frame = np.full((300, 400, 3), (170, 70, 30), np.uint8)
        self.track = TrackedDetection(1, Detection((30, 10, 200, 280), .95), "confirmed", "test", True)
        self.owner = FaceSample((90, 35, 80, 100), UNIT[0], .99)

    def step(self, faces=(), *, tracks=None, elapsed=.31, frame=None, generation=0, frame_age=0.):
        self.now += elapsed
        self.identity.inspect.return_value = list(faces)
        tracks = [self.track] if tracks is None else tracks
        identities = self.identity.update(self.frame if frame is None else frame, tracks,
            captured_at=self.now-frame_age, camera_generation=generation)
        return identities, self.security.update(tracks, identities)

    def confirm(self):
        for _ in range(4):
            identities, decision = self.step([self.owner])
        assert decision.state == "SAFE"
        return identities[0]


@pytest.fixture
def scene(tmp_path):
    return Scene(tmp_path)


@pytest.mark.parametrize("failure", ["back_to_camera", "head_down", "hand", "lighting"])
def test_face_loss_retains_only_tracked_label_without_biometric_renewal(scene, failure):
    owner = scene.confirm()
    face_at = owner.evidence["biometric_at"]
    faces = [] if failure == "back_to_camera" else [replace(scene.owner, embedding=None,
        quality_reason={"head_down": "extreme_head_pose", "hand": "eye_region_not_visible",
                        "lighting": "face_too_dark"}[failure],
        quality_outcome="OCCLUDED" if failure == "hand" else "LOW_QUALITY")]
    for _ in range(20):
        identities, decision = scene.step(faces)
        item = identities[0]
        assert decision.state == "OWNER_TRACKED"
        assert decision.owner_present is None
        assert item.status != "stranger"
        assert item.evidence["biometric_at"] == face_at
        assert item.evidence["biometric_new"] is False
        if scene.now-face_at >= 2.:
            assert item.status == "owner_tracked"
            assert item.evidence["continuity_authorized"] is False
    assert scene.identity.threshold == .45 and scene.identity.hold_seconds == 2.
    for _ in range(8):
        identities, decision = scene.step(faces)
    assert decision.state == "UNKNOWN"
    assert identities[0].status == "unknown"
    assert not identities[0].evidence["tracking_retained"]


def test_returning_face_needs_new_window_after_biometric_expiry(scene):
    scene.confirm()
    for _ in range(10):
        scene.step()
    for index in range(4):
        identities, decision = scene.step([scene.owner])
        assert decision.state == ("SAFE" if index == 3 else "OWNER_TRACKED")
    assert identities[0].owner_basis == "OWNER_FACE_CONFIRMED"


@pytest.mark.parametrize("barrier", ["new_id", "camera", "gap", "crossing", "appearance", "stale"])
def test_discontinuity_cannot_transfer_tracked_owner(scene, barrier):
    scene.confirm()
    if barrier == "new_id":
        tracks = [replace(scene.track, track_id=2)]
        identities, decision = scene.step(tracks=tracks)
    elif barrier == "camera":
        identities, decision = scene.step(generation=1)
    elif barrier == "gap":
        scene.step(tracks=[])
        identities, decision = scene.step(elapsed=.7)
    elif barrier == "crossing":
        other = replace(scene.track, track_id=2, detection=Detection((70, 10, 200, 280), .95))
        identities, decision = scene.step(tracks=[scene.track, other])
    elif barrier == "appearance":
        identities, decision = scene.step(frame=np.full_like(scene.frame, (20, 50, 220)))
    else:
        identities, decision = scene.step(frame_age=.7)
    assert decision.state not in {"SAFE", "OWNER_TRACKED"}
    assert all(item.status not in {"owner", "owner_tracked"} for item in identities)
    assert all(not item.evidence.get("continuity_authorized") for item in identities)


def test_new_person_same_clothes_does_not_inherit_and_real_negatives_alert(scene):
    scene.confirm()
    scene.step(tracks=[])
    replacement = replace(scene.track, track_id=2)
    stranger = replace(scene.owner, embedding=UNIT[100])
    for index in range(3):
        identities, decision = scene.step([stranger], tracks=[replacement])
        assert identities[0].status not in {"owner", "owner_tracked"}
        if index < 2:
            assert decision.state != "ALERT"
    assert decision.state == "ALERT" and decision.kind == "NON_OWNER"


def test_valid_contradiction_never_uses_extended_body_memory(scene):
    scene.confirm()
    for _ in range(7):
        scene.step()
    stranger = replace(scene.owner, embedding=UNIT[100])
    for _ in range(3):
        identities, decision = scene.step([stranger])
        assert decision.state != "OWNER_TRACKED"
    assert identities[0].status == "stranger" and decision.state == "ALERT"


def test_distant_second_track_has_independent_identity_and_does_not_erase_owner(scene):
    scene.confirm()
    second = replace(scene.track, track_id=2, detection=Detection((260, 10, 130, 280), .95))
    for _ in range(10):
        identities, decision = scene.step(tracks=[scene.track, second])
        assert identities[0].status in {"owner", "owner_tracked"}
        assert identities[1].status == "unknown"
        assert decision.state == "WARNING"
    identities, decision = scene.step()
    assert decision.state == "OWNER_TRACKED"  # SAFE still requires the face.
    for _ in range(4):
        identities, decision = scene.step([scene.owner])
    assert decision.state == "SAFE"


def test_tracking_state_cannot_notify_or_lock_even_with_explicit_active_mode(scene):
    scene.confirm()
    policy = ProtectionPolicy(ProtectionConfig(enabled=True, mode="windows_lock"))
    notifications = NotificationPolicy()
    for _ in range(20):
        _, decision = scene.step()
        assert not notifications.accept({"id": "tracked", "state": decision.state, "confirmed": True})
        observation = ProtectionObservation(at=scene.now, state=decision.state, kind=decision.kind,
            incident_id="test", camera_ready=True, models_ready=True, frame_at=scene.now, confirmed=True)
        assert policy.evaluate(observation).action == "none"


def test_production_factory_keeps_biometric_budget_and_uses_separate_memory():
    identity = make_identity(defaults())
    assert identity.threshold == .45 and identity.hold_seconds == 2.
    assert identity.continuity_config.max_seconds == 2.
    assert identity.continuity_config.tracking_seconds == 8.


def test_existing_explicit_diagnostic_budget_remains_supported():
    identity = make_identity(defaults() | {"owner_continuity_seconds": 10.})
    assert identity.continuity_config.max_seconds == 10.
    assert identity.continuity_config.tracking_seconds == 10.


def test_one_missed_body_frame_retains_provenance_but_never_authorization(scene):
    scene.confirm()
    invisible = replace(scene.track, visible=False)
    identities, decision = scene.step(tracks=[invisible], elapsed=.1)
    assert decision.state == "UNKNOWN"
    assert identities[0].ever_owner_confirmed
    assert identities[0].status == "unknown"
    for _ in range(60):
        identities, decision = scene.step(elapsed=.1)
        assert decision.state == "UNKNOWN"
        assert identities[0].ever_owner_confirmed
        assert not identities[0].evidence.get("continuity_authorized")
    for _ in range(4):
        identities, decision = scene.step([scene.owner])
    assert decision.state == "SAFE"


@pytest.mark.parametrize("degrees", [-28., -20., 0., 20., 28.])
def test_in_plane_roll_is_not_confused_with_yaw_or_occlusion(degrees):
    frame = np.random.default_rng(44).integers(60, 190, (320, 320, 3), np.uint8)
    points = np.array([[100, 110], [160, 110], [130, 140], [110, 170], [150, 170]], np.float64)
    transform = cv2.getRotationMatrix2D((130, 140), degrees, 1.)
    tilted = np.column_stack((points, np.ones(5))) @ transform.T
    quality = assess_face(frame, (40, 40, 200, 220), .99, tilted)
    assert quality.reason is None
    assert abs(quality.metrics["head_yaw_proxy"]) < 1e-5
    assert quality.metrics["nose_position"] == pytest.approx(.5)
    assert abs(head_pose_metrics(tilted)["head_roll_degrees"]) == pytest.approx(abs(degrees))
    if abs(degrees) >= 20:
        assert not quality.negative_allowed


def test_roll_normalization_does_not_reveal_an_occluded_eye_or_lower_confidence_gate():
    frame = np.random.default_rng(44).integers(60, 190, (320, 320, 3), np.uint8)
    points = np.array([[100, 110], [160, 110], [60, 140], [110, 170], [150, 170]], np.float64)
    assert assess_face(frame, (40, 40, 200, 220), .99, points).reason == "extreme_head_pose"
    assert assess_face(frame, (40, 40, 200, 220), .89, points).reason == "low_detection_confidence"


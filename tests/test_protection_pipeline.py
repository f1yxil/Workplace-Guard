"""Real policy integration with synthetic face vectors, not webcam accuracy."""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.pipeline import MonitoringPipeline
from workplace_guard.protection import ProtectionConfig, ProtectionManager
from workplace_guard.settings import defaults
from workplace_guard.tracking import TrackedDetection


@pytest.fixture
def replay(tmp_path):
    basis = np.eye(128, dtype=np.float32)
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([basis[0] + .15*basis[i] for i in (1, 2, 3)])
    clock = Mock(return_value=0.)
    identity = FaceIdentity(profile, confirm_frames=4, interval_frames=1, clock=clock)
    identity.inspect = Mock(return_value=[])
    pipeline = MonitoringPipeline(defaults(), detector=Mock(), tracker=Mock(), identity=identity,
        clock=clock, events=EventStore(tmp_path / "events.sqlite3"),
        snapshots=SnapshotStore(tmp_path / "snapshots"))
    lock, warning = Mock(return_value=True), Mock()
    manager = ProtectionManager(ProtectionConfig(enabled=True, mode="windows_lock", delay_seconds=3),
                                lock_session=lock, show_warning=warning, dry_run=False)
    frame = np.zeros((240, 340, 3), dtype=np.uint8)
    owner = FaceSample((40, 20, 60, 80), basis[0], .99)
    stranger = replace(owner, embedding=basis[100])
    first = TrackedDetection(1, Detection((0, 0, 160, 220), .9), "confirmed", "synthetic", True)
    second = TrackedDetection(2, Detection((170, 0, 160, 220), .9), "confirmed", "synthetic", True)

    def step(at, *, faces=(), tracks=None):
        clock.return_value = at
        identity.inspect.return_value = list(faces)
        pipeline.tracker.update.return_value = [first] if tracks is None else tracks
        result = pipeline.process(frame, draw=False)
        # Hardware health is synthetic/injected here; worker integration adds
        # the actual capture timestamp in the running application.
        observation = result.status["protection_observation"] | {"at": at, "camera_ready": True, "frame_at": at}
        return result, manager.apply(observation)

    yield step, owner, stranger, first, second, lock, warning
    pipeline.close()


def test_owner_then_hand_occlusion_never_invokes_lock_or_warning(replay):
    step, owner, _, _, _, lock, warning = replay
    for at in np.arange(0., 2.1, .3):
        result, _ = step(float(at), faces=[owner])
    assert result.status["state"] == "SAFE"
    occluded = replace(owner, embedding=None, quality_reason="face_occluded", quality_outcome="OCCLUDED")
    for at in np.arange(2.1, 14., .3):
        result, decision = step(float(at), faces=[occluded])
        assert result.status["state"] != "ALERT"
        assert decision.action == "none"
    assert result.status["state"] == "UNKNOWN"
    lock.assert_not_called()
    warning.assert_not_called()


def test_sustained_qualified_new_person_requests_one_mock_lock_through_pipeline(replay):
    step, _, stranger, _, _, lock, warning = replay
    actions = []
    for index in range(40):
        result, decision = step(round(index*.3, 3), faces=[stranger])
        actions.append(decision.action)
    assert result.status["state"] == "ALERT"
    assert result.status["security_kind"] == "NON_OWNER"
    assert actions.count("warning") == 1 and actions.count("lock") == 1
    lock.assert_called_once_with()
    warning.assert_called_once()


def test_owner_loses_face_while_second_person_confirmed_only_warns(replay):
    step, owner, stranger, first, second, lock, warning = replay
    for at in np.arange(0., 2.1, .3):
        result, _ = step(float(at), faces=[owner])
    assert result.status["state"] == "SAFE"
    second_face = replace(stranger, box=(210, 20, 60, 80))
    for index in range(40):
        result, decision = step(round(2.1+index*.3, 3), faces=[second_face], tracks=[first, second])
        assert decision.action != "lock"
    assert result.identities[0].ever_owner_confirmed
    assert result.identities[1].status == "stranger"
    lock.assert_not_called()
    warning.assert_called_once()

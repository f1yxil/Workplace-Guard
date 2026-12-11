"""Regressions for the recorded owner/pose interruption and honest alerts.

Synthetic face vectors exercise real identity, security, incidents, SQLite and
notification policy. No webcam, model download or private recording is needed.
"""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.notifications import NotificationPolicy
from workplace_guard.pipeline import MonitoringPipeline
from workplace_guard.settings import defaults
from workplace_guard.tracking import TrackedDetection


def body(identifier=1, *, state="confirmed", visible=True, box=(0, 0, 160, 220)):
    return TrackedDetection(identifier, Detection(box, .9), state, "synthetic", visible)


@pytest.fixture
def replay(tmp_path):
    basis = np.eye(128, dtype=np.float32)
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([basis[0]+.15*basis[i] for i in (1, 2, 3)])
    clock = Mock(return_value=0.)
    identity = FaceIdentity(profile, confirm_frames=4, interval_frames=1, clock=clock)
    identity.inspect = Mock(return_value=[])
    store = EventStore(tmp_path / "events.sqlite3")
    pipeline = MonitoringPipeline(defaults(), detector=Mock(), tracker=Mock(), identity=identity,
        clock=clock, events=store, snapshots=SnapshotStore(tmp_path / "snapshots"))
    policy = NotificationPolicy(clock=clock)
    frame = np.zeros((240, 320, 3), np.uint8)
    notifications = []
    owner = FaceSample((40, 20, 60, 80), basis[0], .99)
    outsider = replace(owner, embedding=basis[100])

    def step(at, *, people=None, faces=None):
        clock.return_value = float(at)
        pipeline.tracker.update.return_value = [body()] if people is None else people
        identity.inspect.return_value = [] if faces is None else faces
        result = pipeline.process(frame, draw=False)
        if result.event and policy.accept(result.event):
            notifications.append(result.event)
        return result

    def confirm():
        for at in np.arange(0., 2.2, .3):
            result = step(at, faces=[owner])
        assert result.status["state"] == "SAFE"
        return result

    yield step, confirm, owner, outsider, identity, store, notifications
    pipeline.close()


@pytest.mark.parametrize("interruption", ["pose_candidate", "brief_body_miss"])
@pytest.mark.parametrize("quality", ["FACE_NOT_FOUND", "LOW_QUALITY", "OCCLUDED"])
def test_recorded_owner_interruptions_never_create_false_alert(replay, interruption, quality):
    step, confirm, owner, _, identity, store, notifications = replay
    original = confirm().identities[0]
    interrupted = body(state="candidate") if interruption == "pose_candidate" else body(visible=False)
    result = step(2.4, people=[interrupted])
    assert result.status["state"] != "SAFE"
    assert result.identities[0].ever_owner_confirmed
    assert result.identities[0].identity_epoch == original.identity_epoch
    invalid = [] if quality == "FACE_NOT_FOUND" else [replace(
        owner, embedding=None, quality_reason="unusable_face", quality_outcome=quality)]
    # Return before the .6s body continuity limit, then wait far past both the
    # two-second face hold and five-second unverified-person grace period.
    states = []
    for at in np.arange(2.55, 14.0, .3):
        result = step(at, faces=invalid)
        states.append(result.status["state"])
        assert result.identities[0].ever_owner_confirmed
        assert result.identities[0].identity_epoch == original.identity_epoch
        assert result.identities[0].status != "stranger"
    assert states[-1] == "UNKNOWN"
    assert "ALERT" not in states
    assert notifications == []
    assert store.query(event_type="incident") == []
    for at in np.arange(14.1, 16.0, .3):
        result = step(at, faces=[owner])
    assert result.status["state"] == "SAFE"
    assert result.identities[0].identity_epoch == original.identity_epoch
    assert identity.hold_seconds == 2.0 and identity.threshold == .45


@pytest.mark.parametrize("departure", ["expired_miss", "track_absent", "large_body_jump", "new_track_id"])
def test_replacement_unknown_person_never_inherits_owner_epoch(replay, departure):
    step, confirm, _, _, _, store, notifications = replay
    original = confirm().identities[0]
    replacement = body()
    if departure == "expired_miss":
        step(2.4, people=[body(visible=False)])
    elif departure == "track_absent":
        step(2.4, people=[])
    elif departure == "large_body_jump":
        replacement = body(box=(170, 0, 150, 220))
    else:
        replacement = body(2)
    for at in np.arange(3., 9.2, .3):
        result = step(at, people=[replacement])
        assert result.status["state"] != "SAFE"
        assert result.identities[0].identity_epoch != original.identity_epoch
        assert not result.identities[0].ever_owner_confirmed
        assert result.identities[0].status == "unknown"
        if at < 8:
            assert result.status["state"] != "ALERT"
    assert result.status["state"] == "ALERT"
    assert result.status["security_kind"] == "UNVERIFIED_PERSON"
    assert len(notifications) == 1
    assert len(store.query(event_type="incident")) == 1


def test_same_track_qualified_replacement_creates_non_owner_epoch_and_one_notification(replay):
    step, confirm, _, outsider, _, store, notifications = replay
    original = confirm().identities[0]
    results = [step(at, faces=[outsider]) for at in (2.4, 2.7, 3.0)]
    assert [item.identities[0].status for item in results] == ["owner", "owner", "stranger"]
    assert results[-1].identities[0].identity_epoch != original.identity_epoch
    assert not results[-1].identities[0].ever_owner_confirmed
    for at in (3.3, 3.6, 3.9):
        result = step(at, faces=[outsider])
    assert result.status["state"] == "ALERT"
    assert result.status["security_kind"] == "NON_OWNER"
    assert len(notifications) == 1
    assert len(store.query(event_type="incident")) == 1


def test_body_continuity_deadline_does_not_extend_for_repeated_invisible_frames(replay):
    step, confirm, _, _, identity, _, _ = replay
    original = confirm().identities[0]
    for at in (2.3, 2.4, 2.5, 2.6):
        result = step(at, people=[body(visible=False)])
        assert result.identities[0].ever_owner_confirmed
    # Last actual visible body was at 2.1; repeated misses cannot renew it.
    result = step(2.71, people=[body(visible=False)])
    assert not result.identities[0].ever_owner_confirmed
    assert 1 not in identity._states
    result = step(2.8)
    assert result.identities[0].identity_epoch != original.identity_epoch
    assert result.identities[0].status == "unknown"


@pytest.mark.parametrize("gap,preserved", [(.59, True), (.6, False), (.61, False)])
def test_body_gap_boundary_expires_at_deadline_including_retained_track_id(replay, gap, preserved):
    step, confirm, _, _, identity, _, _ = replay
    original = confirm().identities[0]
    last_seen = identity._states[1].last_seen
    step(last_seen+.1, people=[body(visible=False)])
    result = step(last_seen+gap)
    assert result.identities[0].ever_owner_confirmed is preserved
    assert (result.identities[0].identity_epoch == original.identity_epoch) is preserved
    assert result.identities[0].status == "unknown"


def test_owner_candidate_and_second_person_keep_independent_histories(replay):
    step, confirm, owner, outsider, _, _, _ = replay
    original = confirm().identities[0]
    second = body(2, box=(170, 0, 150, 220))
    other_face = replace(outsider, box=(200, 20, 60, 80))
    step(2.4, people=[body(state="candidate"), second], faces=[other_face])
    states = []
    for at in np.arange(2.7, 7., .3):
        result = step(at, people=[body(), second], faces=[owner, other_face])
        states.append(result.status["state"])
        assert result.identities[0].identity_epoch == original.identity_epoch
        assert result.identities[0].ever_owner_confirmed
        assert not result.identities[1].ever_owner_confirmed
    assert states[-1] == "WARNING"
    assert "ALERT" not in states
    for at in np.arange(7.1, 9., .3):
        result = step(at, faces=[owner])
    assert result.status["state"] == "SAFE"


def test_security_and_epoch_logs_explain_alert_without_exporting_biometrics(replay, caplog):
    step, confirm, _, outsider, _, _, _ = replay
    with caplog.at_level("INFO"):
        confirm()
        step(2.4, people=[body(state="candidate")])
        for at in (2.7, 3., 3.3, 3.6, 3.9):
            step(at, faces=[outsider])
    assert "reason=confirmed_person" in caplog.text
    assert "reason=qualified_non_owner_evidence evidence=3" in caplog.text
    assert "Security state changed: ALERT; kind=NON_OWNER" in caplog.text
    assert "reason=" in caplog.text and "epoch" in caplog.text
    assert "similarity" not in caplog.text and "embedding" not in caplog.text

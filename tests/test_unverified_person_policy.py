"""Distinguish missing biometric evidence from a security timeout, per track."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.identity import FaceIdentity, FaceSample, IdentityResult, OwnerProfile
from workplace_guard.notifications import NotificationPolicy
from workplace_guard.pipeline import MonitoringPipeline
from workplace_guard.security import SecurityStateMachine
from workplace_guard.settings import defaults
from workplace_guard.tracking import TrackedDetection


def track(identifier=1, visible=True):
    return TrackedDetection(identifier, Detection((0, 0, 160, 200), .9), "confirmed", "test", visible)


@pytest.fixture
def scenario(tmp_path):
    basis = np.eye(128, dtype=np.float32)
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([basis[0] + basis[i] * .2 for i in (1, 2, 3)])
    clock = Mock(return_value=0.)
    engine = FaceIdentity(profile, confirm_frames=4, interval_frames=1,
                          clock=clock, debug=False)
    engine.inspect = Mock(return_value=[])
    frame = np.zeros((220, 200, 3), dtype=np.uint8)
    security = SecurityStateMachine(1, clock=clock)
    def step(at, people=None, faces=None):
        clock.return_value = at
        engine.inspect.return_value = faces or []
        people = [track()] if people is None else people
        identities = engine.update(frame, people)
        return security.update(people, identities), identities
    return engine, security, clock, frame, step, basis


@pytest.mark.parametrize("failure,semantic", [("missing", "FACE_NOT_FOUND"),
                                               ("blur", "LOW_QUALITY"),
                                               ("occluded", "OCCLUDED")])
def test_new_unverified_person_alert_is_not_a_biometric_accusation(scenario, failure, semantic):
    engine, _, _, _, step, _ = scenario
    faces = [] if failure == "missing" else [FaceSample(
        (40, 20, 60, 80), None, .95, quality_reason=failure,
        quality_outcome="OCCLUDED" if failure == "occluded" else "LOW_QUALITY")]
    for at in np.arange(0, 6.1, .5):
        result, identities = step(float(at), faces=faces)
        identity = identities[0]
        assert identity.status == "unknown" and identity.identity_state == semantic
        assert not identity.debug  # Production policy does not depend on debug.
        assert result.state == ("UNKNOWN" if at < 5 else "ALERT")
    assert result.kind == "UNVERIFIED_PERSON"
    assert "неподтверждённый" in result.reason
    assert result.owner_present is None
    assert identities[0].identity_checks == engine.inspect.call_count


def test_grace_period_alone_without_real_checks_cannot_escalate(scenario):
    engine, _, _, _, step, _ = scenario
    step(0)
    engine.interval_frames = 100
    for at in np.arange(.5, 20.1, .5):
        result, identity = step(float(at))
    assert result.state == "UNKNOWN"
    assert identity[0].identity_checks == 1
    engine.interval_frames = 1
    assert step(20.2)[0].state == "UNKNOWN"
    assert step(20.5)[0].kind == "UNVERIFIED_PERSON"


def test_stalled_identity_cannot_escalate_from_stale_three_checks(scenario):
    engine, _, _, _, step, _ = scenario
    for at in [0., .3, .6]:
        step(at)
    engine.interval_frames = 1000
    for at in np.arange(1., 10.1, .5):
        decision, _ = step(float(at))
    assert decision.state == "UNKNOWN"
    engine.interval_frames = 1
    assert step(10.3)[0].kind == "UNVERIFIED_PERSON"


@pytest.mark.parametrize("quality", ["LOW_QUALITY", "OCCLUDED", "FACE_NOT_FOUND"])
def test_former_owner_face_failure_does_not_become_unverified_intruder(scenario, quality):
    _, _, _, _, step, basis = scenario
    owner = [FaceSample((40, 20, 60, 80), basis[0], .99)]
    for at in [0., .3, .6, .9, 1.2]:
        decision, identities = step(at, faces=owner)
    assert decision.state == "SAFE"
    assert identities[0].identity_state == "OWNER_CONFIRMED"
    bad = [] if quality == "FACE_NOT_FOUND" else [FaceSample(
        (40, 20, 60, 80), None, .9, quality_reason="invalid", quality_outcome=quality)]
    for at in np.arange(1.5, 30.1, .5):
        decision, identities = step(float(at), faces=bad)
        assert decision.state == ("OWNER_TRACKED" if at < 3.2 else "UNKNOWN")
        assert identities[0].ever_owner_confirmed
        assert identities[0].status != "stranger"
    for at in [30.3, 30.6, 30.9, 31.2]:
        decision, _ = step(at, faces=owner)
    assert decision.state == "SAFE"


@pytest.mark.parametrize("lost_kind", ["absent", "invisible", "new_id"])
def test_replacement_person_does_not_inherit_former_owner_exemption(scenario, lost_kind):
    _, _, _, _, step, basis = scenario
    owner = [FaceSample((40, 20, 60, 80), basis[0], .99)]
    for at in [0., .3, .6, .9, 1.2]:
        decision, _ = step(at, faces=owner)
    assert decision.state == "SAFE"
    if lost_kind != "new_id":
        step(1.5, people=[] if lost_kind == "absent" else [track(visible=False)])
    newcomer = track(2 if lost_kind == "new_id" else 1)
    for at in np.arange(2., 8.1, .5):
        decision, identities = step(float(at), people=[newcomer])
        assert decision.state != "SAFE"
        assert not identities[0].ever_owner_confirmed
    assert decision.state == "ALERT" and decision.kind == "UNVERIFIED_PERSON"


def test_new_uncertain_person_with_owner_is_warning_and_returns_to_safe(scenario):
    engine, security, clock, frame, _, basis = scenario
    security.confirm_frames = 3
    owner = FaceSample((20, 20, 40, 60), basis[0], .99)
    second = TrackedDetection(2, Detection((100, 0, 100, 200), .9), "confirmed", "test", True)
    first = TrackedDetection(1, Detection((0, 0, 100, 200), .9), "confirmed", "test", True)
    def update(people, faces):
        clock.return_value += .3
        engine.inspect.return_value = faces
        identities = engine.update(frame, people)
        return security.update(people, identities)
    for _ in range(8):
        result = update([first], [owner])
    assert result.state == "SAFE"
    states = []
    for _ in range(25):
        result = update([first, second], [owner])
        states.append(result.state)
    assert set(states) == {"WARNING"}
    assert result.kind == "ADDITIONAL_PERSON"
    states = [update([first], [owner]).state for _ in range(5)]
    assert states == ["WARNING", "WARNING", "SAFE", "SAFE", "SAFE"]


def test_three_qualified_mismatches_still_confirm_non_owner(scenario):
    _, _, _, _, step, basis = scenario
    stranger = [FaceSample((40, 20, 60, 80), basis[90], .99)]
    results = [step(at, faces=stranger) for at in [0., .3, .6]]
    assert [result.state for result, _ in results] == ["UNKNOWN", "UNKNOWN", "ALERT"]
    decision, identities = results[-1]
    assert decision.kind == "NON_OWNER"
    assert identities[0].identity_state == "NON_OWNER_CONFIRMED"


def test_missing_profile_is_explicit_limited_mode_not_intruder(scenario):
    engine, _, _, _, step, _ = scenario
    engine.profile.delete()
    for at in [0., 5., 10., 20.]:
        decision, identities = step(at)
        assert decision.state == "UNKNOWN"
        assert "профиль" in decision.reason
        assert not identities[0].verification_available
        assert identities[0].identity_checks == 0
    engine.inspect.assert_not_called()


def test_one_unverified_event_creates_one_notification_and_journal_entry(scenario, tmp_path):
    engine, _, clock, frame, _, _ = scenario
    store = EventStore(tmp_path / "events.sqlite3")
    pipeline = MonitoringPipeline(
        defaults(), detector=Mock(), tracker=Mock(), identity=engine,
        events=store, snapshots=SnapshotStore(tmp_path / "snapshots"), clock=clock)
    pipeline.tracker.update.return_value = [track()]
    policy = NotificationPolicy(clock=clock)
    notifications = []
    try:
        for at in np.arange(0, 12.1, .3):
            clock.return_value = float(at)
            result = pipeline.process(frame, draw=False)
            if result.event and policy.accept(result.event):
                notifications.append(result.event)
        assert result.status["state"] == "ALERT"
        assert result.status["security_kind"] == "UNVERIFIED_PERSON"
        assert result.identities[0].status == "unknown"
        assert len(notifications) == 1
        assert notifications[0]["confirmed"] is True
        assert "неподтверждённый" in notifications[0]["reason"]
        rows = store.query(event_type="incident")
        assert len(rows) == 1 and rows[0]["owner_present"] is None
        assert "неподтверждённый" in rows[0]["reason"]
    finally:
        pipeline.close()


def test_missing_identity_service_cannot_turn_old_checks_into_intruder(scenario):
    _, security, clock, _, step, _ = scenario
    _, identities = step(0.)
    unavailable = replace(identities[0], identity_checks=20, checked_at=10., verification_available=False)
    clock.return_value = 10.
    assert security.update([track()], [unavailable]).state == "UNKNOWN"


def test_multiple_unverified_people_without_owner_escalate_honestly(scenario):
    _, _, _, _, step, _ = scenario
    people = [track(1), track(2)]
    for at in np.arange(0., 6.1, .3):
        decision, identities = step(float(at), people=people)
    assert decision.state == "ALERT" and decision.kind == "UNVERIFIED_PERSON"
    assert decision.people_count == 2 and decision.owner_present is None
    assert all(identity.status == "unknown" for identity in identities)
    assert all(identity.identity_state == "FACE_NOT_FOUND" for identity in identities)


def test_pipeline_respects_configured_unverified_grace_and_event_confirmation(scenario, tmp_path):
    engine, _, clock, frame, _, _ = scenario
    settings = defaults() | {"security_unverified_grace_seconds": 8.0}
    pipeline = MonitoringPipeline(settings, detector=Mock(), tracker=Mock(), identity=engine,
        events=EventStore(tmp_path / "events.sqlite3"),
        snapshots=SnapshotStore(tmp_path / "snapshots"), clock=clock)
    pipeline.tracker.update.return_value = [track()]
    try:
        assert pipeline.security.unverified_grace_seconds == 8.
        for at in np.arange(0., 8., .3):
            clock.return_value = float(at)
            result = pipeline.process(frame, draw=False)
            assert result.status["state"] == "UNKNOWN"
            assert result.event is None
        events = []
        for at in [8., 8.3, 8.6, 8.9]:
            clock.return_value = at
            result = pipeline.process(frame, draw=False)
            if result.event:
                events.append(result.event)
        assert result.status["state"] == "ALERT"
        assert len(events) == 1
        assert events[0]["confirmed"] is True
        assert events[0]["security_kind"] == "UNVERIFIED_PERSON"
        assert result.identities[0].identity_state != "NON_OWNER_CONFIRMED"
    finally:
        pipeline.close()


@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf"), "5"])
def test_invalid_unverified_grace_is_rejected(value):
    with pytest.raises(ValueError):
        SecurityStateMachine(unverified_grace_seconds=value)


@pytest.mark.parametrize("value", [0, 1, 2, True, 3.0])
def test_fewer_than_three_actual_identity_checks_is_rejected(value):
    with pytest.raises(ValueError):
        SecurityStateMachine(unverified_checks=value)

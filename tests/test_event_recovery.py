"""Disk faults and concurrent readers must not multiply or suppress incidents."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from workplace_guard.events import EventError, EventStore, IncidentRecorder
from workplace_guard.notifications import NotificationPolicy, check_backend
from workplace_guard.security import SecurityDecision


def decision(state, changed=True, people=1, confidence=.6):
    return SecurityDecision(state, "test " + state, people, state in {"SAFE", "WARNING"}, confidence, changed)


def test_failed_insert_still_notifies_once_and_takes_one_snapshot():
    store = Mock()
    store.append.side_effect = EventError("disk full")
    snapshot = Mock(return_value="local.jpg")
    warnings = Mock()
    recorder = IncidentRecorder(store, on_error=warnings)
    first = recorder.observe(decision("WARNING"), snapshot)
    assert first["state"] == "WARNING"
    escalation = recorder.observe(decision("ALERT"), snapshot)
    assert escalation["state"] == "ALERT"
    assert escalation["episode_id"] == first["id"]
    for i in range(30):
        assert recorder.observe(decision("ALERT"), snapshot) is None
    store.append.assert_called_once()
    snapshot.assert_called_once()
    warnings.assert_called_once()


def test_warning_alert_escalation_notifies_once_in_the_same_episode(tmp_path):
    now = [0.]
    store = EventStore(tmp_path / "events.sqlite3")
    recorder = IncidentRecorder(store, clock=lambda: now[0])
    policy = NotificationPolicy(clock=lambda: now[0])
    snapshot = Mock(return_value=None)
    warning = recorder.observe(decision("WARNING", people=2), snapshot)
    assert policy.accept(warning)
    now[0] = .5
    alert = recorder.observe(decision("ALERT", people=3), snapshot)
    assert alert["id"] != warning["id"]
    assert alert["episode_id"] == warning["id"]
    assert policy.accept(alert)  # An escalation bypasses the recent WARNING cooldown.
    assert not policy.accept(alert)
    for _ in range(20):
        now[0] += .3
        assert recorder.observe(decision("ALERT", changed=False), snapshot) is None
    recorder.observe(decision("WARNING"), snapshot)
    assert recorder.observe(decision("ALERT"), snapshot) is None
    now[0] = 9.
    recorder.observe(decision("SAFE"), snapshot)
    snapshot.assert_called_once()
    row, = store.query(event_type="incident")
    assert row["state"] == "ALERT" and row["ended_at"]
    assert row["duration_seconds"] == 9.
    assert row["max_people"] == 3


def test_biometric_confirmation_refines_unverified_alert_without_new_notification(tmp_path):
    store = EventStore(tmp_path / "events.sqlite3")
    now = [0.]
    recorder = IncidentRecorder(store, clock=lambda: now[0])
    unverified = SecurityDecision("ALERT", "Не удалось подтвердить владельца", 1, None,
                                  .8, changed=True, kind="UNVERIFIED_PERSON")
    event = recorder.observe(unverified)
    assert event["reason"] == unverified.reason
    now[0] = 3.
    verified = SecurityDecision("ALERT", "Подтверждён посторонний человек", 1, False,
                                 .8, kind="NON_OWNER")
    assert recorder.observe(verified) is None
    assert recorder.active["token"] == event["id"]
    row, = store.query(event_type="incident")
    assert row["owner_present"] is False and row["reason"] == verified.reason


def test_failed_update_throttles_io_and_can_resolve():
    clock = Mock(return_value=0)
    store = Mock()
    store.update_incident.side_effect = EventError("locked")
    recorder = IncidentRecorder(store, clock)
    recorder.observe(decision("ALERT"))
    clock.return_value = 3
    for _ in range(100):
        recorder.observe(decision("ALERT", changed=False))
    assert store.update_incident.call_count == 1
    recorder.observe(decision("SAFE"))
    assert recorder.active is None


def test_episode_escalation_preserves_maximum_and_only_risk_confidence(tmp_path):
    store = EventStore(tmp_path / "events.sqlite3")
    recorder = IncidentRecorder(store)
    recorder.observe(decision("WARNING", people=2, confidence=.5))
    recorder.observe(decision("ALERT", people=3, confidence=.7))
    recorder.observe(decision("UNKNOWN", confidence=.1))
    recorder.observe(decision("SAFE", confidence=.9))
    row, = store.query()
    assert row["state"] == "ALERT" and row["severity"] == "ERROR"
    assert row["owner_present"] is False
    assert row["max_people"] == 3
    assert row["max_confidence"] == .7
    assert row["mean_confidence"] == pytest.approx(.6)


def test_sqlite_readers_writers_and_existing_schema_migrations(tmp_path):
    path = tmp_path / "журнал.sqlite3"
    EventStore(path)
    def task(worker):
        store = EventStore(path)
        for _ in range(10):
            store.append("stress", decision("ALERT"))
            assert store.query(limit=1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(task, range(4)))
    assert len(EventStore(path).query()) == 40


def test_clear_during_open_episode_does_not_recreate_erased_row(tmp_path):
    store = EventStore(tmp_path / "events.sqlite3")
    recorder = IncidentRecorder(store)
    recorder.observe(decision("ALERT"))
    store.clear()
    recorder.observe(decision("SAFE"))
    assert store.query() == []


def test_notification_policy_bounded_dedup_and_disabled_backend():
    policy = NotificationPolicy()
    assert policy.accept({"id": "episode", "state": "WARNING"})
    assert not policy.accept({"id": "episode", "state": "ALERT"})
    assert not policy.accept({"id": "new", "state": "ALERT"}, False)
    for i in range(300):
        policy.accept({"id": str(i), "state": "ALERT"})
    assert len(policy.seen) == 256
    assert "no notification sent" in check_backend()
